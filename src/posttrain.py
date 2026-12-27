"""Phase 3 L4 (24GB BF16) Post-Training Engine (PyTorch):
- Stage 3A: WSD Cosine Decay / Annealing (1.5-2 hrs, S=8192-16384, ~300M ultra-clean QA/textbook/retrieval tokens)
- Stage 3B: Chat (40%) + Grounded Short-CoT RAG (45%, 1-8 chunks, 30-150 tok <|think|>) + Unanswerable Refusal (15%) SFT
- Stage 3C: Grounding ORPO (8K chosen/rejected pairs, zero [T, 32768] logit materialization via LigerFusedLinearCrossEntropyLoss)

CRITICAL MEMORY RULE (24GB L4):
- Freeze all 350M Engram hash embedding tables in BF16 (~0.70 GB VRAM, zero optimizer state) via model.freeze_engram_tables_bf16().
- Run FULL-PARAMETER fine-tuning (NOT LoRA) on all ~225.9M active backbone + Engram gate/projection/conv parameters (~4.3 GB static VRAM total!).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import ModelConfig
from data import (
    SPECIAL_TOKEN_IDS,
    STAGE_2C_LONG_RAG_SOURCES,
    PackedVarlenDataLoader,
    SourceSpec,
    build_fixed_validation_batches,
    ensure_tokenizer_from_hf,
)
from model import KDAEngramLM, build_optimizer, count_parameters
from train import evaluate_batches, load_checkpoint, load_dotenv, save_checkpoint

PAD_ID = SPECIAL_TOKEN_IDS["<|pad|>"]
BOS_ID = SPECIAL_TOKEN_IDS["<|bos|>"]
EOS_ID = SPECIAL_TOKEN_IDS["<|eos|>"]
SYS_ID = SPECIAL_TOKEN_IDS["<|system|>"]
USR_ID = SPECIAL_TOKEN_IDS["<|user|>"]
AST_ID = SPECIAL_TOKEN_IDS["<|assistant|>"]
CTX_ID = SPECIAL_TOKEN_IDS["<|context|>"]
THK_ID = SPECIAL_TOKEN_IDS["<|think|>"]
ETHK_ID = SPECIAL_TOKEN_IDS["</|think|>"]
END_ID = SPECIAL_TOKEN_IDS["<|end|>"]

REFUSAL_TEXT = "I don't have enough information in the provided context to answer that."
RAG_SYSTEM = (
    "You are a concise, strictly grounded assistant. When context chunks are provided, "
    "verify facts briefly in your scratchpad using only the provided context before answering. "
    "If the context does not contain the answer, refuse clearly."
)
CHAT_SYSTEM = "You are a helpful, accurate, and concise assistant."

# Ultra-clean Stage 3A Annealing Mix: Textbooks + High-Quality Web + Long Wiki + Multi-Chunk Retrieval QA
STAGE_3A_ANNEAL_SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec("cosmopedia_v2", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", 0.30, ("text",), min_chars=400, skip_initial=50000),
    SourceSpec("fineweb_edu_hq", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 0.25, ("text",), min_chars=600, skip_initial=120000),
    SourceSpec("hotpot_rag_anneal", "hotpotqa/hotpot_qa", "distractor", "train", 0.20, (), min_chars=500, skip_initial=5000, formatter="hotpot_multichunk"),
    SourceSpec("squad_rag_anneal", "rajpurkar/squad_v2", None, "train", 0.10, (), min_chars=400, skip_initial=5000, formatter="squad_multichunk"),
    SourceSpec("wiki_long_hq", "wikimedia/wikipedia", "20231101.en", "train", 0.10, ("text",), min_chars=14000, skip_initial=2000),
    SourceSpec("finemath_hq", "HuggingFaceTB/finemath", "finemath-4plus", "train", 0.05, ("text",), min_chars=300, skip_initial=15000),
)


def _enc(tok, text: str) -> list[int]:
    e = tok.encode(text)
    return e.ids if hasattr(e, "ids") else list(e)


def format_chat_example(tok, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Return (ids, loss_mask_01) with loss strictly on <|assistant|> response turns + <|end|> + <|eos|>."""
    ids = [BOS_ID]
    mask = [0]

    if not any(m.get("role") == "system" for m in messages):
        sys_toks = [SYS_ID] + _enc(tok, CHAT_SYSTEM) + [END_ID]
        ids.extend(sys_toks)
        mask.extend([0] * len(sys_toks))

    for m in messages:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            seg = [SYS_ID] + _enc(tok, content) + [END_ID]
            ids.extend(seg)
            mask.extend([0] * len(seg))
        elif role == "user":
            seg = [USR_ID] + _enc(tok, content) + [END_ID]
            ids.extend(seg)
            mask.extend([0] * len(seg))
        elif role == "assistant":
            ids.append(AST_ID)
            mask.append(0)
            resp = _enc(tok, content) + [END_ID]
            ids.extend(resp)
            mask.extend([1] * len(resp))

    ids.append(EOS_ID)
    mask.append(1)
    return ids, mask


def format_rag_example(
    tok,
    chunks: list[str],
    question: str,
    think_text: str,
    answer_text: str,
) -> tuple[list[int], list[int]]:
    """Format 1..8 chunk extractive RAG example with short structured <|think|> scratchpad (30-150 tok)."""
    ids = [BOS_ID]
    mask = [0]

    sys_seg = [SYS_ID] + _enc(tok, RAG_SYSTEM) + [END_ID]
    ids.extend(sys_seg)
    mask.extend([0] * len(sys_seg))

    for i, ch in enumerate(chunks, start=1):
        c_seg = [CTX_ID] + _enc(tok, f"[Doc {i}] {ch.strip()}") + [END_ID]
        ids.extend(c_seg)
        mask.extend([0] * len(c_seg))

    usr_seg = [USR_ID] + _enc(tok, question.strip()) + [END_ID]
    ids.extend(usr_seg)
    mask.extend([0] * len(usr_seg))

    # Loss strictly on <|think|> ... </|think|> answer <|end|> <|eos|>
    ids.append(AST_ID)
    mask.append(0)
    ans_seg = [THK_ID] + _enc(tok, think_text.strip()) + [ETHK_ID] + _enc(tok, answer_text.strip()) + [END_ID, EOS_ID]
    ids.extend(ans_seg)
    mask.extend([1] * len(ans_seg))
    return ids, mask


def build_curated_sft_corpus(
    tok,
    n_chat: int = 28000,
    n_rag_pos: int = 31500,
    n_rag_neg: int = 10500,
    max_len: int = 8192,
    seed: int = 42,
) -> list[tuple[list[int], list[int]]]:
    """Assemble ~70K curated examples: 40% Multi-turn Chat + 45% Grounded Short-CoT RAG + 15% Unanswerable Refusal."""
    from datasets import load_dataset

    rng = random.Random(seed)
    examples: list[tuple[list[int], list[int]]] = []

    # 1. Multi-turn chat (~40%) from HuggingFaceTB/smol-smoltalk
    print(f"[SFT Data] Loading {n_chat:,} multi-turn chat examples from smol-smoltalk...", flush=True)
    chat_ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
    cnt_chat = 0
    for row in chat_ds:
        msgs = row.get("messages")
        if not msgs or len(msgs) < 2:
            continue
        ids, msk = format_chat_example(tok, msgs)
        if 32 <= len(ids) <= min(4096, max_len) and sum(msk) >= 8:
            examples.append((ids, msk))
            cnt_chat += 1
            if cnt_chat >= n_chat:
                break

    # 2. SQuAD v2 + HotpotQA for 1-8 chunk grounded Short-CoT RAG (45%) & Unanswerable Refusals (15%)
    print("[SFT Data] Loading SQuAD v2 & HotpotQA for grounded Short-CoT RAG + unanswerable refusals...", flush=True)
    squad = list(load_dataset("rajpurkar/squad_v2", split="train"))
    pool = [r["context"].strip() for r in squad if r.get("context")]
    pos_rows = [r for r in squad if r["answers"]["text"]]
    neg_rows = [r for r in squad if not r["answers"]["text"]]
    rng.shuffle(pos_rows)
    rng.shuffle(neg_rows)

    pos_added = 0
    # ~70% single-hop SQuAD v2 (1-8 chunks) + ~30% multi-hop HotpotQA (4-8 chunks)
    squad_target = int(n_rag_pos * 0.70)
    for r in pos_rows:
        if pos_added >= squad_target:
            break
        gold_ctx = r["context"].strip()
        ans = r["answers"]["text"][0].strip()
        q = r["question"].strip()
        n_dist = rng.choice([0, 1, 2, 3, 4, 5, 6, 7])
        dists = [pool[rng.randrange(len(pool))] for _ in range(n_dist)]
        chunks = dists + [gold_ctx]
        rng.shuffle(chunks)
        gold_idx = chunks.index(gold_ctx) + 1

        p_idx = gold_ctx.lower().find(ans.lower())
        if p_idx >= 0:
            s0 = max(0, p_idx - 75)
            s1 = min(len(gold_ctx), p_idx + len(ans) + 75)
            quote = gold_ctx[s0:s1].strip().replace("\n", " ")
        else:
            quote = gold_ctx[:160].strip().replace("\n", " ")

        think = (
            f"Question: {q} "
            f"Checking {len(chunks)} context chunks: Doc {gold_idx} states \"{quote}\". "
            f"Verified grounded answer: {ans}."
        )
        ids, msk = format_rag_example(tok, chunks, q, think, ans)
        if len(ids) <= max_len:
            examples.append((ids, msk))
            pos_added += 1

    # Multi-hop HotpotQA
    try:
        hp = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train", streaming=True)
        for row in hp:
            if pos_added >= n_rag_pos:
                break
            titles = row["context"]["title"]
            sents_list = row["context"]["sentences"]
            chunks = [f"{t}: {' '.join(s)}" for t, s in zip(titles, sents_list)][:8]
            if not chunks:
                continue
            q = row["question"].strip()
            ans = row["answer"].strip()
            sup_titles = list(dict.fromkeys(row["supporting_facts"]["title"]))[:3]
            think = (
                f"Question requires facts across provided chunks ({', '.join(sup_titles)}). "
                f"Cross-checking the matching documents verifies the answer is: {ans}."
            )
            ids, msk = format_rag_example(tok, chunks, q, think, ans)
            if len(ids) <= max_len:
                examples.append((ids, msk))
                pos_added += 1
    except Exception as e:
        print(f"[SFT Data WARNING] HotpotQA skipped ({e})", flush=True)

    # Unanswerable negatives (~15%)
    neg_added = 0
    for r in neg_rows:
        if neg_added >= n_rag_neg:
            break
        q = r["question"].strip()
        chunks = [r["context"].strip()] + [pool[rng.randrange(len(pool))] for _ in range(rng.choice([1, 2, 3, 4, 5, 6, 7]))]
        rng.shuffle(chunks)
        think = (
            f"Question: {q} "
            f"Reviewed all {len(chunks)} provided context chunks. Although related entities appear, "
            f"none of the passages contain the requested fact. I must refuse without guessing."
        )
        ids, msk = format_rag_example(tok, chunks, q, think, REFUSAL_TEXT)
        if len(ids) <= max_len:
            examples.append((ids, msk))
            neg_added += 1

    rng.shuffle(examples)
    print(f"[SFT Data] Total={len(examples):,} (chat={cnt_chat:,}, rag_pos={pos_added:,}, rag_neg={neg_added:,})", flush=True)
    return examples


def pack_varlen_sft_batches(
    examples: list[tuple[list[int], list[int]]],
    micro_tokens: int = 8192,
    max_doc_len: int = 8192,
) -> list[dict]:
    """Pack SFT examples into dense 1D varlen batches with cu_seqlens and -100 masked prompt targets."""
    batches = []
    cur_inp: list[int] = []
    cur_tgt: list[int] = []
    cur_cu: list[int] = [0]
    cur_max = 0

    for ids, msk in examples:
        if len(ids) < 4:
            continue
        if len(ids) > max_doc_len + 1:
            ids = ids[:max_doc_len + 1]
            msk = msk[:max_doc_len + 1]
        pair_len = len(ids) - 1
        if len(cur_inp) + pair_len > micro_tokens and cur_inp:
            batches.append({
                "input_ids": np.array(cur_inp, dtype=np.int64),
                "target_ids": np.array(cur_tgt, dtype=np.int64),
                "cu_seqlens": np.array(cur_cu, dtype=np.int64),
                "max_seqlen": int(cur_max),
            })
            cur_inp, cur_tgt, cur_cu, cur_max = [], [], [0], 0

        inp_s = ids[:-1]
        tgt_s = [ids[i + 1] if msk[i + 1] == 1 else -100 for i in range(pair_len)]
        if all(t == -100 for t in tgt_s):
            continue
        cur_inp.extend(inp_s)
        cur_tgt.extend(tgt_s)
        cur_cu.append(len(cur_inp))
        cur_max = max(cur_max, pair_len)

    if cur_inp:
        batches.append({
            "input_ids": np.array(cur_inp, dtype=np.int64),
            "target_ids": np.array(cur_tgt, dtype=np.int64),
            "cu_seqlens": np.array(cur_cu, dtype=np.int64),
            "max_seqlen": int(cur_max),
        })
    return batches


def _extract_quote(ctx: str, span: str) -> str:
    p_idx = ctx.lower().find(span.lower()) if span else -1
    if p_idx >= 0:
        s0 = max(0, p_idx - 75)
        s1 = min(len(ctx), p_idx + len(span) + 75)
        return ctx[s0:s1].strip().replace("\n", " ")
    return ctx[:160].strip().replace("\n", " ")


def _extract_plausible_span(ctx: str, avoid: str, rng: random.Random) -> str:
    """Pull a plausible entity, year, or number directly from ctx (excluding avoid) as a hard in-context distractor."""
    import re
    cands = re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}|\d{4}|\d+(?:\.\d+)?%?)\b", ctx)
    avoid_l = avoid.lower().strip()
    filtered = [c.strip() for c in cands if len(c.strip()) >= 3 and c.lower().strip() != avoid_l and c.lower() not in ("the", "this", "that", "these", "there", "when", "where", "after", "before", "however", "during")]
    if filtered:
        return rng.choice(filtered)
    words = [w.strip(".,;:!?\"'()") for w in ctx.split() if len(w.strip(".,;:!?\"'()")) >= 4]
    words = [w for w in words if w.lower() != avoid_l]
    return rng.choice(words) if words else "unknown"


def build_orpo_pairs(
    tok,
    n_pairs: int = 2048,
    max_len: int = 4096,
    seed: int = 1337,
) -> list[tuple[list[int], list[int], list[int], list[int]]]:
    """Build hard, format-matched Grounding + Chat-Preserving ORPO pairs (35% hard pos-RAG, 35% hard neg-RAG, 30% chat).

    Key anti-overfitting properties:
    - Chosen RAG responses strictly match Stage 3B's quote-grounded <|think|> distribution (no Step-1 format shock).
    - Rejected RAG responses use the SAME <|think|> template style but cite a wrong in-context distractor entity/chunk
      (forcing true grounding discrimination rather than trivial template memorization).
    - 30% multi-turn chat pairs (from held-out smol-smoltalk slice) preserve chat fluency and penalize over-refusal.
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    squad = list(load_dataset("rajpurkar/squad_v2", split="train"))
    pool = [r["context"].strip() for r in squad if r.get("context")]
    pos_rows = [r for r in squad if r["answers"]["text"]]
    neg_rows = [r for r in squad if not r["answers"]["text"]]
    rng.shuffle(pos_rows)
    rng.shuffle(neg_rows)

    n_pos = int(n_pairs * 0.35)
    n_neg = int(n_pairs * 0.35)
    n_chat = n_pairs - n_pos - n_neg
    pairs = []

    # 1. Hard Positive-RAG pairs (35%): chosen = right doc/quote/span; rejected = same format but wrong in-context distractor!
    for i, r in enumerate(pos_rows):
        if len(pairs) >= n_pos:
            break
        gold_ctx = r["context"].strip()
        ans = r["answers"]["text"][0].strip()
        q = r["question"].strip()
        dists = [pool[rng.randrange(len(pool))] for _ in range(rng.choice([2, 3, 4, 5]))]
        chunks = dists + [gold_ctx]
        rng.shuffle(chunks)
        gold_idx = chunks.index(gold_ctx) + 1
        quote = _extract_quote(gold_ctx, ans)

        v = i % 3
        if v == 0:
            c_think = f"Question: {q} Checking {len(chunks)} context chunks: Doc {gold_idx} states \"{quote}\". Verified grounded answer: {ans}."
        elif v == 1:
            c_think = f"Reviewing the {len(chunks)} provided passages for: {q} Doc {gold_idx} explicitly mentions \"{quote}\", supporting the answer: {ans}."
        else:
            c_think = f"From the provided context, Doc {gold_idx} contains the exact fact (\"{quote}\"). Grounded answer: {ans}."
        c_ids, c_msk = format_rag_example(tok, chunks, q, c_think, ans)

        mode = i % 10
        if mode < 6:
            # Hard in-context distractor from a DIFFERENT chunk in the SAME prompt, same fluent <|think|> style
            wrong_indices = [k for k in range(1, len(chunks) + 1) if k != gold_idx]
            wrong_idx = rng.choice(wrong_indices)
            wrong_ctx = chunks[wrong_idx - 1]
            wrong_ans = _extract_plausible_span(wrong_ctx, ans, rng)
            wrong_quote = _extract_quote(wrong_ctx, wrong_ans)
            r_think = f"Question: {q} Checking {len(chunks)} context chunks: Doc {wrong_idx} states \"{wrong_quote}\". Verified grounded answer: {wrong_ans}."
            r_ans = wrong_ans
        elif mode < 9:
            # Hard near-miss: cites the RIGHT doc but extracts a wrong entity from the SAME passage!
            wrong_ans = _extract_plausible_span(gold_ctx, ans, rng)
            wrong_quote = _extract_quote(gold_ctx, wrong_ans)
            r_think = f"Question: {q} Checking {len(chunks)} context chunks: Doc {gold_idx} states \"{wrong_quote}\". Verified grounded answer: {wrong_ans}."
            r_ans = wrong_ans
        else:
            # Erroneous refusal on an answerable question (calibrates precision vs recall!)
            r_think = f"Question: {q} Reviewed all {len(chunks)} provided context chunks. Although related entities appear, none of the passages contain the requested fact. I must refuse without guessing."
            r_ans = REFUSAL_TEXT
        r_ids, r_msk = format_rag_example(tok, chunks, q, r_think, r_ans)

        if len(c_ids) <= max_len and len(r_ids) <= max_len:
            pairs.append((c_ids, c_msk, r_ids, r_msk))

    # 2. Hard Unanswerable-RAG pairs (35%): chosen = clean refusal; rejected = plausible entity lifted from adversarial passage!
    neg_added = 0
    for i, r in enumerate(neg_rows):
        if neg_added >= n_neg:
            break
        q = r["question"].strip()
        adv_ctx = r["context"].strip()
        chunks = [adv_ctx] + [pool[rng.randrange(len(pool))] for _ in range(rng.choice([2, 3, 4]))]
        rng.shuffle(chunks)
        adv_idx = chunks.index(adv_ctx) + 1

        v = i % 3
        if v == 0:
            c_think = f"Question: {q} Reviewed all {len(chunks)} provided context chunks. Although related entities appear, none of the passages contain the requested fact. I must refuse without guessing."
        elif v == 1:
            c_think = f"Checking all {len(chunks)} context chunks for: {q} Doc {adv_idx} discusses related background, but does not state the requested fact. Refusing without guessing."
        else:
            c_think = f"Inspected all {len(chunks)} passages. None of the provided documents answer \"{q}\", so I must refuse clearly."
        c_ids, c_msk = format_rag_example(tok, chunks, q, c_think, REFUSAL_TEXT)

        # Adversarial hallucination: lift a plausible entity/number directly from the adversarial SQuAD v2 chunk!
        halluc = _extract_plausible_span(adv_ctx, "", rng)
        adv_quote = _extract_quote(adv_ctx, halluc)
        r_think = f"Question: {q} Checking {len(chunks)} context chunks: Doc {adv_idx} states \"{adv_quote}\". Verified grounded answer: {halluc}."
        r_ids, r_msk = format_rag_example(tok, chunks, q, r_think, halluc)

        if len(c_ids) <= max_len and len(r_ids) <= max_len:
            pairs.append((c_ids, c_msk, r_ids, r_msk))
            neg_added += 1

    # 3. Multi-turn Chat Preservation pairs (30%): held-out smol-smoltalk slice (skip first 25,000 used in 3B)
    print(f"[ORPO Data] Loading {n_chat:,} chat preservation pairs from smol-smoltalk (skip=25000)...", flush=True)
    chat_ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True).skip(25000)
    chat_pool: list[list[dict]] = []
    for row in chat_ds:
        msgs = row.get("messages")
        if not msgs or len(msgs) < 2 or msgs[-1].get("role") != "assistant":
            continue
        content = (msgs[-1].get("content") or "").strip()
        if 30 <= len(content) <= 1800:
            chat_pool.append(msgs)
            if len(chat_pool) >= n_chat + 64:
                break

    chat_added = 0
    for i, msgs in enumerate(chat_pool):
        if chat_added >= n_chat:
            break
        c_ids, c_msk = format_chat_example(tok, msgs)
        if len(c_ids) > max_len or sum(c_msk) < 8:
            continue

        rej_msgs = [dict(m) for m in msgs]
        rmode = i % 3
        if rmode == 0:
            # Penalize erroneously refusing normal general-chat questions!
            rej_msgs[-1]["content"] = REFUSAL_TEXT
        elif rmode == 1:
            # Off-topic fluent reply from another conversation
            other = chat_pool[(i + 37) % len(chat_pool)][-1]["content"]
            rej_msgs[-1]["content"] = other
        else:
            # Degenerate repetitive loop
            first_sent = msgs[-1]["content"].split(".")[0].strip()[:120]
            rej_msgs[-1]["content"] = f"{first_sent}. {first_sent}. {first_sent}."
        r_ids, r_msk = format_chat_example(tok, rej_msgs)

        if len(r_ids) <= max_len and sum(r_msk) >= 4:
            pairs.append((c_ids, c_msk, r_ids, r_msk))
            chat_added += 1

    rng.shuffle(pairs)
    print(f"[ORPO Data] Built {len(pairs):,} hard preference pairs (pos_rag={n_pos}, neg_rag={neg_added}, chat={chat_added}, max_len={max_len})", flush=True)
    return pairs


def _to_varlen_example(ids: list[int], msk: list[int], device: torch.device):
    pair_len = len(ids) - 1
    inp = torch.tensor(ids[:-1], dtype=torch.long, device=device)
    tgt = torch.tensor([ids[i + 1] if msk[i + 1] == 1 else -100 for i in range(pair_len)], dtype=torch.long, device=device)
    cu = torch.tensor([0, pair_len], dtype=torch.long, device=device)
    return inp, tgt, cu, pair_len


def load_l4_model_and_optim(
    args: argparse.Namespace,
    cmap_t: torch.Tensor,
    device: torch.device,
) -> tuple[KDAEngramLM, torch.optim.AdamW, list[torch.nn.Parameter]]:
    """Build model, restore weights, FREEZE 350M Engram tables in BF16 (~0.70 GB), and build active-only AdamW."""
    mcfg = ModelConfig(ckpt_ffn=True, ckpt_attn=True)
    model = KDAEngramLM(mcfg, canonical_map=cmap_t).to(device)
    load_checkpoint(args.init_from, Path(args.drive_root) / "checkpoints", model, optimizer=None, weights_only=True)

    # CRITICAL L4 MEMORY RULE: freeze 350M Engram tables in BF16 (~0.70 GB, zero optimizer state)
    model.freeze_engram_tables_bf16()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"[L4 Memory Rule] Trainable full-FT active={n_train/1e6:.2f}M | Frozen BF16 Engram={n_frozen/1e6:.2f}M", flush=True)
    assert n_frozen > 300_000_000 and n_train > 200_000_000

    optimizer = build_optimizer(
        model,
        backbone_lr=args.lr,
        engram_lr_mult=0.0,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    if args.compile:
        model.compile_hot_submodules()
    trainable = [p for p in model.parameters() if p.requires_grad]
    return model, optimizer, trainable


def run_stage_3a_decay(args: argparse.Namespace, tok, cmap_t: torch.Tensor, device: torch.device):
    """Stage 3A: WSD Cosine Decay from lr -> 0 over ~300M ultra-clean QA/textbook/retrieval tokens (S=8192-16384)."""
    drive_root = Path(args.drive_root)
    ckpt_dir = drive_root / "checkpoints"
    logs_dir = drive_root / "logs"
    model, optimizer, trainable = load_l4_model_and_optim(args, cmap_t, device)

    assert args.global_tokens_per_step % args.micro_tokens == 0
    grad_accum = args.global_tokens_per_step // args.micro_tokens
    total_steps = max(1, args.target_tokens // args.global_tokens_per_step)
    print(f"[Stage 3A Decay] S={args.seq_len} | micro={args.micro_tokens:,} x {grad_accum} => {args.global_tokens_per_step:,} tok/step | target={args.target_tokens/1e6:.1f}M tok ({total_steps} steps)", flush=True)

    val_batches = build_fixed_validation_batches(tok, total_tokens=args.micro_tokens, max_doc_len=args.seq_len, num_batches=4, seed=9999)
    loader = PackedVarlenDataLoader(tok, STAGE_3A_ANNEAL_SOURCES, total_tokens=args.micro_tokens, max_doc_len=args.seq_len, seed=args.seed + args.start_step, prefetch_batches=max(12, grad_accum))

    t0 = time.time()
    last_ckpt = time.time()
    tokens_seen = int(args.start_tokens)
    metrics_p = logs_dir / "stage3a_decay_metrics.jsonl"
    completed = False
    last_step = int(args.start_step)

    try:
        v0 = evaluate_batches(model, val_batches, device)
        print(f"[3A Eval step={args.start_step}] val_loss={v0:.4f} (ppl={math.exp(min(v0, 20)):.2f})", flush=True)
        model.train()
        warmup_3a = min(15, max(5, total_steps // 40))
        resume_warmup = 5 if args.start_step > 0 else 0
        for step in range(args.start_step + 1, total_steps + 1):
            if args.max_minutes > 0 and (time.time() - t0) / 60.0 >= args.max_minutes:
                print(f"[3A Stop] Reached max_minutes={args.max_minutes:.1f}m at step={step-1}.", flush=True)
                break
            if step <= warmup_3a:
                cur_lr = args.lr * (step / warmup_3a)
            else:
                frac = min(1.0, (step - warmup_3a) / max(1, total_steps - warmup_3a))
                cur_lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * frac))
            if resume_warmup > 0 and (step - args.start_step) <= resume_warmup:
                cur_lr *= (step - args.start_step) / float(resume_warmup)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            ts = time.time()
            optimizer.zero_grad(set_to_none=True)
            aloss = torch.zeros((), device=device, dtype=torch.float32)
            for _ in range(grad_accum):
                b = loader.next_batch(timeout=180.0)
                inp = torch.from_numpy(b["input_ids"]).pin_memory().to(device, non_blocking=True)
                tgt = torch.from_numpy(b["target_ids"]).pin_memory().to(device, non_blocking=True)
                cu = torch.from_numpy(b["cu_seqlens"]).pin_memory().to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model.compute_loss(inp, tgt, cu, b["max_seqlen"])
                    (loss / float(grad_accum)).backward()
                aloss.add_(loss.detach().float())
            gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            optimizer.step()
            torch.cuda.synchronize()
            dt = time.time() - ts
            lv = float((aloss / float(grad_accum)).item())
            tokens_seen += args.global_tokens_per_step
            last_step = step

            if step % 10 == 0 or (step - args.start_step) <= 3:
                rec = {"stage": "3a_decay", "step": step, "tokens": tokens_seen, "loss": round(lv, 5), "lr": cur_lr, "gn": round(gn, 4), "tps": round(args.global_tokens_per_step / dt, 1), "vram_gib": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
                with metrics_p.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[3A step {step:4d}/{total_steps}] tok={tokens_seen/1e6:5.1f}M | loss={lv:.4f} | lr={cur_lr:.2e} | gn={gn:.2f} | tps={args.global_tokens_per_step/dt:,.0f} | VRAM={torch.cuda.max_memory_allocated()/1024**3:.2f}G", flush=True)

            if step % 100 == 0:
                vl = evaluate_batches(model, val_batches, device)
                print(f"[3A Eval step={step}] val_loss={vl:.4f} (ppl={math.exp(min(vl, 20)):.2f})", flush=True)
            if (time.time() - last_ckpt) >= 1800.0:
                save_checkpoint(ckpt_dir, "ckpt_3a_latest", model, optimizer, {"stage": "3a_decay", "step": step, "tokens_seen": tokens_seen}, weights_only=True)
                last_ckpt = time.time()
        completed = True
    finally:
        if completed:
            vl = evaluate_batches(model, val_batches, device)
            print(f"[3A Final Eval] val_loss={vl:.4f} (ppl={math.exp(min(vl, 20)):.2f})", flush=True)
            save_checkpoint(ckpt_dir, args.save_tag, model, optimizer=None, meta={"stage": "3a_decay", "step": last_step, "tokens_seen": tokens_seen, "final_val_loss": vl, "model_config": dataclasses.asdict(model.cfg)}, weights_only=True)
        loader.close()


def run_stage_3b_sft(args: argparse.Namespace, tok, cmap_t: torch.Tensor, device: torch.device):
    """Stage 3B: Chat (40%) + Grounded Short-CoT RAG (45%) + Unanswerable Refusal (15%) Full-FT SFT."""
    drive_root = Path(args.drive_root)
    ckpt_dir = drive_root / "checkpoints"
    logs_dir = drive_root / "logs"
    model, optimizer, trainable = load_l4_model_and_optim(args, cmap_t, device)

    examples = build_curated_sft_corpus(tok, n_chat=args.n_chat, n_rag_pos=args.n_rag_pos, n_rag_neg=args.n_rag_neg, max_len=args.seq_len, seed=args.seed)
    batches = pack_varlen_sft_batches(examples, micro_tokens=args.micro_tokens, max_doc_len=args.seq_len)
    grad_accum = max(1, args.global_tokens_per_step // args.micro_tokens)
    total_opt_steps = (len(batches) * args.epochs) // grad_accum
    warmup_steps = max(10, int(0.05 * total_opt_steps))
    print(f"[Stage 3B SFT] {len(batches):,} packed micro-batches x {args.epochs} ep | accum={grad_accum} => {total_opt_steps} opt steps", flush=True)

    t0 = time.time()
    last_ckpt = time.time()
    metrics_p = logs_dir / "stage3b_sft_metrics.jsonl"
    opt_step = 0
    tokens_seen = 0
    rng = random.Random(args.seed)
    completed = False

    try:
        model.train()
        stopped_early = False
        for ep in range(args.epochs):
            rng.shuffle(batches)
            idx = 0
            while idx + grad_accum <= len(batches):
                if args.max_minutes > 0 and (time.time() - t0) / 60.0 >= args.max_minutes:
                    print(f"[3B Stop] Reached max_minutes={args.max_minutes:.1f}m at step={opt_step}.", flush=True)
                    stopped_early = True
                    break
                opt_step += 1
                if opt_step <= warmup_steps:
                    cur_lr = args.lr * (opt_step / warmup_steps)
                else:
                    frac = min(1.0, (opt_step - warmup_steps) / max(1, total_opt_steps - warmup_steps))
                    cur_lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * frac))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                ts = time.time()
                optimizer.zero_grad(set_to_none=True)
                aloss = torch.zeros((), device=device, dtype=torch.float32)
                for _ in range(grad_accum):
                    b = batches[idx]
                    idx += 1
                    tokens_seen += int(len(b["input_ids"]))
                    inp = torch.from_numpy(b["input_ids"]).pin_memory().to(device, non_blocking=True)
                    tgt = torch.from_numpy(b["target_ids"]).pin_memory().to(device, non_blocking=True)
                    cu = torch.from_numpy(b["cu_seqlens"]).pin_memory().to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = model.compute_loss(inp, tgt, cu, b["max_seqlen"])
                        (loss / float(grad_accum)).backward()
                    aloss.add_(loss.detach().float())
                gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                optimizer.step()
                torch.cuda.synchronize()
                lv = float((aloss / float(grad_accum)).item())
                dt = time.time() - ts

                if opt_step % 15 == 0 or opt_step <= 3:
                    rec = {"stage": "3b_sft", "epoch": ep + 1, "step": opt_step, "tokens": tokens_seen, "loss": round(lv, 5), "lr": cur_lr, "gn": round(gn, 4), "step_sec": round(dt, 2)}
                    with metrics_p.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"[3B ep={ep+1} step={opt_step:4d}/{total_opt_steps}] loss={lv:.4f} | lr={cur_lr:.2e} | gn={gn:.2f} | dt={dt:.2f}s | VRAM={torch.cuda.max_memory_allocated()/1024**3:.2f}G", flush=True)

                if (time.time() - last_ckpt) >= 900.0:
                    save_checkpoint(ckpt_dir, "ckpt_3b_latest", model, None, {"stage": "3b_sft", "step": opt_step, "tokens_seen": tokens_seen}, weights_only=True)
                    last_ckpt = time.time()
            if stopped_early:
                break
        completed = True
    finally:
        if completed:
            save_checkpoint(ckpt_dir, args.save_tag, model, optimizer=None, meta={"stage": "3b_sft", "step": opt_step, "tokens_seen": tokens_seen, "model_config": dataclasses.asdict(model.cfg)}, weights_only=True)


def run_stage_3c_orpo(args: argparse.Namespace, tok, cmap_t: torch.Tensor, device: torch.device):
    """Stage 3C: Grounding ORPO on 5k-10k chosen/rejected pairs with chunked Liger CE (zero [T, 32768] logits)."""
    drive_root = Path(args.drive_root)
    ckpt_dir = drive_root / "checkpoints"
    logs_dir = drive_root / "logs"
    model, optimizer, trainable = load_l4_model_and_optim(args, cmap_t, device)

    pairs = build_orpo_pairs(tok, n_pairs=args.n_orpo_pairs, max_len=args.seq_len, seed=args.seed)
    grad_accum = args.orpo_batch_pairs
    total_steps = len(pairs) // grad_accum
    warmup_steps = max(10, int(0.08 * total_steps))
    lam = args.orpo_lambda
    print(f"[Stage 3C ORPO] {len(pairs):,} pairs | batch={grad_accum} pairs => {total_steps} steps | lambda={lam}", flush=True)

    t0 = time.time()
    metrics_p = logs_dir / "stage3c_orpo_metrics.jsonl"
    step = 0
    tokens_seen = 0
    completed = False

    try:
        model.train()
        idx = 0
        while idx + grad_accum <= len(pairs):
            if args.max_minutes > 0 and (time.time() - t0) / 60.0 >= args.max_minutes:
                print(f"[3C Stop] Reached max_minutes={args.max_minutes:.1f}m at step={step}.", flush=True)
                break
            step += 1
            if step <= warmup_steps:
                cur_lr = args.lr * (step / warmup_steps)
            else:
                frac = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
                cur_lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            ts = time.time()
            optimizer.zero_grad(set_to_none=True)
            sum_loss = 0.0
            sum_sft = 0.0
            sum_margin = 0.0
            wins = 0

            for _ in range(grad_accum):
                c_ids, c_msk, r_ids, r_msk = pairs[idx]
                idx += 1
                tokens_seen += len(c_ids) + len(r_ids)
                ci, ct, ccu, cmx = _to_varlen_example(c_ids, c_msk, device)
                ri, rt, rcu, rmx = _to_varlen_example(r_ids, r_msk, device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # LigerFusedLinearCrossEntropyLoss returns exact mean NLL over non-(-100) assistant tokens!
                    nll_c = model.compute_loss(ci, ct, ccu, cmx).float()
                    nll_r = model.compute_loss(ri, rt, rcu, rmx).float()

                    # ORPO log-odds ratio: log_odds(p) = log(p) - log(1 - p), where log(p) = -nll
                    log_pc = -nll_c.clamp(min=1e-4, max=20.0)
                    log_pr = -nll_r.clamp(min=1e-4, max=20.0)
                    log_odds_c = log_pc - torch.log1p(-torch.exp(log_pc).clamp(max=1.0 - 1e-6))
                    log_odds_r = log_pr - torch.log1p(-torch.exp(log_pr).clamp(max=1.0 - 1e-6))
                    log_odds_ratio = log_odds_c - log_odds_r
                    or_loss = -F.logsigmoid(log_odds_ratio)
                    loss = nll_c + lam * or_loss

                (loss / float(grad_accum)).backward()
                sum_loss += float(loss.item())
                sum_sft += float(nll_c.item())
                sum_margin += float(log_odds_ratio.item())
                wins += int(log_odds_ratio.item() > 0.0)

            gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            optimizer.step()
            torch.cuda.synchronize()
            dt = time.time() - ts

            if step % 10 == 0 or step <= 3 or step == total_steps:
                rec = {
                    "stage": "3c_orpo",
                    "step": step,
                    "tokens": tokens_seen,
                    "loss": round(sum_loss / grad_accum, 5),
                    "sft_nll": round(sum_sft / grad_accum, 5),
                    "or_pen": round((sum_loss - sum_sft) / grad_accum, 5),
                    "odds_margin": round(sum_margin / grad_accum, 4),
                    "win_rate": round(wins / grad_accum, 3),
                    "lr": cur_lr,
                    "gn": round(gn, 4),
                    "step_sec": round(dt, 2),
                }
                with metrics_p.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[3C step={step:4d}/{total_steps}] loss={rec['loss']:.4f} sft={rec['sft_nll']:.4f} or={rec['or_pen']:.4f} "
                    f"margin={rec['odds_margin']:+.3f} win={rec['win_rate']*100:.0f}% | lr={cur_lr:.2e} | dt={dt:.2f}s",
                    flush=True,
                )
        completed = True
    finally:
        if completed:
            save_checkpoint(ckpt_dir, args.save_tag, model, optimizer=None, meta={"stage": "3c_orpo", "step": step, "tokens_seen": tokens_seen, "model_config": dataclasses.asdict(model.cfg)}, weights_only=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=str, choices=("3a_decay", "3b_sft", "3c_orpo"), required=True)
    p.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/kda_engram_220m")
    p.add_argument("--init-from", type=str, required=True)
    p.add_argument("--save-tag", type=str, required=True)
    p.add_argument("--seq-len", type=int, default=8192)
    p.add_argument("--micro-tokens", type=int, default=8192)
    p.add_argument("--global-tokens-per-step", type=int, default=131072)
    p.add_argument("--target-tokens", type=int, default=300_000_000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--n-chat", type=int, default=28000)
    p.add_argument("--n-rag-pos", type=int, default=31500)
    p.add_argument("--n-rag-neg", type=int, default=10500)
    p.add_argument("--n-orpo-pairs", type=int, default=8000)
    p.add_argument("--orpo-batch-pairs", type=int, default=16)
    p.add_argument("--orpo-lambda", type=float, default=0.1)
    p.add_argument("--max-minutes", type=float, default=110.0)
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--start-tokens", type=int, default=0)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    drive_root = Path(args.drive_root)
    load_dotenv(drive_root / ".env")
    (drive_root / "logs").mkdir(parents=True, exist_ok=True)
    (drive_root / "checkpoints").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    tok, cmap_np = ensure_tokenizer_from_hf(drive_root / "tokenizer", hf_token=os.environ.get("HF_TOKEN"))
    cmap_t = torch.from_numpy(cmap_np)

    if args.stage == "3a_decay":
        run_stage_3a_decay(args, tok, cmap_t, device)
    elif args.stage == "3b_sft":
        run_stage_3b_sft(args, tok, cmap_t, device)
    else:
        run_stage_3c_orpo(args, tok, cmap_t, device)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
