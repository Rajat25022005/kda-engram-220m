"""Phase 4 Evaluation & Handoff Report Engine (PyTorch A100/L4).

Produces `${DRIVE_ROOT}/eval/report.md` and `${DRIVE_ROOT}/eval/eval_results.json` covering:
1. Held-out perplexity at 2048, 8192, and 16384 context lengths.
2. Needle-in-a-Haystack (NIAH) accuracy across depths (10%, 50%, 90%) at 2K, 8K, and 16K.
3. RAG Faithfulness & Refusal Benchmark: 50 answerable + 25 unanswerable multi-chunk prompts
   (exact factual grounding rate, refusal accuracy, false-answer hallucination rate, <think> lengths).
4. Qualitative Multi-Turn Chat & Short-CoT Samples + cached recurrent+KV inference tok/s & RAM footprint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from fla.ops.kda import chunk_kda, fused_recurrent_kda

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import ModelConfig
from data import (
    SPECIAL_TOKEN_IDS,
    STAGE_2B_LONG_SOURCES,
    PackedVarlenDataLoader,
    VAL_SOURCES,
    ensure_tokenizer_from_hf,
)
from engram import EngramModule, rms_norm
from model import KDAEngramLM, cu_seqlens_to_doc_ids_and_pos
from posttrain import CHAT_SYSTEM, RAG_SYSTEM, REFUSAL_TEXT
from train import load_checkpoint, load_dotenv

BOS_ID = SPECIAL_TOKEN_IDS["<|bos|>"]
EOS_ID = SPECIAL_TOKEN_IDS["<|eos|>"]
SYS_ID = SPECIAL_TOKEN_IDS["<|system|>"]
USR_ID = SPECIAL_TOKEN_IDS["<|user|>"]
AST_ID = SPECIAL_TOKEN_IDS["<|assistant|>"]
CTX_ID = SPECIAL_TOKEN_IDS["<|context|>"]
THK_ID = SPECIAL_TOKEN_IDS["<|think|>"]
ETHK_ID = SPECIAL_TOKEN_IDS["</|think|>"]
END_ID = SPECIAL_TOKEN_IDS["<|end|>"]


def _enc(tok, text: str) -> list[int]:
    e = tok.encode(text)
    return e.ids if hasattr(e, "ids") else list(e)


@dataclass
class InferenceCache:
    """Exact O(1)-state KDA recurrent cache (12 layers) + compact 4:1 NoPE GQA KV-cache (4 layers) + Engram shift state."""
    kda_states: dict[int, torch.Tensor] = field(default_factory=dict)       # layer -> (1, H, D, D) fp32
    kda_conv_hist: dict[int, torch.Tensor] = field(default_factory=dict)    # layer -> (K-1, 3*d) bf16
    gqa_k: dict[int, torch.Tensor] = field(default_factory=dict)            # layer -> (1, n_kv, T, D) bf16
    gqa_v: dict[int, torch.Tensor] = field(default_factory=dict)            # layer -> (1, n_kv, T, D) bf16
    engram_conv_hist: dict[int, torch.Tensor] = field(default_factory=dict) # layer -> (K-1, d) bf16
    last_two_canon: list[int] = field(default_factory=lambda: [0, 0])
    seq_len: int = 0

    def memory_bytes(self) -> dict[str, int]:
        kda_b = sum(t.numel() * t.element_size() for t in self.kda_states.values()) + sum(
            t.numel() * t.element_size() for t in self.kda_conv_hist.values()
        )
        kv_b = sum(t.numel() * t.element_size() for t in self.gqa_k.values()) + sum(
            t.numel() * t.element_size() for t in self.gqa_v.values()
        )
        eng_b = sum(t.numel() * t.element_size() for t in self.engram_conv_hist.values())
        return {"kda_recurrent_bytes": kda_b, "gqa_kv_bytes": kv_b, "engram_conv_bytes": eng_b, "total_bytes": kda_b + kv_b + eng_b}


def _engram_prefill_with_cache(
    eng: EngramModule,
    h: torch.Tensor,
    cids: torch.Tensor,
    doc_ids: torch.Tensor,
    cache: InferenceCache,
    layer_idx: int,
) -> torch.Tensor:
    t_len = h.shape[0]
    flat_idx, valid_mask = eng._compute_flat_indices_and_masks(cids, doc_ids)
    ret = F.embedding(flat_idx, eng.table).to(h.dtype) * valid_mask.unsqueeze(-1).to(h.dtype)
    e_t = ret.reshape(t_len, eng.engram_dim)
    k_e = eng.w_k(e_t)
    v_e = eng.w_v(e_t)
    h_n = rms_norm(h, eng.norm_h, eng.rms_norm_eps).float()
    k_n = rms_norm(k_e, eng.norm_k, eng.rms_norm_eps).float()
    alpha = torch.sigmoid((h_n * k_n).sum(dim=-1, keepdim=True) * (eng.d_model ** -0.5)).to(h.dtype)
    v_tilde = alpha * v_e
    v_norm = rms_norm(v_tilde, eng.norm_v, eng.rms_norm_eps)

    # Save last K-1 v_norm states for exact incremental Conv1d decoding
    k_sz = eng.conv_weight.shape[0]
    hist = torch.zeros((k_sz - 1, eng.d_model), device=h.device, dtype=h.dtype)
    take = min(t_len, k_sz - 1)
    if take > 0:
        hist[-take:] = v_norm[-take:]
    cache.engram_conv_hist[layer_idx] = hist

    from engram import varlen_causal_depthwise_conv1d
    v_conv = varlen_causal_depthwise_conv1d(v_norm, eng.conv_weight, doc_ids)
    return v_tilde + F.silu(v_conv)


def _engram_step_with_cache(
    eng: EngramModule,
    h_1: torch.Tensor,
    c0: int,
    cache: InferenceCache,
    layer_idx: int,
) -> torch.Tensor:
    device = h_1.device
    c_m2, c_m1 = cache.last_two_canon[0], cache.last_two_canon[1]
    mask32 = 0xFFFFFFFF
    c0_t = torch.tensor([[c0]], device=device, dtype=torch.int64)
    c1_t = torch.tensor([[c_m1]], device=device, dtype=torch.int64)
    c2_t = torch.tensor([[c_m2]], device=device, dtype=torch.int64)

    v2 = (c0 > 0) and (c_m1 > 0)
    v3 = v2 and (c_m2 > 0)

    h2 = ((c0_t * eng.ma2) ^ (c1_t * eng.mb2) ^ eng.sd2) & mask32
    h2 = ((h2 ^ (h2 >> 16)) * 0x45D9F3B) & mask32
    h2 = (h2 ^ (h2 >> 16)) & mask32
    idx2 = (h2 % eng.p2) + eng.off2

    h3 = ((c0_t * eng.ma3) ^ (c1_t * eng.mb3) ^ (c2_t * eng.mc3) ^ eng.sd3) & mask32
    h3 = ((h3 ^ (h3 >> 16)) * 0x45D9F3B) & mask32
    h3 = (h3 ^ (h3 >> 16)) & mask32
    idx3 = (h3 % eng.p3) + eng.off3

    flat_idx = torch.cat([idx2, idx3], dim=-1)  # (1, H_e)
    vmask = torch.cat([
        torch.full_like(idx2, 1 if v2 else 0, dtype=h_1.dtype),
        torch.full_like(idx3, 1 if v3 else 0, dtype=h_1.dtype),
    ], dim=-1)
    ret = F.embedding(flat_idx, eng.table).to(h_1.dtype) * vmask.unsqueeze(-1)
    e_t = ret.reshape(1, eng.engram_dim)

    k_e = eng.w_k(e_t)
    v_e = eng.w_v(e_t)
    h_n = rms_norm(h_1, eng.norm_h, eng.rms_norm_eps).float()
    k_n = rms_norm(k_e, eng.norm_k, eng.rms_norm_eps).float()
    alpha = torch.sigmoid((h_n * k_n).sum(dim=-1, keepdim=True) * (eng.d_model ** -0.5)).to(h_1.dtype)
    v_tilde = alpha * v_e
    v_norm = rms_norm(v_tilde, eng.norm_v, eng.rms_norm_eps)

    hist = cache.engram_conv_hist[layer_idx]  # (K-1, d) oldest..newest
    w = eng.conv_weight.to(h_1.dtype)
    v_conv = v_norm * w[0]
    k_sz = w.shape[0]
    for lag in range(1, k_sz):
        v_conv = v_conv + hist[k_sz - 1 - lag].unsqueeze(0) * w[lag]
    if k_sz > 1:
        cache.engram_conv_hist[layer_idx] = torch.cat([hist[1:], v_norm], dim=0)
    return v_tilde + F.silu(v_conv)


@torch.no_grad()
def prefill_with_cache(model: KDAEngramLM, prompt_ids: list[int], device: torch.device) -> tuple[torch.Tensor, InferenceCache]:
    """Exact prefill over prompt_ids returning next-token logits (vocab,) and populated InferenceCache."""
    cache = InferenceCache()
    t_len = len(prompt_ids)
    inp = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    doc_ids = torch.zeros((t_len,), dtype=torch.int32, device=device)
    cu64 = torch.tensor([0, t_len], dtype=torch.long, device=device)
    cu32 = torch.tensor([0, t_len], dtype=torch.int32, device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = model.embed(inp).to(torch.bfloat16)
        cids = model.canonical_map[inp]
        c_list = cids.tolist()
        cache.last_two_canon = [c_list[-2] if t_len >= 2 else 0, c_list[-1] if t_len >= 1 else 0]
        cache.seq_len = t_len

        for idx, layer in enumerate(model.layers):
            if layer.engram is not None:
                h = h + _engram_prefill_with_cache(layer.engram, h, cids, doc_ids, cache, idx)

            if layer.is_kda:
                mx = layer.mixer
                x = F.rms_norm(h, (mx.d_model,), layer.attn_norm.to(h.dtype), layer.rms_norm_eps)
                proj = F.linear(x, mx.pre.in_proj.weight.to(x.dtype))
                qkv_raw, f_a, beta, g_a = torch.split(proj, [3 * mx.d_model, mx.head_dim, mx.n_heads, mx.head_dim], dim=-1)

                k_sz = mx.pre.qkv_conv.shape[0]
                chist = torch.zeros((k_sz - 1, 3 * mx.d_model), device=device, dtype=h.dtype)
                take = min(t_len, k_sz - 1)
                if take > 0:
                    chist[-take:] = qkv_raw[-take:]
                cache.kda_conv_hist[idx] = chist

                from engram import varlen_causal_depthwise_conv1d
                qkv = F.silu(varlen_causal_depthwise_conv1d(qkv_raw, mx.pre.qkv_conv, doc_ids))
                q, k, v = torch.split(qkv, [mx.d_model, mx.d_model, mx.d_model], dim=-1)
                g = F.linear(f_a, mx.pre.f_b_proj.weight.to(x.dtype))
                o_gate = F.linear(g_a, mx.pre.g_b_proj.weight.to(x.dtype), mx.pre.g_b_proj.bias.to(x.dtype))

                o, st = chunk_kda(
                    q=q.view(1, t_len, mx.n_heads, mx.head_dim),
                    k=k.view(1, t_len, mx.n_heads, mx.head_dim),
                    v=v.view(1, t_len, mx.n_heads, mx.head_dim),
                    g=g.view(1, t_len, mx.n_heads, mx.head_dim),
                    beta=beta.view(1, t_len, mx.n_heads),
                    A_log=mx.A_log,
                    dt_bias=mx.dt_bias,
                    use_qk_l2norm_in_kernel=True,
                    use_gate_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True,
                    safe_gate=mx.safe_gate,
                    lower_bound=mx.lower_bound,
                    state_v_first=False,
                    output_final_state=True,
                    cu_seqlens=cu64,
                )
                cache.kda_states[idx] = st
                o = mx.o_norm(o, o_gate.view(1, t_len, mx.n_heads, mx.head_dim))
                h = h + mx.o_proj(o.reshape(t_len, mx.d_model))
            else:
                mx = layer.mixer
                x = rms_norm(h, layer.attn_norm, layer.rms_norm_eps)
                q, k, v = mx.pre(x, None)  # (T, H, D), (T, H_kv, D), (T, H_kv, D)
                cache.gqa_k[idx] = k.transpose(0, 1).unsqueeze(0).contiguous()  # (1, H_kv, T, D)
                cache.gqa_v[idx] = v.transpose(0, 1).unsqueeze(0).contiguous()
                from torch.nn.attention.varlen import varlen_attn
                out = varlen_attn(q, k, v, cu32, cu32, t_len, t_len, window_size=(-1, 0), enable_gqa=(mx.n_kv_heads != mx.n_heads))
                h = h + mx.o_proj(out.reshape(t_len, mx.d_model))

            h = h + layer.ffn(rms_norm(h, layer.ffn_norm, layer.rms_norm_eps))

        h_last = rms_norm(h[-1:], model.final_norm, model.cfg.rms_norm_eps)
        logits = F.linear(h_last, model.embed.weight.to(h_last.dtype)).squeeze(0).float()
    return logits, cache


@torch.no_grad()
def decode_one_token(model: KDAEngramLM, token_id: int, cache: InferenceCache, device: torch.device) -> torch.Tensor:
    """Exact O(1)-KDA + cached-GQA 1-token decode step returning next-token logits (vocab,)."""
    inp = torch.tensor([token_id], dtype=torch.long, device=device)
    c0 = int(model.canonical_map[token_id].item())

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = model.embed(inp).to(torch.bfloat16)  # (1, d)

        for idx, layer in enumerate(model.layers):
            if layer.engram is not None:
                h = h + _engram_step_with_cache(layer.engram, h, c0, cache, idx)

            if layer.is_kda:
                mx = layer.mixer
                x = F.rms_norm(h, (mx.d_model,), layer.attn_norm.to(h.dtype), layer.rms_norm_eps)
                proj = F.linear(x, mx.pre.in_proj.weight.to(x.dtype))
                qkv_raw, f_a, beta, g_a = torch.split(proj, [3 * mx.d_model, mx.head_dim, mx.n_heads, mx.head_dim], dim=-1)

                hist = cache.kda_conv_hist[idx]
                w = mx.pre.qkv_conv.to(h.dtype)
                k_sz = w.shape[0]
                qkv_c = qkv_raw * w[0]
                for lag in range(1, k_sz):
                    qkv_c = qkv_c + hist[k_sz - 1 - lag].unsqueeze(0) * w[lag]
                if k_sz > 1:
                    cache.kda_conv_hist[idx] = torch.cat([hist[1:], qkv_raw], dim=0)

                qkv = F.silu(qkv_c)
                q, k, v = torch.split(qkv, [mx.d_model, mx.d_model, mx.d_model], dim=-1)
                g = F.linear(f_a, mx.pre.f_b_proj.weight.to(x.dtype))
                o_gate = F.linear(g_a, mx.pre.g_b_proj.weight.to(x.dtype), mx.pre.g_b_proj.bias.to(x.dtype))

                # Exact fla 0.6.2 KDA gate in fp32:
                # safe_gate=True  -> lower_bound * sigmoid(exp(A_log) * (g + dt_bias))
                # safe_gate=False -> -exp(A_log) * softplus(g + dt_bias)
                a_exp = torch.exp(mx.A_log.float()).repeat_interleave(mx.head_dim)
                g_shifted = g.float() + mx.dt_bias.float()
                if mx.safe_gate:
                    g_eff = mx.lower_bound * torch.sigmoid(a_exp * g_shifted)
                else:
                    g_eff = -a_exp * F.softplus(g_shifted)
                beta_eff = torch.sigmoid(beta.float())

                o, st = fused_recurrent_kda(
                    q=q.view(1, 1, mx.n_heads, mx.head_dim),
                    k=k.view(1, 1, mx.n_heads, mx.head_dim),
                    v=v.view(1, 1, mx.n_heads, mx.head_dim),
                    g=g_eff.view(1, 1, mx.n_heads, mx.head_dim),
                    beta=beta_eff.view(1, 1, mx.n_heads),
                    initial_state=cache.kda_states[idx],
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )
                cache.kda_states[idx] = st
                o = mx.o_norm(o.to(h.dtype), o_gate.view(1, 1, mx.n_heads, mx.head_dim))
                h = h + mx.o_proj(o.reshape(1, mx.d_model))
            else:
                mx = layer.mixer
                x = rms_norm(h, layer.attn_norm, layer.rms_norm_eps)
                q, k, v = mx.pre(x, None)  # (1, H, D), (1, H_kv, D), (1, H_kv, D)
                k_new = k.transpose(0, 1).unsqueeze(0)  # (1, H_kv, 1, D)
                v_new = v.transpose(0, 1).unsqueeze(0)
                k_all = torch.cat([cache.gqa_k[idx], k_new], dim=2)
                v_all = torch.cat([cache.gqa_v[idx], v_new], dim=2)
                cache.gqa_k[idx] = k_all
                cache.gqa_v[idx] = v_all
                q_sdpa = q.transpose(0, 1).unsqueeze(0)  # (1, H, 1, D)
                out = F.scaled_dot_product_attention(q_sdpa, k_all, v_all, is_causal=False, enable_gqa=(mx.n_kv_heads != mx.n_heads))
                h = h + mx.o_proj(out.transpose(1, 2).reshape(1, mx.d_model))

            h = h + layer.ffn(rms_norm(h, layer.ffn_norm, layer.rms_norm_eps))

        cache.last_two_canon = [cache.last_two_canon[1], c0]
        cache.seq_len += 1
        h_last = rms_norm(h, model.final_norm, model.cfg.rms_norm_eps)
        logits = F.linear(h_last, model.embed.weight.to(h_last.dtype)).squeeze(0).float()
    return logits


@torch.no_grad()
def generate(
    model: KDAEngramLM,
    prompt_ids: list[int],
    device: torch.device,
    max_new_tokens: int = 160,
    stop_ids: tuple[int, ...] = (END_ID, EOS_ID),
) -> tuple[list[int], dict]:
    t0 = time.perf_counter()
    logits, cache = prefill_with_cache(model, prompt_ids, device)
    torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t0

    gen = []
    t_d0 = time.perf_counter()
    for _ in range(max_new_tokens):
        nxt = int(torch.argmax(logits).item())
        gen.append(nxt)
        if nxt in stop_ids:
            break
        logits = decode_one_token(model, nxt, cache, device)
    torch.cuda.synchronize()
    t_decode = time.perf_counter() - t_d0
    stats = {
        "prompt_len": len(prompt_ids),
        "gen_len": len(gen),
        "prefill_ms": round(t_prefill * 1000.0, 2),
        "decode_tok_per_sec": round(len(gen) / max(t_decode, 1e-6), 1),
        "cache_mem": cache.memory_bytes(),
    }
    return gen, stats


@torch.no_grad()
def verify_cache_equivalence(model: KDAEngramLM, device: torch.device) -> float:
    ids = torch.randint(20, 5000, (128,), device=device, dtype=torch.long)
    cu = torch.tensor([0, 128], device=device, dtype=torch.long)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        full_logits = model.forward_logits(ids, cu, 128).float()
    l_pre, cache = prefill_with_cache(model, ids[:-3].tolist(), device)
    d0 = (l_pre - full_logits[-4]).abs().max().item()
    l1 = decode_one_token(model, int(ids[-3].item()), cache, device)
    d1 = (l1 - full_logits[-3]).abs().max().item()
    l2 = decode_one_token(model, int(ids[-2].item()), cache, device)
    d2 = (l2 - full_logits[-2]).abs().max().item()
    mx = max(d0, d1, d2)
    print(f"[Cache Verify] max_abs_logit_diff vs full forward: prefill={d0:.4f}, step1={d1:.4f}, step2={d2:.4f} (max={mx:.4f})", flush=True)
    return mx


@torch.no_grad()
def eval_perplexities(model: KDAEngramLM, tok, device: torch.device) -> dict[str, dict]:
    """1. Held-out perplexity at 2048, 8192, and 16384 context lengths."""
    results = {}
    for ctx_len in (2048, 8192, 16384):
        srcs = VAL_SOURCES if ctx_len == 2048 else STAGE_2B_LONG_SOURCES[:3]
        loader = PackedVarlenDataLoader(tok, srcs, total_tokens=ctx_len, max_doc_len=ctx_len, seed=7777 + ctx_len, prefetch_batches=8)
        n_batches = 16 if ctx_len == 2048 else (8 if ctx_len == 8192 else 4)
        tot_loss, tot_toks = 0.0, 0
        try:
            for _ in range(n_batches):
                b = loader.next_batch(timeout=120.0)
                inp = torch.from_numpy(b["input_ids"]).to(device)
                tgt = torch.from_numpy(b["target_ids"]).to(device)
                cu = torch.from_numpy(b["cu_seqlens"]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    l = model.compute_loss(inp, tgt, cu, b["max_seqlen"])
                tot_loss += float(l.item()) * int(inp.numel())
                tot_toks += int(inp.numel())
        finally:
            loader.close()
        avg_loss = tot_loss / max(1, tot_toks)
        ppl = math.exp(min(avg_loss, 20.0))
        results[str(ctx_len)] = {"loss": round(avg_loss, 4), "ppl": round(ppl, 2), "eval_tokens": tot_toks}
        print(f"[Eval PPL {ctx_len:5d}] loss={avg_loss:.4f} | ppl={ppl:.2f} ({tot_toks:,} tokens)", flush=True)
    return results


@torch.no_grad()
def eval_niah(model: KDAEngramLM, tok, device: torch.device) -> dict[str, dict]:
    """2. Needle-in-a-Haystack (NIAH) across 10%, 50%, 90% depths at 2K, 8K, 16K."""
    filler_unit = (
        "The regional archive maintains historical weather records, municipal budgets, and botanical surveys "
        "collected across coastal observatories during the late nineteenth century. Researchers routinely cross-check "
        "barometric logs against shipping manifests to calibrate seasonal wind patterns. "
    )
    filler_toks = _enc(tok, filler_unit)
    out = {}
    rng = random.Random(2026)

    for ctx_len in (2048, 8192, 16384):
        out[str(ctx_len)] = {}
        for depth in (0.10, 0.50, 0.90):
            hits = 0
            trials = 3
            for t in range(trials):
                passkey = str(rng.randint(100000, 999999))
                needle_text = f"\nIMPORTANT SECRET RECORD: The verification passkey for Vault Alpha is {passkey}.\n"
                needle_toks = _enc(tok, needle_text)
                q_text = "What is the verification passkey for Vault Alpha?"
                sys_seg = [BOS_ID, SYS_ID] + _enc(tok, RAG_SYSTEM) + [END_ID, CTX_ID]
                tail_seg = [END_ID, USR_ID] + _enc(tok, q_text) + [END_ID, AST_ID]
                budget = ctx_len - len(sys_seg) - len(tail_seg) - len(needle_toks) - 16
                # Repeat filler to fill exact budget
                reps = (budget // len(filler_toks)) + 2
                hay = (filler_toks * reps)[:budget]
                ins = int(len(hay) * depth)
                prompt = sys_seg + hay[:ins] + needle_toks + hay[ins:] + tail_seg
                gen_ids, _ = generate(model, prompt, device, max_new_tokens=96)
                resp = tok.decode(gen_ids, skip_special_tokens=False)
                if passkey in resp:
                    hits += 1
            acc = round(100.0 * hits / trials, 1)
            out[str(ctx_len)][f"{int(depth*100)}%"] = {"hits": hits, "trials": trials, "acc_pct": acc}
            print(f"[NIAH ctx={ctx_len:5d} depth={int(depth*100):2d}%] {hits}/{trials} ({acc:.1f}%)", flush=True)
    return out


@torch.no_grad()
def eval_rag_faithfulness(model: KDAEngramLM, tok, device: torch.device) -> dict:
    """3. RAG Faithfulness & Refusal Benchmark: 50 answerable + 25 unanswerable multi-chunk prompts."""
    from datasets import load_dataset

    rng = random.Random(2026)
    val_ds = list(load_dataset("rajpurkar/squad_v2", split="validation"))
    pool = [r["context"].strip() for r in val_ds if r.get("context")]
    pos_rows = [r for r in val_ds if r["answers"]["text"]]
    neg_rows = [r for r in val_ds if not r["answers"]["text"]]
    rng.shuffle(pos_rows)
    rng.shuffle(neg_rows)

    def _norm(s: str) -> str:
        return re.sub(r"\W+", " ", s.lower()).strip()

    def _split_think_ans(text: str) -> tuple[str, str]:
        if "</|think|>" in text:
            thk, ans = text.split("</|think|>", 1)
            thk = thk.replace("<|think|>", "").strip()
            ans = ans.replace("<|end|>", "").replace("<|eos|>", "").strip()
            return thk, ans
        return "", text.replace("<|end|>", "").replace("<|eos|>", "").strip()

    ans_correct = 0
    think_lens = []
    pos_samples = []
    for i, r in enumerate(pos_rows[:50]):
        gold_ctx = r["context"].strip()
        gold_answers = [a.strip() for a in r["answers"]["text"]]
        q = r["question"].strip()
        dists = [pool[rng.randrange(len(pool))] for _ in range(rng.choice([2, 3, 4, 5]))]
        chunks = dists + [gold_ctx]
        rng.shuffle(chunks)

        prompt = [BOS_ID, SYS_ID] + _enc(tok, RAG_SYSTEM) + [END_ID]
        for ci, ch in enumerate(chunks, 1):
            prompt += [CTX_ID] + _enc(tok, f"[Doc {ci}] {ch}") + [END_ID]
        prompt += [USR_ID] + _enc(tok, q) + [END_ID, AST_ID]

        gen_ids, _ = generate(model, prompt, device, max_new_tokens=180)
        raw = tok.decode(gen_ids, skip_special_tokens=False)
        thk, ans = _split_think_ans(raw)
        if thk:
            think_lens.append(len(_enc(tok, thk)))
        ans_n = _norm(ans)
        hit = any(_norm(g) and _norm(g) in ans_n for g in gold_answers)
        ans_correct += int(hit)
        if i < 3:
            pos_samples.append({"question": q, "gold": gold_answers[0], "think": thk, "answer": ans, "grounded": hit})

    refusal_cues = ("don't have enough information", "not enough information", "cannot answer", "not stated", "not provided", "no information")
    neg_refused = 0
    neg_hallucinated = 0
    neg_samples = []
    for i, r in enumerate(neg_rows[:25]):
        q = r["question"].strip()
        chunks = [r["context"].strip()] + [pool[rng.randrange(len(pool))] for _ in range(rng.choice([2, 3, 4]))]
        rng.shuffle(chunks)

        prompt = [BOS_ID, SYS_ID] + _enc(tok, RAG_SYSTEM) + [END_ID]
        for ci, ch in enumerate(chunks, 1):
            prompt += [CTX_ID] + _enc(tok, f"[Doc {ci}] {ch}") + [END_ID]
        prompt += [USR_ID] + _enc(tok, q) + [END_ID, AST_ID]

        gen_ids, _ = generate(model, prompt, device, max_new_tokens=160)
        raw = tok.decode(gen_ids, skip_special_tokens=False)
        thk, ans = _split_think_ans(raw)
        if thk:
            think_lens.append(len(_enc(tok, thk)))
        al = ans.lower()
        refused = any(cue in al for cue in refusal_cues)
        neg_refused += int(refused)
        neg_hallucinated += int(not refused)
        if i < 2:
            neg_samples.append({"question": q, "think": thk, "answer": ans, "refused": refused})

    res = {
        "answerable_total": 50,
        "answerable_grounded": ans_correct,
        "factual_grounding_rate_pct": round(100.0 * ans_correct / 50.0, 1),
        "unanswerable_total": 25,
        "unanswerable_refused": neg_refused,
        "refusal_accuracy_pct": round(100.0 * neg_refused / 25.0, 1),
        "false_answer_hallucination_rate_pct": round(100.0 * neg_hallucinated / 25.0, 1),
        "avg_think_tokens": round(sum(think_lens) / max(1, len(think_lens)), 1),
        "pos_samples": pos_samples,
        "neg_samples": neg_samples,
    }
    print(f"[RAG Eval] Grounding={res['factual_grounding_rate_pct']}% ({ans_correct}/50) | Refusal={res['refusal_accuracy_pct']}% ({neg_refused}/25) | Halluc={res['false_answer_hallucination_rate_pct']}% | avg_<think>={res['avg_think_tokens']} tok", flush=True)
    return res


@torch.no_grad()
def eval_chat_and_speed(model: KDAEngramLM, tok, device: torch.device) -> dict:
    """4. Qualitative Multi-Turn Chat & Inference tok/s + KV-cache RAM footprint at 2K / 8K / 16K."""
    # Multi-turn conversation
    turns = [
        "Explain in two sentences why hybrid linear + full attention models save KV-cache memory at long contexts.",
        "Now give a concrete numeric comparison for a 16-layer model with a 3:1 ratio.",
    ]
    prompt = [BOS_ID, SYS_ID] + _enc(tok, CHAT_SYSTEM) + [END_ID]
    transcript = []
    for u in turns:
        prompt += [USR_ID] + _enc(tok, u) + [END_ID, AST_ID]
        g_ids, _ = generate(model, prompt, device, max_new_tokens=150)
        reply = tok.decode(g_ids, skip_special_tokens=False).replace("<|end|>", "").replace("<|eos|>", "").strip()
        transcript.append({"user": u, "assistant": reply})
        prompt += g_ids

    # Throughput + KV-cache RAM benchmark at 2K, 8K, 16K
    speed = {}
    for ctx_len in (2048, 8192, 16384):
        p_ids = [BOS_ID] + [500 + (i % 4000) for i in range(ctx_len - 1)]
        _, st = generate(model, p_ids, device, max_new_tokens=64, stop_ids=())
        # Compare against equivalent 16-layer MHA/GQA KV cache (16 layers * 2 * 4 kv_heads * 64 dim * 2 bytes * seq_len)
        vanilla_gqa_kv_mb = (16 * 2 * 4 * 64 * 2 * (ctx_len + 64)) / (1024 ** 2)
        speed[str(ctx_len)] = {
            "prefill_ms": st["prefill_ms"],
            "decode_tok_per_sec": st["decode_tok_per_sec"],
            "kda_recurrent_mb": round(st["cache_mem"]["kda_recurrent_bytes"] / (1024 ** 2), 2),
            "gqa_kv_mb": round(st["cache_mem"]["gqa_kv_bytes"] / (1024 ** 2), 2),
            "total_state_mb": round(st["cache_mem"]["total_bytes"] / (1024 ** 2), 2),
            "vanilla_16L_gqa_kv_mb": round(vanilla_gqa_kv_mb, 2),
        }
        print(f"[Speed ctx={ctx_len:5d}] prefill={st['prefill_ms']:.1f}ms | decode={st['decode_tok_per_sec']:.1f} tok/s | state={speed[str(ctx_len)]['total_state_mb']} MB (KDA={speed[str(ctx_len)]['kda_recurrent_mb']} + 4L GQA KV={speed[str(ctx_len)]['gqa_kv_mb']})", flush=True)
    return {"multi_turn_chat": transcript, "inference_speed": speed}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/kda_engram_220m")
    p.add_argument("--ckpt", type=str, default="ckpt_3c_orpo")
    args = p.parse_args()

    drive_root = Path(args.drive_root)
    load_dotenv(drive_root / ".env")
    eval_dir = drive_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    tok, cmap_np = ensure_tokenizer_from_hf(drive_root / "tokenizer", hf_token=os.environ.get("HF_TOKEN"))
    model = KDAEngramLM(ModelConfig(), canonical_map=torch.from_numpy(cmap_np)).to(device)
    load_checkpoint(args.ckpt, drive_root / "checkpoints", model, optimizer=None, weights_only=True)
    model.freeze_engram_tables_bf16()
    model.eval()

    cache_diff = verify_cache_equivalence(model, device)
    ppls = eval_perplexities(model, tok, device)
    niah = eval_niah(model, tok, device)
    rag = eval_rag_faithfulness(model, tok, device)
    chat_spd = eval_chat_and_speed(model, tok, device)

    results = {
        "checkpoint": args.ckpt,
        "gpu": torch.cuda.get_device_name(0),
        "cache_max_abs_logit_diff": round(cache_diff, 5),
        "perplexity": ppls,
        "niah": niah,
        "rag_faithfulness": rag,
        "chat_and_speed": chat_spd,
    }
    (eval_dir / "eval_results.json").write_text(json.dumps(results, indent=2))

    # Render clean Markdown Handoff Report
    lines = [
        f"# Evaluation & Handoff Report — `kda-engram-220m` (`{args.ckpt}`)",
        "",
        f"- **Hardware:** `{results['gpu']}` | **Active / Total Params:** `225.86M / 575.90M` (`350.04M` Engram BF16)",
        f"- **Cached Recurrent+KV Decode Verification:** max abs logit diff vs full forward = `{cache_diff:.4f}`",
        "",
        "## 1. Held-Out Perplexity (2K / 8K / 16K)",
        "| Context Length | Held-Out Loss | Perplexity | Evaluated Tokens |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for k in ("2048", "8192", "16384"):
        lines.append(f"| `{k}` | `{ppls[k]['loss']:.4f}` | **`{ppls[k]['ppl']:.2f}`** | {ppls[k]['eval_tokens']:,} |")

    lines += [
        "",
        "## 2. Needle-in-a-Haystack (NIAH) Accuracy",
        "| Context Length | 10% Depth | 50% Depth | 90% Depth |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for k in ("2048", "8192", "16384"):
        lines.append(f"| `{k}` | {niah[k]['10%']['acc_pct']:.1f}% ({niah[k]['10%']['hits']}/{niah[k]['10%']['trials']}) | {niah[k]['50%']['acc_pct']:.1f}% ({niah[k]['50%']['hits']}/{niah[k]['50%']['trials']}) | {niah[k]['90%']['acc_pct']:.1f}% ({niah[k]['90%']['hits']}/{niah[k]['90%']['trials']}) |")

    lines += [
        "",
        "## 3. RAG Faithfulness & Refusal Benchmark (50 Answerable + 25 Unanswerable)",
        f"- **Factual Grounding Rate (Answerable):** **`{rag['factual_grounding_rate_pct']}%`** (`{rag['answerable_grounded']}/50`)",
        f"- **Unanswerable Refusal Accuracy:** **`{rag['refusal_accuracy_pct']}%`** (`{rag['unanswerable_refused']}/25`)",
        f"- **False-Answer Hallucination Rate:** **`{rag['false_answer_hallucination_rate_pct']}%`**",
        f"- **Average `<|think|>` Length:** `{rag['avg_think_tokens']}` tokens",
        "",
        "## 4. Inference Speed & Hybrid State / KV-Cache RAM Footprint",
        "| Context | Prefill (ms) | Decode (tok/s) | KDA State (MB) | 4L GQA KV (MB) | Total Hybrid State (MB) | Vanilla 16L GQA KV (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in ("2048", "8192", "16384"):
        s = chat_spd["inference_speed"][k]
        lines.append(f"| `{k}` | {s['prefill_ms']} | **{s['decode_tok_per_sec']}** | {s['kda_recurrent_mb']} | {s['gqa_kv_mb']} | **{s['total_state_mb']}** | {s['vanilla_16L_gqa_kv_mb']} |")

    lines += ["", "## 5. Qualitative Samples", "### Multi-Turn Chat"]
    for t in chat_spd["multi_turn_chat"]:
        lines.append(f"- **User:** {t['user']}\n- **Assistant:** {t['assistant']}\n")

    lines += ["### Grounded Short-CoT RAG Samples (Answerable)"]
    for s in rag["pos_samples"]:
        lines.append(f"- **Q:** {s['question']} *(Gold: `{s['gold']}` | Grounded={s['grounded']})*\n  - `<|think|>` {s['think']} `</|think|>`\n  - **Answer:** {s['answer']}\n")

    lines += ["### Unanswerable Refusal Samples"]
    for s in rag["neg_samples"]:
        lines.append(f"- **Q:** {s['question']} *(Refused={s['refused']})*\n  - `<|think|>` {s['think']} `</|think|>`\n  - **Answer:** {s['answer']}\n")

    report_md = "\n".join(lines)
    (eval_dir / "report.md").write_text(report_md)
    print(f"\nSaved Phase 4 Handoff Report to {eval_dir / 'report.md'}!", flush=True)


if __name__ == "__main__":
    main()
