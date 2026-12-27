"""Background-prefetched, resumable 1D cu_seqlens-packed streaming dataloader for PyTorch A100."""

from __future__ import annotations

import itertools
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from tokenizers import Tokenizer

VOCAB_SIZE = 32768
SPECIAL_TOKEN_IDS = {
    "<|pad|>": 0,
    "<|bos|>": 1,
    "<|eos|>": 2,
    "<|system|>": 3,
    "<|user|>": 4,
    "<|assistant|>": 5,
    "<|context|>": 6,
    "<|think|>": 7,
    "</|think|>": 8,
    "<|end|>": 9,
}
BOS_ID = 1
EOS_ID = 2
PAD_ID = 0


def load_tokenizer_and_canonical_map(tok_dir: str | Path) -> tuple[object, np.ndarray]:
    tok_dir = Path(tok_dir)
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    cmap = np.load(tok_dir / "canonical_map.npy").astype(np.int32)
    assert tok.get_vocab_size() == VOCAB_SIZE
    assert cmap.shape == (VOCAB_SIZE,)
    return tok, cmap


def ensure_tokenizer_from_hf(tok_dir: str | Path, hf_repo: str = "rajat5039/kda-engram-220m-tpu-8k", hf_token: str | None = None):
    tok_dir = Path(tok_dir)
    tok_dir.mkdir(parents=True, exist_ok=True)
    if (tok_dir / "tokenizer.json").exists() and (tok_dir / "canonical_map.npy").exists():
        return load_tokenizer_and_canonical_map(tok_dir)
    from huggingface_hub import hf_hub_download
    for fn in ("tokenizer.json", "canonical_map.npy", "tokenizer_meta.json"):
        p = hf_hub_download(repo_id=hf_repo, filename=f"tokenizer/{fn}", repo_type="model", token=hf_token)
        (tok_dir / fn).write_bytes(Path(p).read_bytes())
    return load_tokenizer_and_canonical_map(tok_dir)


@dataclass(frozen=True)
class SourceSpec:
    name: str
    repo: str
    config: str | None
    split: str
    weight: float
    text_fields: tuple[str, ...] = ("text",)
    min_chars: int = 100
    skip_initial: int = 0
    formatter: str = "plain"  # "plain" | "hotpot_multichunk" | "squad_multichunk"


# Stage 2A (S=2048): FineWeb-Edu (65%) + Cosmopedia-v2 (25%) + Math/Python (10%)
STAGE_2A_SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 0.65, ("text",), min_chars=200, skip_initial=2000),
    SourceSpec("cosmopedia_v2", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", 0.25, ("text",), min_chars=200, skip_initial=500),
    SourceSpec("finemath_4plus", "HuggingFaceTB/finemath", "finemath-4plus", "train", 0.05, ("text",), min_chars=150, skip_initial=200),
    SourceSpec("python_csn", "Nan-Do/code-search-net-python", None, "train", 0.05, ("code", "whole_func_string", "text"), min_chars=100, skip_initial=200),
)

# Stage 2B (S=8192): >= 60% naturally long documents (>= 4K tokens) + 40% high-density mix
STAGE_2B_LONG_SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec("pg19_books", "emozilla/pg19", None, "train", 0.28, ("text",), min_chars=14000, skip_initial=20),
    SourceSpec("wiki_long", "wikimedia/wikipedia", "20231101.en", "train", 0.17, ("text",), min_chars=14000, skip_initial=100),
    SourceSpec("fineweb_long", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 0.15, ("text",), min_chars=14000, skip_initial=3000),
    SourceSpec("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 0.22, ("text",), min_chars=400, skip_initial=5000),
    SourceSpec("cosmopedia_v2", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", 0.10, ("text",), min_chars=400, skip_initial=2000),
    SourceSpec("finemath_4plus", "HuggingFaceTB/finemath", "finemath-4plus", "train", 0.04, ("text",), min_chars=300, skip_initial=1000),
    SourceSpec("python_csn", "Nan-Do/code-search-net-python", None, "train", 0.04, ("code", "whole_func_string", "text"), min_chars=200, skip_initial=1000),
)

# Stage 2C (S=16384): Long documents (60%) + synthetic multi-chunk QA/retrieval contexts (25%) + refresh (15%)
STAGE_2C_LONG_RAG_SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec("pg19_books", "emozilla/pg19", None, "train", 0.25, ("text",), min_chars=18000, skip_initial=50),
    SourceSpec("wiki_long", "wikimedia/wikipedia", "20231101.en", "train", 0.20, ("text",), min_chars=18000, skip_initial=500),
    SourceSpec("fineweb_long", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 0.15, ("text",), min_chars=16000, skip_initial=8000),
    SourceSpec("hotpot_rag_16k", "hotpotqa/hotpot_qa", "distractor", "train", 0.15, (), min_chars=500, skip_initial=0, formatter="hotpot_multichunk"),
    SourceSpec("squad_rag_16k", "rajpurkar/squad_v2", None, "train", 0.10, (), min_chars=400, skip_initial=0, formatter="squad_multichunk"),
    SourceSpec("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 0.10, ("text",), min_chars=400, skip_initial=20000),
    SourceSpec("cosmopedia_v2", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", 0.05, ("text",), min_chars=400, skip_initial=10000),
)

# Fixed held-out validation sources (strictly from the skipped head slice [0:skip_initial] — ZERO train overlap!)
VAL_SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec("val_fineweb", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 0.65, ("text",), min_chars=200, skip_initial=0),
    SourceSpec("val_cosmo", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", 0.25, ("text",), min_chars=200, skip_initial=0),
    SourceSpec("val_math", "HuggingFaceTB/finemath", "finemath-4plus", "train", 0.05, ("text",), min_chars=150, skip_initial=0),
    SourceSpec("val_python", "Nan-Do/code-search-net-python", None, "train", 0.05, ("code", "whole_func_string", "text"), min_chars=100, skip_initial=0),
)


def _extract_text(row: dict, fields: tuple[str, ...]) -> str:
    for f in fields:
        v = row.get(f)
        if isinstance(v, str) and v:
            return v
    return ""


def _format_row(spec: SourceSpec, row: dict, distractor_pool: list[str]) -> str:
    if spec.formatter == "plain":
        return _extract_text(row, spec.text_fields)
    if spec.formatter == "hotpot_multichunk":
        ctx = row.get("context") or {}
        titles = ctx.get("title") or []
        sents = ctx.get("sentences") or []
        q = (row.get("question") or "").strip()
        a = (row.get("answer") or "").strip()
        if not q or not a or not titles:
            return ""
        chunks = [f"[{t}]\n{''.join(s)}" for t, s in zip(titles, sents)]
        # Pad with extra distractor passages from pool to build 6K-14K retrieval bundles
        extra = distractor_pool[-12:] if distractor_pool else []
        for c in chunks[:3]:
            distractor_pool.append(c)
        if len(distractor_pool) > 64:
            del distractor_pool[:32]
        all_chunks = extra + chunks
        body = "\n\n".join(f"[Document {i+1}] {c}" for i, c in enumerate(all_chunks))
        return f"<|context|>\n{body}\n<|user|>\n{q}\n<|assistant|>\n{a}<|end|>"
    if spec.formatter == "squad_multichunk":
        c = (row.get("context") or "").strip()
        q = (row.get("question") or "").strip()
        ans_list = (row.get("answers") or {}).get("text") or []
        if not c or not q:
            return ""
        a = ans_list[0].strip() if ans_list else "I don't have enough information in the provided context to answer that."
        distractor_pool.append(c)
        if len(distractor_pool) > 64:
            del distractor_pool[:32]
        # Bundle 16 passages (target + 15 distractors) for long-context retrieval practice
        bundle = list(distractor_pool[-16:])
        body = "\n\n".join(f"[Passage {i+1}]\n{p}" for i, p in enumerate(bundle))
        return f"<|context|>\n{body}\n<|user|>\n{q}\n<|assistant|>\n{a}<|end|>"
    return _extract_text(row, spec.text_fields)


def _infinite_source_iter(spec: SourceSpec, already_consumed: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    skip_total = spec.skip_initial + already_consumed
    epoch = 0
    distractor_pool: list[str] = []
    while True:
        try:
            ds = load_dataset(spec.repo, spec.config, split=spec.split, streaming=True)
            if epoch == 0 and skip_total > 0:
                ds = ds.skip(skip_total)
            elif epoch > 0 and spec.skip_initial > 0:
                ds = ds.skip(spec.skip_initial)
            for row in ds:
                txt = _format_row(spec, row, distractor_pool)
                if len(txt) >= spec.min_chars:
                    yield txt
            epoch += 1
        except Exception as e:
            print(f"[DataLoader WARNING] {spec.name} stream error ({e}); retrying in 5s...", flush=True)
            time.sleep(5.0)


def _encode(tokenizer, text: str) -> list[int]:
    e = tokenizer.encode(text)
    return e.ids if hasattr(e, "ids") else list(e)


class PackedVarlenDataLoader:
    """Packs streaming documents into exact 1D varlen batches of total_tokens with exact cu_seqlens."""

    def __init__(
        self,
        tokenizer,
        sources: tuple[SourceSpec, ...],
        total_tokens: int,
        max_doc_len: int,
        seed: int = 42,
        prefetch_batches: int = 16,
        resume_state: dict | None = None,
    ):
        self.tokenizer = tokenizer
        self.sources = sources
        self.total_tokens = total_tokens
        self.max_doc_len = max_doc_len
        self.seed = seed

        w = np.array([s.weight for s in sources], dtype=np.float64)
        self.probs = w / w.sum()
        self.docs_consumed: dict[str, int] = {s.name: 0 for s in sources}
        self.batches_produced = 0
        if resume_state:
            for k, v in resume_state.get("docs_consumed", {}).items():
                if k in self.docs_consumed:
                    self.docs_consumed[k] = int(v)
            self.batches_produced = int(resume_state.get("batches_produced", 0))

        self._rng = np.random.default_rng(seed + self.batches_produced)
        self._queue: queue.Queue = queue.Queue(maxsize=prefetch_batches)
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _next_doc(self, iters: list[Iterator[str]]) -> list[int]:
        while True:
            idx = int(self._rng.choice(len(self.sources), p=self.probs))
            spec = self.sources[idx]
            txt = next(iters[idx])
            self.docs_consumed[spec.name] += 1
            char_cap = self.max_doc_len * 10
            if len(txt) > char_cap:
                start = int(self._rng.integers(0, len(txt) - char_cap // 2))
                txt = txt[start:start + char_cap // 2]
            ids = _encode(self.tokenizer, txt)
            if len(ids) >= 8:
                return [BOS_ID] + ids + [EOS_ID]

    def _worker(self):
        try:
            iters = [_infinite_source_iter(s, self.docs_consumed[s.name]) for s in self.sources]
            pending: list[list[int]] = []
            T = self.total_tokens
            M = self.max_doc_len

            while not self._stop.is_set():
                inp = np.empty((T,), dtype=np.int64)
                tgt = np.empty((T,), dtype=np.int64)
                cu = [0]
                max_len = 0
                pos = 0

                while pos < T:
                    if self._stop.is_set():
                        return
                    if not pending:
                        doc = self._next_doc(iters)
                        # Split docs longer than M+1 cleanly into <= M pair-length chunks
                        if len(doc) <= M + 1:
                            pending.append(doc)
                        else:
                            for off in range(0, len(doc) - 1, M):
                                ch = doc[off:off + M + 1]
                                if len(ch) >= 16:
                                    pending.append(ch)
                    doc = pending.pop(0)
                    if len(doc) < 2:
                        continue
                    rem = T - pos
                    pair_len = min(len(doc) - 1, M)
                    if pair_len <= rem:
                        inp[pos:pos + pair_len] = doc[:pair_len]
                        tgt[pos:pos + pair_len] = doc[1:pair_len + 1]
                        pos += pair_len
                        cu.append(pos)
                        if pair_len > max_len:
                            max_len = pair_len
                    else:
                        inp[pos:T] = doc[:rem]
                        tgt[pos:T] = doc[1:rem + 1]
                        leftover = doc[rem:]
                        if len(leftover) >= 16:
                            pending.insert(0, leftover)
                        pos = T
                        cu.append(T)
                        if rem > max_len:
                            max_len = rem

                self.batches_produced += 1
                batch = {
                    "input_ids": inp,
                    "target_ids": tgt,
                    "cu_seqlens": np.array(cu, dtype=np.int64),
                    "max_seqlen": int(max_len),
                    "state": {
                        "docs_consumed": dict(self.docs_consumed),
                        "batches_produced": self.batches_produced,
                    },
                }
                while not self._stop.is_set():
                    try:
                        self._queue.put(batch, timeout=1.0)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:
            self._error = e

    def next_batch(self, timeout: float = 180.0) -> dict:
        if self._error is not None:
            raise RuntimeError(f"DataLoader failed: {self._error}") from self._error
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            if self._error is not None:
                raise RuntimeError(f"DataLoader failed: {self._error}") from self._error
            raise TimeoutError(f"DataLoader timed out after {timeout}s")

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def build_fixed_validation_batches(
    tokenizer,
    total_tokens: int = 16384,
    max_doc_len: int = 2048,
    num_batches: int = 8,
    seed: int = 9999,
) -> list[dict]:
    loader = PackedVarlenDataLoader(
        tokenizer=tokenizer,
        sources=VAL_SOURCES,
        total_tokens=total_tokens,
        max_doc_len=max_doc_len,
        seed=seed,
        prefetch_batches=max(4, num_batches),
    )
    out = []
    try:
        for _ in range(num_batches):
            b = loader.next_batch(timeout=180.0)
            out.append({
                "input_ids": b["input_ids"],
                "target_ids": b["target_ids"],
                "cu_seqlens": b["cu_seqlens"],
                "max_seqlen": b["max_seqlen"],
            })
    finally:
        loader.close()
    return out
