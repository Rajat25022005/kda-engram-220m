# `kda-engram-220m`

[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-rajat5039%2Fkda--engram--220m-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/rajat5039/kda-engram-220m)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-BF16%20%2F%20MPS%20%2F%20CPU-EE4C2C?logo=pytorch&logoColor=white)](src/inference.py)

From-scratch **225.86M Active / 575.90M Total** hybrid linear-attention language model combining **3:1 Kimi Delta Attention (KDA) + Global NoPE GQA** with **DeepSeek Engram** conditional N-gram hash memory, trained end-to-end across **2K → 8K → 16K** contexts on a single A100-40GB + L4-24GB budget.

- **Pretrained & Post-Trained Weights:** [huggingface.co/rajat5039/kda-engram-220m](https://huggingface.co/rajat5039/kda-engram-220m)
- **Long-Context Retrieval:** **`27/27` (`100.0%`)** Needle-in-a-Haystack accuracy across `2K`, `8K`, and `16K` at `10%`, `50%`, and `90%` depths.
- **Inference Memory Savings:** **`73.7%` state/KV-cache RAM reduction** at `16K` context (`67.68 MB` hybrid state vs. `257.0 MB` for a matched 16-layer GQA KV cache), with flat decode throughput (`33.8 → 33.7 tok/s` on NVIDIA L4) and constant `3.4 MB` KDA recurrent state.
- **Zero-Dependency Local Inference:** `src/inference.py` runs natively on **Apple Silicon (MPS)**, **CUDA**, and **CPU** with no Triton or FlashAttention requirement.

---

## Architecture Overview

`kda-engram-220m` pairs an $O(1)$-state delta-rule linear attention backbone with sparse full attention and static conditional N-gram lookup tables (`src/config.py`, `src/model.py`, `src/engram.py`).

| Component | Specification |
| :--- | :--- |
| **Parameter Split** | **`225.86M` active** backbone + **`350.04M` Engram** hash tables (`5,469,408 × 64`) = **`575.90M` total** |
| **Backbone Geometry** | `16` layers, `d_model = 1024`, `ffn_hidden = 2560` (SwiGLU), `rms_norm_eps = 1e-6`, tied word embeddings |
| **3:1 Hybrid Attention Layout** | `12` **Kimi Delta Attention (KDA)** layers + `4` **Global NoPE GQA** layers at 1-indexed Layers **4, 8, 12, 16** (0-indexed `3, 7, 11, 15`) |
| **Head Geometry** | `16` query heads × `64` head dim (`1024`); `4:1` GQA (`4` KV heads) on the 4 global NoPE layers |
| **KDA Recurrence** | Fused `QKV + f_a + beta + g_a` projection, zero-bleed causal depthwise `Conv1d(k=4)` + SiLU, `fla.ops.kda.chunk_kda` (`safe_gate=True`, `lower_bound=-5.0`, L2 QK norm, per-channel diagonal decay, `state_v_first=True`), sigmoid-gated `FusedRMSNormGated` |
| **DeepSeek Engram Memory** | Injected before attention at 1-indexed **Layer 2** and **Layer 9** (0-indexed `1, 8`); **16 distinct prime tables** total (per layer: `4×` 2-gram + `4×` 3-gram heads, `head_dim = 64`, `engram_dim = 512`), packed into one contiguous table per layer for a single gather; SplitMix32-style 32-bit hashing, context-aware RMSNorm dot-product sigmoid gate, zero-init zero-bleed causal depthwise `Conv1d(k=4)` + SiLU |
| **Custom Tokenizer & NFKC Map** | `32,768` custom BPE (`Llama3/Qwen2.5` pre-tokenizer regex + ByteLevel, held-out unigram entropy `7.4719`), `10` reserved special tokens (`<|pad|>` … `<|end|>` including `<|context|>`, `<|think|>`, `</|think|>`), NFKC canonical mapping compressing `32,768 → 23,913` IDs (**`27.02%` compression**) |
| **Packing & Sequence Isolation** | Zero-bleed 1D `cu_seqlens` packing (`doc_ids` masks applied across KDA, FA2 `varlen_attn`, KDA QKV `Conv1d`, Engram 2-gram/3-gram lookbacks, and Engram `Conv1d`) |
| **Training Kernels** | `LigerSwiGLUMLP`, `LigerFusedLinearCrossEntropyLoss` (zero `[T, 32768]` FP32 logit materialization), native PyTorch FA2 `varlen_attn`, `torch.compile` on pure-PyTorch frontends |

### Layer Map (1-Indexed)

```text
L1(KDA) → L2(Engram+KDA) → L3(KDA) → L4(NoPE GQA) →
L5(KDA) → L6(KDA)        → L7(KDA) → L8(NoPE GQA) →
L9(Engram+KDA) → L10(KDA) → L11(KDA) → L12(NoPE GQA) →
L13(KDA) → L14(KDA)      → L15(KDA) → L16(NoPE GQA)
```

Prime table sizes (`src/config.py`):
- **Layer 2:** `(269987, 270001, 270029, 270059, 413521, 413551, 413579, 413597)`
- **Layer 9:** `(270071, 270097, 270121, 270143, 413629, 413653, 413681, 413689)`

---

## End-to-End Training Recipe

| Phase | Hardware | Context & Batch | Data / Objective | Key Settings & Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0: Arch Verification** (`tests/test_arch.py`) | A100-40GB | `2K` / `8K` / `16K` | Unit & numerical checks | Exact param counts (`225.86M / 575.90M`), `0.0` cross-doc `cu_seqlens` logit/grad bleed at non-chunk boundary `split_pt=389`, BF16 fwd+bwd+Fused AdamW pass, `wd=0.0` untouched-row Engram check (`0.0` delta) |
| **Phase 1: Matched Baseline Gate** (`src/run_phase1_smoke.py`) | A100-40GB | `2K` (`524,288` tok/step) + `8K`/`16K` probes | 15-min matched FineWeb-Edu/Cosmopedia/Math/Code run (`57.1M` tok) | KDA+Engram beats matched 16L Vanilla GQA by **`-0.2276` nats** (`5.9085` vs `6.1361`) at higher throughput (`66,788` vs `65,120` tok/s); exact step resume continuity verified |
| **Phase 2: Pretraining** (`src/run_phase2_pretrain.py`) | A100-40GB (`15h`) | `2K → 8K → 16K`, constant `524,288` tok/step | **3.053B tokens** at `latest.pt` (**3.089B** at step `5,891`):<br>• **2A (10h, 2K):** FineWeb-Edu 65%, Cosmopedia-v2 25%, FineMath-4plus 5%, CodeSearchNet Python 5%<br>• **2B (3.5h, 8K):** 60% long docs (PG-19, Long Wiki, Long FineWeb) + 40% refresh<br>• **2C (1.5h, 16K):** 60% long docs + 25% multi-chunk HotpotQA/SQuAD v2 + 15% refresh | WSD stable schedule (`warmup=120`, `backbone_lr=6e-4`, `wd=0.1`; `engram_lr=3e-3` (`5×`), `wd=0.0`, Fused AdamW `betas=(0.9, 0.95)`, `grad_clip=1.0`, selective ckpt at `8K`/`16K`). **Stage 2A held-out `val_loss = 2.6732` (`ppl = 14.49`)** |
| **Phase 3A: WSD Cosine Decay** (`src/posttrain.py`) | L4-24GB | `8K` (`262,144` tok/step) | **`89.9M` tokens**: Cosmopedia-v2 30%, FineWeb-Edu 25%, HotpotQA 20%, SQuAD v2 10%, Long Wiki 10%, FineMath 5% | **Frozen-Engram Full-FT:** all `350.04M` Engram tables frozen in BF16 (`~0.70 GB` VRAM, 0 opt state); full-parameter FT on all `225.86M` active params. `lr: 6e-4 → 0`, `wd=0.1`. **8K `val_loss 2.8602 → 2.7814` (`ppl 17.47 → 16.14`)** |
| **Phase 3B: Chat + Short-CoT RAG SFT** (`ckpt_3b_sft.pt`) | L4-24GB | `8K` (`65,536` tok/step) | `50K` examples × `2` epochs (**`95.1M` tokens**): 40% multi-turn chat (`smol-smoltalk`), 45% grounded 1–8 chunk `<|think|>` RAG (`SQuAD v2` + `HotpotQA`), 15% unanswerable refusal | Frozen-Engram Full-FT (`lr=8e-5`, `wd=0.05`, cosine decay); loss masked strictly to assistant turns (`<|think|> ... </|think|> answer <|end|> <|eos|>`) |
| **Phase 3C v2: Hard-Negative + Chat ORPO** (`ckpt_3c_orpo.pt`) | L4-24GB | `4K` (`16` pairs/step) | `2,048` preference pairs: 35% hard positive-RAG, 35% hard unanswerable-RAG, 30% held-out `smol-smoltalk` chat | Frozen-Engram Full-FT (`lr=5e-6`, `wd=0.01`, `orpo_lambda=0.25`); exact token-averaged log-odds via `LigerFusedLinearCrossEntropyLoss` |

---

## Verified Evaluation Results

All numbers below are taken directly from [`logs/phase1_gate_report.md`](logs/phase1_gate_report.md), [`eval/report.md`](eval/report.md), and [`eval/eval_results.json`](eval/eval_results.json).

### 1. Phase 1 Matched Baseline Gate (A100-SXM4-40GB)

| Metric | Vanilla 16L GQA (RoPE) | KDA (3:1) + Engram (`2K`) | KDA+Engram (`8K`) | KDA+Engram (`16K`) |
| :--- | :---: | :---: | :---: | :---: |
| Active / Total Params | `226.53M / 226.53M` | `225.86M / 575.90M` | `225.86M / 575.90M` | `225.86M / 575.90M` |
| Peak VRAM (GiB / 39.5 GiB) | `16.58 GiB` | `26.08 GiB` | `31.74 GiB` | `31.74 GiB` |
| Steady Throughput (tok/s) | `65,120` | **`66,788`** | **`61,028`** | **`56,697`** |
| Steps / Tokens (15 min) | `109` (`57.1M`) | `109` (`57.1M`) | `3` (probe) | `3` (probe) |
| Final Val Loss (15 min) | `6.1361` (`ppl 462.2`) | **`5.9085` (`ppl 368.2`)** | N/A | N/A |
| Resume Continuity | N/A | `step_exact=True`, loss `6.05077 → 6.02072` (`Δ=0.0301`) | N/A | N/A |

### 2. Phase 4 Long-Context Perplexity, NIAH & Memory Footprint (NVIDIA L4, `ckpt_3c_orpo`)

Cached recurrent + KV decode equivalence vs. full forward pass: max abs logit diff = **`0.0625`** (BF16).

| Context | Held-Out Loss | Perplexity | Eval Tokens | NIAH (10% / 50% / 90%) | Prefill (ms) | Decode (tok/s) | KDA State (MB) | 4L GQA KV (MB) | Total Hybrid State (MB) | Vanilla 16L GQA KV (MB) | State RAM Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2048` | `2.9181` | **`18.51`** | `32,768` | `3/3` · `3/3` · `3/3` (**100%**) | `51.44` | **`33.8`** | `3.4` | `8.25` | **`11.68`** | `33.0` | `64.6%` |
| `8192` | `3.0848` | **`21.86`** | `65,536` | `3/3` · `3/3` · `3/3` (**100%**) | `247.21` | **`33.8`** | `3.4` | `32.25` | **`35.68`** | `129.0` | `72.3%` |
| `16384` | `3.2201` | **`25.03`** | `65,536` | `3/3` · `3/3` · `3/3` (**100%**) | `533.82` | **`33.7`** | `3.4` | `64.25` | **`67.68`** | `257.0` | **`73.7%`** |

Overall NIAH score: **`27/27` (`100.0%`)** across `2K`, `8K`, and `16K`.

### 3. RAG Faithfulness & Refusal Tradeoff (`ckpt_3b_sft` vs. `ckpt_3c_orpo`)

Evaluated on the exact same 75-prompt adversarial multi-chunk SQuAD v2 validation benchmark (`50` answerable + `25` unanswerable, 3–6 chunks per prompt):

| Checkpoint | Factual Grounding (`50` Answerable) | Unanswerable Refusal (`25` Unanswerable) | False-Answer Hallucination | Combined Accuracy (`75` Total) | Avg `<|think|>` Length |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ckpt_3b_sft`** (Stage 3B Full-FT SFT) | **`28.0%`** (`14/50`) | `40.0%` (`10/25`) | `60.0%` | `32.0%` (`24/75`) | `78.2` tok |
| **`ckpt_3c_orpo`** (Stage 3C Hard-Neg ORPO) | `6.0%` (`3/50`) | **`84.0%`** (`21/25`) | **`16.0%`** | `32.0%` (`24/75`) | `42.3` tok |

#### Honest Limitations & Operating-Point Guidance

- **Choose the checkpoint for your operating point:** Both checkpoints reach identical `32.0%` combined accuracy on the 75-prompt adversarial benchmark, sitting at opposite ends of the precision/recall frontier:
  - **`ckpt_3b_sft.pt` (`1.60 GB`)** is the stronger default for **answerable extractive RAG and verbatim quoting** (`28.0%` exact grounding with `78.2`-token `<|think|>` traces), at the cost of a `60.0%` false-answer rate on unanswerable prompts.
  - **`ckpt_3c_orpo.pt` (`1.60 GB`)** cuts false-answer hallucinations to **`16.0%`** (`84.0%` unanswerable refusal accuracy, `27/27` NIAH up to `16K`), but became over-conservative on answerable questions (`6.0%` grounding).
- **Root cause of Stage 3C over-refusal:** Stage 3C contained a **10:1 refusal odds imbalance** (`716` refusal-chosen pairs vs. `71` false-refusal-rejected pairs), biasing the policy toward refusing ambiguous multi-chunk prompts.
- **Small-scale chat ceiling:** At `225.86M` active parameters and `3.05B` pretraining tokens, open-ended conceptual chat can still repeat phrases or drift factually (see qualitative samples in [`eval/report.md`](eval/report.md)). In-context extraction and needle retrieval are substantially more reliable than parametric recall.
- **Next step:** A 1:1 refusal-balanced ORPO pass (`256` refusal-chosen vs. `256` false-refusal-rejected + `256` same-passage span negatives) is the clearest path to combining `ckpt_3b_sft`'s extractive recall with `ckpt_3c_orpo`'s low hallucination rate.

---

## Quickstart: Local Inference (Apple Silicon MPS / CUDA / CPU)

`src/inference.py` is completely standalone (zero CUDA, Triton, or FlashAttention dependencies) and implements exact $O(1)$-state KDA decoding (`FP16` weights + `FP32` recurrent state on MPS, `~1.15 GB` unified RAM), 4-layer NoPE GQA KV cache, and Layer 2/9 Engram N-gram hashing.

### 1. Install Dependencies

```bash
git clone https://github.com/Rajat25022005/kda-engram-220m.git
cd kda-engram-220m
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Weights from Hugging Face

Download `ckpt_3b_sft.pt` (recommended default for extractive RAG & chat) or `ckpt_3c_orpo.pt` (strict refusal / low hallucination) from [`rajat5039/kda-engram-220m`](https://huggingface.co/rajat5039/kda-engram-220m):

```bash
hf download rajat5039/kda-engram-220m --local-dir checkpoints
```

> `src/inference.py` loads both `.pt` and `.safetensors` checkpoints directly and uses the bundled `tokenizer/tokenizer.json` and `tokenizer/canonical_map.npy` included in this repository.

### 3. Run the Live Demo or Interactive CLI

```bash
# 4-part live showcase: Grounded Short-CoT RAG, Unanswerable Refusal, Multi-Turn Chat, and 2K NIAH
python src/inference.py --ckpt checkpoints/ckpt_3b_sft.pt --demo

# Interactive multi-turn chat & RAG CLI (commands: /rag <chunk>, /clear, /quit)
python src/inference.py --ckpt checkpoints/ckpt_3b_sft.pt --interactive

# Single-turn prompt with explicit device selection (auto | mps | cuda | cpu)
python src/inference.py --ckpt checkpoints/ckpt_3b_sft.pt --device auto --prompt "Summarize how linear attention reduces KV-cache memory."
```

### Verified Apple Silicon (M2 MPS) Local Inference (`ckpt_3b_sft.pt`)

Measured live on **Apple M2** (16 GB unified RAM, macOS 15.7.9, PyTorch 2.16.0 MPS, FP16 weights + FP32 KDA recurrent state):

| Metric | Measured (`ckpt_3b_sft.pt` on M2 MPS) |
| :--- | :--- |
| **Checkpoint Load Time** | `1.52s` |
| **Decode Speed Range** | **`47.1–68.1 tok/s`** |
| **Grounded Multi-Chunk RAG** | `49.6 tok/s` |
| **Multi-Turn Chat** | `47.1–47.3 tok/s` |
| **2,048-Token NIAH** | **`68.1 tok/s`** (`Passkey HIT=True`, `3.21 MB` KDA + `8.07 MB` 4L GQA KV state) |

---

## Reproducing Training & Evaluation (NVIDIA A100 / L4)

Training, post-training, architecture tests, and Phase 4 evaluation require a Linux CUDA environment with `flash-linear-attention`, `liger-kernel`, and `datasets`:

```bash
pip install -r requirements.txt
pip install "flash-linear-attention>=0.6.2" "liger-kernel>=0.5.0" "datasets>=3.0.0"
```

Set `DRIVE_ROOT` to your local workspace directory (defaults to `/content/drive/MyDrive/kda_engram_220m` for Colab Drive persistence):

```bash
export DRIVE_ROOT="$PWD"

# Phase 0: Verify param counts, 0.0 cu_seqlens bleed, BF16 2K/8K/16K steps, Engram wd=0.0
python tests/test_arch.py

# Phase 1: 30-min matched Vanilla 16L GQA vs. KDA+Engram gate + 8K/16K probes (A100-40GB)
python src/run_phase1_smoke.py

# Phase 2: Resumable 15-hour A100 pretraining (Stage 2A 2K -> 2B 8K -> 2C 16K)
python src/run_phase2_pretrain.py

# Phase 3 + Phase 4: Frozen-Engram Full-FT Decay (3A), SFT (3B), ORPO (3C) + Full Eval (L4-24GB)
python src/run_phase3_posttrain.py

# Standalone Phase 4 evaluation on any checkpoint tag inside $DRIVE_ROOT/checkpoints/
python src/eval.py --drive-root "$DRIVE_ROOT" --ckpt ckpt_3b_sft
```

---

## Repository Structure

```text
kda-engram-220m/
├── src/
│   ├── config.py                # ModelConfig, 16 Engram primes, matched Vanilla GQA baseline config
│   ├── engram.py                # DeepSeek Engram N-gram hash memory + zero-bleed varlen Conv1d
│   ├── model.py                 # KDAEngramLM, FusedKDALayer, GlobalGQAAttention, optimizer groups
│   ├── data.py                  # Streaming 1D cu_seqlens-packed dataloader (Stages 2A / 2B / 2C)
│   ├── train.py                 # Resumable A100/L4 BF16 pretraining & WSD scheduler CLI
│   ├── posttrain.py             # Frozen-Engram Full-FT Stage 3A Decay, 3B SFT, and 3C ORPO
│   ├── eval.py                  # Phase 4 2K/8K/16K PPL, NIAH, 75-prompt RAG & speed/RAM harness
│   ├── inference.py             # Standalone Apple Silicon MPS / CUDA / CPU inference & chat CLI
│   ├── run_phase1_smoke.py      # Phase 1 matched Vanilla GQA baseline gate orchestrator
│   ├── run_phase2_pretrain.py   # Phase 2 resumable 15-hour 2K -> 8K -> 16K orchestrator
│   ├── run_phase3_posttrain.py  # Phase 3 (3A/3B/3C) + Phase 4 L4 orchestrator
│   ├── test_pretrained.py       # Pretrained base-model completion & Turing/Ampere verification
│   ├── live_dashboard.py        # Phase 2 live A100 training telemetry dashboard
│   └── live_dashboard_phase3.py # Phase 3 & 4 live L4 post-training dashboard
├── tests/
│   └── test_arch.py             # Phase 0 architecture, isolation & Engram wd=0.0 test suite
├── tokenizer/
│   ├── tokenizer.json           # Locked 32,768 custom BPE tokenizer
│   ├── canonical_map.npy        # NFKC canonical lookup map (27.02% compression, 23,913 IDs)
│   └── tokenizer_meta.json      # Special token IDs, entropy & compression metadata
├── eval/
│   ├── report.md                # Full Phase 4 evaluation report + 3B vs 3C comparison
│   └── eval_results.json        # Machine-readable Phase 4 metrics & qualitative samples
├── logs/
│   └── phase1_gate_report.md    # Phase 1 matched Vanilla 16L GQA vs KDA+Engram gate table
├── requirements.txt
└── LICENSE
```

## License

Released under the [MIT License](LICENSE).
