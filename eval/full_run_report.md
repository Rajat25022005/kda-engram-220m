# End-to-End Run Report — `kda-engram-220m`

**Project:** `kda-engram-220m` — 225.86M Active / 575.90M Total Hybrid Kimi Delta Attention (3:1) + DeepSeek Engram Language Model  
**Date:** December 25–27, 2026  
**Code Repository:** https://github.com/Rajat25022005/kda-engram-220m  
**Model Weights & Card:** https://huggingface.co/rajat5039/kda-engram-220m  
**Persistent Drive Root:** `/content/drive/MyDrive/kda_engram_220m`

---

## 1. Locked Architecture & Tokenizer

| Component | Specification |
| :--- | :--- |
| **Active Parameters** | `225,862,080` (`225.86M`) |
| **Engram Hash Table Parameters** | `350,042,112` (`350.04M`) across 16 distinct prime tables (Layers 2 & 9) |
| **Total Parameters** | `575,904,192` (`575.90M`) |
| **Backbone Dimensions** | `n_layers = 16`, `d_model = 1024`, `ffn_hidden = 2560` (`LigerSwiGLUMLP`), `rms_norm_eps = 1e-6`, tied embeddings |
| **3:1 Hybrid Attention Layout** | **12 KDA layers** (`fla.ops.kda.chunk_kda`, `H=16, D=64`, `safe_gate=True`, `lower_bound=-5.0`, L2 QK norm, Conv1d `k=4`, FP32 recurrent state) + **4 Global NoPE GQA layers** (0-indexed `3, 7, 11, 15`; `n_heads=16, n_kv_heads=4, head_dim=64`, QK-RMSNorm, FA2 `varlen_attn`) |
| **DeepSeek Engram Placement** | 0-indexed layers `1` and `8` (1-indexed Layers 2 & 9), pre-attention residual injection, 4× 2-gram + 4× 3-gram heads (`head_dim = 64`), zero-init depthwise Conv1d (`k=4`), `value_init_std = 0.02` |
| **Tokenizer** | Custom 32,768 BPE (`Llama3/Qwen2.5` regex + lossless `ByteLevel`), held-out unigram entropy `7.4719`, 10 reserved special tokens (`0..9`: `<\|pad\|>`, `<\|bos\|>`, `<\|eos\|>`, `<\|system\|>`, `<\|user\|>`, `<\|assistant\|>`, `<\|context\|>`, `<\|think\|>`, `</\|think\|>`, `<\|end\|>`) |
| **Engram Canonical Map** | Unicode NFKC + lowercase + whitespace strip: `23,913` unique IDs (**`27.02%` vocab compression**) |
| **Document Isolation** | 1D packed `cu_seqlens` passed through `chunk_kda`, `varlen_attn`, and Engram N-gram/Conv1d (`0.0` cross-doc bleed verified) |
| **Loss Function** | `LigerFusedLinearCrossEntropyLoss` (`ignore_index=-100`, never materializes `[T, 32768]` FP32 logits) |

---

## 2. Phase 0 & Phase 1 — Architecture Verification & Matched Baseline Gate (A100-SXM4-40GB)

- **Phase 0 (`tests/test_arch.py`):** `ALL_TESTS_PASSED` — verified exact parameter split (`225.86M` active / `350.04M` Engram), `0.0` cross-document gradient/logit bleed under `cu_seqlens`, BF16 forward+backward stability at `2048` / `8192` / `16384`, and `weight_decay = 0.0` isolation on untouched Engram table rows (`lr = 5x backbone_lr`).
- **Phase 1 Key Fixes Applied Before Gate Pass:**
  1. Rebuilt broken space-merging BPE tokenizer with Llama-3/Qwen2.5 word-boundary regex (`H_uni` dropped `9.32 → 7.47`; 15-min val loss improved `9.26 → 5.91`).
  2. Cast `embed(input_ids)` to autocast BF16 and zero-initialized `engram.conv_weight`.
  3. Removed 96 per-step CUDA D2H syncs (`55.8K → 66.8K tok/s`).

| Metric (15-Min Matched Gate, A100-40GB) | Vanilla 16L GQA (RoPE) | KDA (3:1) + Engram (2K) | KDA+Engram (8K Probe) | KDA+Engram (16K Probe) |
| :--- | :---: | :---: | :---: | :---: |
| Active / Total Params | `226.53M / 226.53M` | `225.86M / 575.90M` | `225.86M / 575.90M` | `225.86M / 575.90M` |
| Peak VRAM (GiB / 39.5 GiB) | `16.58 GiB` | `26.08 GiB` | `31.74 GiB` | `31.74 GiB` |
| Steady Throughput (`tok/s`) | `65,120` | **`66,788`** | **`61,028`** | **`56,697`** |
| Steps / Tokens | `109` (`57.1M`) | `109` (`57.1M`) | `3` | `3` |
| Final Val Loss (15 min) | `6.1361` (`ppl 462.2`) | **`5.9085` (`ppl 368.2`)** | — | — |
| Resume Continuity | — | `step_exact=True`, `6.05077 → 6.02072` | — | — |

**Gate Outcome:** KDA (3:1) + Engram beat the matched Vanilla 16L RoPE GQA baseline by **`-0.228` nats (`-20.3%` PPL)** while running **faster (`66,788` vs `65,120 tok/s`)**.

---

## 3. Phase 2 — 15-Hour A100 Pretraining (WSD + Ascending Context)

Constant global batch size: `524,288` tokens/step across all three context stages. Zero crashes, NaNs, or disconnects (`rc=0`).

| Stage | Context (`S`) | Duration | Steps (Cum.) | Tokens (Cum.) | Steady Speed | Peak VRAM | Key Metrics / Saved Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 2A** | `2,048` | `10.01h` (`600.5m`) | `4,088` | `2.143B` | `66,630 tok/s` | `26.08 GiB` | `final_train = 2.6375`, best `val_loss = 2.6732` (**`ppl = 14.49`**) → `ckpt_10h.pt` (`6.91 GB`) |
| **Stage 2B** | `8,192` | `3.51h` | `5,386` | `2.824B` | `60,192 tok/s` | `31.74 GiB` | ≥60% long docs (PG19, Wiki, FineWeb-Long), selective ckpt |
| **Stage 2C** | `16,384` | `1.51h` | `5,891` | `3.089B` | `56,885 tok/s` | `31.74 GiB` | Long docs + HotpotQA/SQuADv2 multi-chunk RAG; `final_train = 2.5403` |

- **Verified Pretrained Checkpoints on Drive:** `ckpt_10h.pt` (`6.91 GB`, step `4,088`) and `latest.pt` (`6.91 GB`, step `5,823`, `3.053B` tok = `14.79h / 15.0h`). *(Note: `ckpt_15h_pretrain.pt` was dropped by Colab DriveFS async upload on immediate teardown; fixed in Phase 3 by calling `drive.flush_and_unmount()` before `runtime.unassign()`.)*
- **Zero-Shot Pretrained Probe (on T4 prior to post-training):** `5/5 (100%)` exact 6-digit passkey NIAH across `2K (10/50/90%)`, `4K (50%)`, and `8K (50%)`; held-out FineWeb-Edu/Cosmopedia sample `ppl = 7.55`.

---

## 4. Phase 3 — NVIDIA L4 (24GB BF16) Post-Training

**L4 Memory Rule Enforced:** Froze all `350.04M` Engram table weights in BF16 (`~0.70 GB`, zero optimizer state) while running **full-parameter fine-tuning** (not LoRA) on all `225.86M` active backbone + Engram gate/projection/conv parameters.

| Stage | Init Checkpoint | Data & Recipe | Steps / Tokens | LR Schedule | Peak VRAM / Speed | Outcome & Saved Artifact |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Stage 3A (WSD Decay)** | `latest.pt` | Ultra-clean QA/textbook/Wiki/RAG mix (`S=8192`) | `343` steps / `89.92M` tok | `6e-4 → 0` cosine | `15.81 GiB` / `~13,070 tok/s` | Held-out 8K `val_loss`: **`2.8602 (ppl 17.47) → 2.7814 (ppl 16.14)`** → `ckpt_3a_decay.pt` (`1.60 GB`) |
| **Stage 3B (Full-FT SFT)** | `ckpt_3a_decay.pt` | `50,000` curated examples × 2 epochs (`20K` `smol-smoltalk` chat, `22.5K` 1–8 chunk Short-CoT RAG, `7.5K` unanswerable refusals; assistant-only `-100` mask) | `1,564` steps / `95.07M` tok | `8e-5 → 0` cosine | `11.16 GiB` / `~6.3s/step` (`175.8 min`) | Assistant loss **`2.31 → ~0.80–1.08`** → `ckpt_3b_sft.pt` (`1.60 GB`, **recommended default**) |
| **Stage 3C v2 (Hard-Neg + Chat ORPO)** | `ckpt_3b_sft.pt` | `2,048` hard preference pairs (`716` hard pos-RAG, `716` adversarial neg-RAG, `616` held-out `smol-smoltalk` chat); redesigned after halting an overfit v1 (`lr=3e-5` boilerplate saturation) | `128` steps / `3.27M` tok | `5e-6 → 0` cosine (`λ=0.25`) | `~8.0 GiB` / `~6.8s/step` (`15.25 min`) | Active ORPO term stayed non-zero (`0.47 → 0.16`), win rate **`25% → 75–94%`**, `sft` held at `0.56–0.85` → `ckpt_3c_orpo.pt` (`1.60 GB`) |

---

## 5. Phase 4 — Full Evaluation Suite (NVIDIA L4, Verified Cached Decode)

- **Exact Cached Decode Verification:** `max_abs_logit_diff = 0.0625` in BF16 between full parallel forward and incremental $O(1)$ KDA + 4L GQA KV cache.

### A. Perplexity, NIAH, Speed & Hybrid State Footprint (`ckpt_3c_orpo`)
| Context | Held-Out Loss | Perplexity | NIAH (10% / 50% / 90%) | Prefill (ms) | Decode (`tok/s`) | KDA State | 4L GQA KV | Total Hybrid State | Vanilla 16L GQA KV | RAM Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2,048`** | `2.9181` | **`18.51`** | `100% / 100% / 100%` | `51.4` | **`33.8`** | `3.4 MB` | `8.25 MB` | **`11.68 MB`** | `33.0 MB` | **64.6%** |
| **`8,192`** | `3.0848` | **`21.86`** | `100% / 100% / 100%` | `247.2` | **`33.8`** | `3.4 MB` | `32.25 MB` | **`35.68 MB`** | `129.0 MB` | **72.3%** |
| **`16,384`** | `3.2201` | **`25.03`** | `100% / 100% / 100%` | `533.8` | **`33.7`** | `3.4 MB` | `64.25 MB` | **`67.68 MB`** | `257.0 MB` | **73.7%** |

**Total NIAH Score:** **`27 / 27 (100.0%)`** across all depths from `2K` through `16K`, with flat decode throughput (`33.8 → 33.7 tok/s`).

### B. 75-Prompt RAG Faithfulness & Refusal Benchmark (`ckpt_3b_sft` vs `ckpt_3c_orpo`)
Evaluated on identical held-out SQuAD v2 multi-chunk prompts (`50` answerable + `25` unanswerable):

| Checkpoint | Factual Grounding (50 Ans.) | Unanswerable Refusal (25 Unans.) | False-Answer Hallucination | Combined Accuracy (75) | Avg `<\|think\|>` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ckpt_3b_sft`** (Default) | **`28.0%`** (`14/50`) | `40.0%` (`10/25`) | `60.0%` | `32.0%` (`24/75`) | `78.2` tok |
| **`ckpt_3c_orpo`** (High-Refusal) | `6.0%` (`3/50`) | **`84.0%`** (`21/25`) | **`16.0%`** | `32.0%` (`24/75`) | `42.3` tok |

**Diagnosis of Operating-Point Shift:** In Stage 3C v2, refusal responses appeared as *chosen* `716` times vs. *rejected* only `71` times on RAG pairs (~10:1 odds imbalance), shifting the decision threshold aggressively toward refusal. `ckpt_3b_sft` accurately locates and verbatim-quotes the right chunk across 3–5 distractors, making it the recommended default (`model.safetensors`), while `ckpt_3c_orpo` is published in `variants/` for strict low-hallucination refusal.

---

## 6. Live Apple M2 (MPS) Benchmarks & Real-World 8K–11.5K RAG Email Stress Test

**Local Hardware:** Apple M2, 16 GB Unified RAM, macOS 15.7.9, PyTorch 2.16.0 MPS (`src/inference.py`, standalone pure-PyTorch FP16 weights + FP32 KDA state, zero CUDA/Triton deps).

| Test Workload (Apple M2 MPS) | Checkpoint | Prompt Tokens | Prefill | Decode Speed | Hybrid State RAM | Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Model Load (Cold → MPS FP16)** | `ckpt_3b_sft.pt` | — | `1.52s` | — | `~1.15 GB` weights | Clean load (`0` missing keys) |
| **3-Chunk Grounded Short-CoT RAG** | `ckpt_3b_sft.pt` | `182` | `1.15s` | **`49.6 tok/s`** | `4.25 MB` | Verbatim-quoted Doc 2 & extracted `Dr. Elena Vance` |
| **Unanswerable RAG Refusal** | `ckpt_3c_orpo.pt` | `182` | `0.22s` | **`40.6 tok/s`** | `4.12 MB` | Clean `<\|think\|>` verification & refusal |
| **Multi-Turn Chat (2 turns)** | `ckpt_3b_sft.pt` | `~60–180` | — | **`47.1–47.3 tok/s`** | `3.77–4.26 MB` | Coherent multi-turn response |
| **2K NIAH Retrieval (50% depth)** | `ckpt_3b_sft.pt` / `3c` | `2,048` | `3.19s` | **`68.1 / 71.6 tok/s`** | `11.28 MB` (`3.21` + `8.07`) | **`Passkey HIT=True`** (`749318`) |
| **11.5K Dossier → Extraction/Email** | `ckpt_3b_sft.pt` | `11,513–11,548` | `19.2–19.6s` | `37.4–39.0 tok/s` | `48.87 MB` (`3.21` + `45.64`) | Systems passed; generation entered repetition/echo loop |
| **8.2K Non-Repetitive Dossier → Email** | `ckpt_3b_sft.pt` | `8,186` | `13.60s` | `43.8 tok/s` | `36.06 MB` (`3.21` + `32.84`) | Systems passed; hallucinated unrelated bullet loop |
| **Retrieve-Then-Draft RAG → Email** | `ckpt_3b_sft.pt` | `236` | `0.23s` | **`51.2 tok/s`** | `5.00 MB` | Partial pass: preserved client names, `Nov 18, 2026` cutover, and `Oct 28 10:00 AM CT` call; omitted `$12,500` credit & repeated greeting |

---

## 7. Engineering Lessons & Next Steps

1. **DriveFS Persistence:** Always run `os.sync()` followed by `google.colab.drive.flush_and_unmount()` (and verify via Drive API) before calling `runtime.unassign()` so background DriveFS uploads never truncate final checkpoints.
2. **Post-SFT ORPO Calibration:** Keep refusal-chosen vs. false-refusal-rejected pairs strictly **1:1 balanced**, match Stage 3B `<\|think\|>` templates exactly to prevent Step-1 format shock, mix ≥25–30% general chat pairs, and cap post-SFT LR around `4e-6–5e-6`.
3. **Scaling Beyond Single-Needle 8K/16K Recall:** While the 3:1 KDA + 4L NoPE GQA architecture proves 100% NIAH recall at 16K and 73.7% KV-cache RAM savings, complex multi-constraint synthesis over 8K+ documents requires (a) scaling pretraining well beyond `3.05B` tokens (e.g., `30B–100B+` tokens) and (b) dedicated 4K–8K long-context RAG-to-synthesis SFT data.

---

## 8. Published Artifacts & Quickstart

- **GitHub:** https://github.com/Rajat25022005/kda-engram-220m
- **Hugging Face:** https://huggingface.co/rajat5039/kda-engram-220m (`model.safetensors` = `ckpt_3b_sft`, `variants/ckpt_3c_orpo.safetensors` = `ckpt_3c_orpo`)
- **Run Locally on Mac / CUDA / CPU:**
  ```bash
  cd /Users/rajat/Documents/research/kda-engram-220m
  .venv/bin/python src/inference.py --ckpt checkpoints/ckpt_3b_sft.pt --interactive
  ```
