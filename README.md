# `kda-engram-220m`: Hybrid Kimi Delta Attention (3:1) + DeepSeek Engram Conditional Memory

[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-rajat5039%2Fkda--engram--220m-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/rajat5039/kda-engram-220m)
[![Research Report](https://img.shields.io/badge/Report-Full%20Run%20Log-0969DA)](eval/full_run_report.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-A100%20%7C%20L4%20%7C%20Apple%20MPS-EE4C2C?logo=pytorch&logoColor=white)](src/inference.py)

> **An open ML systems & architecture research study** investigating whether a **225.86M-active / 575.90M-total** hybrid linear-attention language model — combining **3:1 Kimi Delta Attention (KDA) + Global NoPE GQA** with **DeepSeek Engram** static N-gram hash memory — outperforms a parameter-matched dense Transformer under a single-GPU academic compute budget (**15h A100-40GB pretraining + ~5h L4-24GB post-training**), while preserving exact **16K** retrieval and cutting KV-cache memory by **73.7%**.

- **Weights & Model Card:** [huggingface.co/rajat5039/kda-engram-220m](https://huggingface.co/rajat5039/kda-engram-220m) (`model.safetensors` + `variants/ckpt_3c_orpo.safetensors`)
- **Full Technical Run Log:** [`eval/full_run_report.md`](eval/full_run_report.md)
- **Phase 4 Quantitative Eval:** [`eval/report.md`](eval/report.md) · [`eval/eval_results.json`](eval/eval_results.json)
- **Unedited Apple M2 Prompt/Reply Transcripts (2K–11.5K):** [`eval/mac_test_transcript.md`](eval/mac_test_transcript.md)

---

## Abstract & Research Questions

Standard dense Transformers suffer from $O(L)$ KV-cache memory growth at long contexts and expend dense feed-forward compute memorizing local lexical patterns. Recent architectural lines address these bottlenecks separately: **Kimi Linear / Kimi Delta Attention (KDA)** compresses 75% of attention layers into $O(1)$-state per-channel delta-rule recurrences interleaved 3:1 with NoPE full attention, while **DeepSeek Engram** offloads local N-gram memory into large, constant-time hashed embedding tables decoupled from active FLOPs.

This project builds, verifies, pretrains, post-trains, and stress-tests the **joint composition** of both mechanisms from scratch under transparent, reproducible single-GPU constraints:

1. **RQ1 (Iso-Token Quality & Throughput):** Does a 3:1 KDA + Engram hybrid beat a parameter-matched 16-layer dense RoPE GQA Transformer in wall-clock & iso-token validation loss?  
   → **Yes:** **`-0.2276` nats (`-20.3%` PPL: `368.2` vs. `462.2`)** at **higher throughput (`66,788` vs. `65,120 tok/s`)** on A100-40GB (`logs/phase1_gate_report.md`).
2. **RQ2 (Long-Context Retrieval & KV-Cache Scaling):** Does 3:1 KDA + 4-layer NoPE GQA retain exact long-range retrieval out to `16,384` tokens while cutting inference state memory?  
   → **Yes:** **`27/27` (`100.0%`)** Needle-in-a-Haystack accuracy across `10%`, `50%`, and `90%` depths at `2K`, `8K`, and `16K`, cutting total state RAM by **`73.7%`** at `16K` (`67.68 MB` vs. `257.0 MB` vanilla 16L GQA) with flat decode throughput (`33.8 → 33.7 tok/s` on L4).
3. **RQ3 (Memory-Constrained Post-Training):** Can a `575.90M`-total Engram hybrid undergo full-parameter 8K post-training (without LoRA) on a single 24 GB GPU?  
   → **Yes:** Freezing the `350.04M` Engram lookup tables in BF16 (`~0.70 GB` VRAM, zero optimizer state) frees enough memory for full-parameter BF16 fine-tuning of all `225.86M` active weights at `S=8192` (`11.16–15.81 GiB` peak VRAM on NVIDIA L4).
4. **RQ4 (Alignment Dynamics & Capability Boundaries at 3B Tokens):** Where do ORPO grounding calibration and 8K–11.5K real-world RAG synthesis succeed or break at the `226M` / `3.05B`-token scale?  
   → Documented transparently in **Empirical Findings & Negative Results** below (including the 10:1 ORPO refusal-odds shift and the retrieval-vs-synthesis gap on live 8.2K/11.5K email drafting).

---

## Architecture & Mathematical Formulation

```mermaid
flowchart TB
    IN["Input Token IDs x_t (vocab=32,768)"] --> EMB["Tied Embedding (33.55M) -> h_0 (d=1024)"]
    IN --> NFKC["NFKC Canonical Map (32,768 -> 23,913, -27.02%)"]
    NFKC --> ENG2["DeepSeek Engram @ Layer 2\n8 Prime Tables (175.0M) + Gate + Conv1d(k=4)"]
    NFKC --> ENG9["DeepSeek Engram @ Layer 9\n8 Prime Tables (175.0M) + Gate + Conv1d(k=4)"]

    EMB --> B1["Layers 1–3: 3x KDA (O(1) state, H=16, D=64)\n(Engram injected pre-attn at L2)"]
    ENG2 -.-> B1
    B1 --> G1["Layer 4: Global NoPE GQA (4:1 GQA, QK-RMSNorm)"]
    G1 --> B2["Layers 5–7: 3x KDA"]
    B2 --> G2["Layer 8: Global NoPE GQA"]
    G2 --> B3["Layers 9–11: 3x KDA\n(Engram injected pre-attn at L9)"]
    ENG9 -.-> B3
    B3 --> G3["Layer 12: Global NoPE GQA"]
    G3 --> B4["Layers 13–15: 3x KDA"]
    B4 --> G4["Layer 16: Global NoPE GQA"]
    G4 --> OUT["RMSNorm + Tied LM Head / Liger Fused CE"]
```

### 1. Kimi Delta Attention (12 of 16 Layers)

Each KDA layer computes a fused projection $[q, k, v, f_a, \beta_{\text{raw}}, g_a] = W_{\text{in}}\,\text{RMSNorm}(h)$, applies a zero-bleed causal depthwise `Conv1d(k=4)` + SiLU to $(q, k, v)$, normalizes $q, k$ with $\ell_2$ norm, and updates an FP32 recurrent state $S_t \in \mathbb{R}^{H \times D \times D}$ ($H=16, D=64$) via per-channel diagonal decay and the delta rule (`fla.ops.kda.chunk_kda`, `safe_gate=True`, $\ell = -5.0$):

$$g_t = \ell \cdot \sigma\!\left(\exp(A_{\log}) \odot (W_{f_b} f_{a,t} + b_{\Delta t})\right), \qquad \gamma_t = \exp(g_t), \qquad \beta_t = \sigma(\beta_{\text{raw},t})$$

$$S_t = \text{diag}(\gamma_t)\,S_{t-1} + \beta_t\, k_t \left(v_t - k_t^\top \text{diag}(\gamma_t) S_{t-1}\right)^\top, \qquad o_t = q_t^\top S_t$$

Outputs pass through sigmoid-gated RMSNorm (`FusedRMSNormGated`) before residual projection. Because $S_t$ has fixed size $16 \times 64 \times 64$ in FP32, all **12 KDA layers together consume a constant `3.4 MB` of state regardless of context length**.

### 2. Global NoPE GQA (Layers 4, 8, 12, 16)

Every 4th layer uses standard Grouped-Query Attention (`n_heads = 16`, `n_kv_heads = 4`, `head_dim = 64`) with **NoPE** (no RoPE; positional order is supplied by KDA recurrence), QK-RMSNorm, and FlashAttention-2 `varlen_attn`. Retaining only 4 global KV-cache layers reduces asymptotic KV memory by **4× (`75%`)** relative to a 16-layer GQA baseline.

### 3. DeepSeek Engram Conditional Memory (Layers 2 & 9)

Token IDs are mapped via a static Unicode NFKC + lowercase + whitespace-stripped canonical lookup table (`32,768 → 23,913` IDs, `27.02%` compression). At Layers 2 and 9 (pre-attention), sliding 2-grams and 3-grams (strictly masked across `cu_seqlens` document boundaries) are hashed via SplitMix32-style multi-head functions into **16 distinct prime-sized tables** (`8` per layer, `head_dim = 64`, `5,469,408` total rows = `350.04M` params):

$$e_t = \text{Concat}_{m=1}^{8}\!\left[E_m\!\left(\text{hash}_m(\phi(x_{t-n+1:t})) \bmod P_m\right)\right] \in \mathbb{R}^{512}$$

$$\alpha_t = \sigma\!\left(\frac{\langle \text{RMSNorm}(h_t),\ \text{RMSNorm}(W_K e_t) \rangle}{\sqrt{d}}\right), \qquad \tilde{v}_t = \alpha_t \odot (W_V e_t)$$

$$\Delta h_t^{\text{engram}} = \tilde{v}_t + \text{SiLU}\!\left(\text{Conv1d}_{k=4}\!\left(\text{RMSNorm}(\tilde{v}_t)\right)\right)$$

`Conv1d` weights are zero-initialized so step 0 enters cleanly via $\tilde{v}_t$. During pretraining, Engram tables use a dedicated optimizer group (`lr = 5 × backbone_lr = 3e-3`, `weight_decay = 0.0`, verified `0.0` delta on untouched rows).

### Parameter Breakdown

| Module | Exact Parameters | Share | Compute Regime |
| :--- | :---: | :---: | :--- |
| Tied Token Embeddings (`32,768 × 1024`) | `33,554,432` (`33.55M`) | `5.83%` | Active |
| 12× Kimi Delta Attention Mixers | `53,846,976` (`53.85M`) | `9.35%` | Active |
| 4× Global NoPE GQA Mixers | `10,486,272` (`10.49M`) | `1.82%` | Active |
| 16× SwiGLU FFNs (`1024 → 2560 → 1024`) | `125,829,120` (`125.83M`) | `21.85%` | Active |
| 2× Engram Active Projections, Norms & `Conv1d` | `2,111,488` (`2.11M`) | `0.37%` | Active |
| Layer & Final RMSNorms | `33,792` (`0.03M`) | `0.01%` | Active |
| **Active Backbone Subtotal** | **`225,862,080` (`225.86M`)** | **`39.22%`** | **Dense Active** |
| 2× DeepSeek Engram Prime Tables (`5,469,408 × 64`) | `350,042,112` (`350.04M`) | `60.78%` | $O(1)$ Sparse Lookup |
| **Total Parameters** | **`575,904,192` (`575.90M`)** | **`100.00%`** | — |

---

## Experimental Results

### 1. Controlled Iso-Token Baseline Gate (Phase 1, A100-SXM4-40GB)

Head-to-head 15-minute run (`109` steps, `57.1M` tokens, identical `524,288` tok/step packed stream, `logs/phase1_gate_report.md`):

| Metric | Vanilla 16L GQA (RoPE) | KDA (3:1) + Engram (`2K`) | KDA+Engram (`8K`) | KDA+Engram (`16K`) |
| :--- | :---: | :---: | :---: | :---: |
| Active / Total Params | `226.53M / 226.53M` | `225.86M / 575.90M` | `225.86M / 575.90M` | `225.86M / 575.90M` |
| Peak VRAM (`GiB / 39.5`) | `16.58 GiB` | `26.08 GiB` | `31.74 GiB` | `31.74 GiB` |
| Steady Throughput (`tok/s`) | `65,120` | **`66,788`** (`+2.6%`) | **`61,028`** | **`56,697`** |
| Held-Out Val Loss (15 min) | `6.1361` (`ppl 462.2`) | **`5.9085` (`ppl 368.2`)** | — | — |
| Delta vs. Dense Baseline | — | **`-0.2276` nats (`-20.3%` PPL)** | — | — |
| Exact Resume Verification | — | `step_exact=True` (`6.0508 → 6.0207`) | — | — |

### 2. Long-Context Perplexity, NIAH & KV-Cache Scaling (Phase 4, NVIDIA L4)

Exact cached recurrent + KV decode verified against full parallel forward pass: **`max_abs_logit_diff = 0.0625`** in BF16 (`eval/report.md`, `eval/eval_results.json`):

| Context ($L$) | Held-Out Loss / PPL | NIAH (`10%` / `50%` / `90%`) | Prefill (ms) | Decode (`tok/s`) | KDA State (MB) | 4L GQA KV (MB) | Total Hybrid State (MB) | Vanilla 16L GQA KV (MB) | State RAM Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2,048`** | `2.9181` / **`18.51`** | `3/3 · 3/3 · 3/3` (**100%**) | `51.44` | **`33.8`** | `3.4` | `8.25` | **`11.68`** | `33.0` | **64.6%** |
| **`8,192`** | `3.0848` / **`21.86`** | `3/3 · 3/3 · 3/3` (**100%**) | `247.21` | **`33.8`** | `3.4` | `32.25` | **`35.68`** | `129.0` | **72.3%** |
| **`16,384`** | `3.2201` / **`25.03`** | `3/3 · 3/3 · 3/3` (**100%**) | `533.82` | **`33.7`** | `3.4` | `64.25` | **`67.68`** | `257.0` | **73.7%** |

**Key Systems Result:** Total NIAH is **`27/27` (`100.0%`)** up to `16,384` tokens, decode throughput stays **flat (`33.8 → 33.7 tok/s`)** across an 8× context increase, and KDA state stays strictly constant at **`3.4 MB`**.

### 3. On-Device Edge Inference Scaling (Apple M2, 16 GB Unified RAM, FP16)

Measured live using standalone `src/inference.py` (PyTorch 2.16.0 MPS, zero CUDA/Triton deps, `~1.15 GB` weights, `1.52s` load time; full transcripts in [`eval/mac_test_transcript.md`](eval/mac_test_transcript.md)):

| Prompt Length | Workload | Checkpoint | Prefill | Decode Speed | Hybrid State RAM (`KDA + 4L KV`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `182` tok | 3-Chunk Grounded Short-CoT RAG | `ckpt_3b_sft` | `1.15s` | **`49.6 tok/s`** | `4.25 MB` |
| `236` tok | Retrieve-Then-Draft Client Email | `ckpt_3b_sft` | `0.23s` | **`51.2 tok/s`** | `5.00 MB` |
| `2,048` tok | 2K NIAH (`Passkey HIT=True`) | `ckpt_3b_sft` / `3c` | `3.19s` | **`68.1 / 71.6 tok/s`** | `11.28 MB` (`3.21 + 8.07`) |
| `8,186` tok | 8.2K Enterprise Dossier Prefill + Gen | `ckpt_3b_sft` | `13.60s` | **`43.8 tok/s`** | `36.06 MB` (`3.21 + 32.84`) |
| `11,548` tok | 11.5K 10-Doc Dossier Prefill + Gen | `ckpt_3b_sft` | `19.18s` | **`37.4 tok/s`** | `48.87 MB` (`3.21 + 45.64`) |

### 4. Adversarial 75-Prompt RAG Faithfulness & Refusal Study (`ckpt_3b_sft` vs. `ckpt_3c_orpo`)

Evaluated identically on held-out multi-chunk SQuAD v2 (`50` answerable + `25` unanswerable, 3–6 chunks/prompt):

| Checkpoint | Factual Grounding (`50` Ans.) | Unanswerable Refusal (`25` Unans.) | False-Answer Hallucination | Combined Acc (`75`) | Avg `<|think|>` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ckpt_3b_sft`** (Full-FT SFT — Default) | **`28.0%`** (`14/50`) | `40.0%` (`10/25`) | `60.0%` | `32.0%` (`24/75`) | `78.2` tok |
| **`ckpt_3c_orpo`** (Hard-Neg ORPO) | `6.0%` (`3/50`) | **`84.0%`** (`21/25`) | **`16.0%`** | `32.0%` (`24/75`) | `42.3` tok |

---

## Training Trajectory & Compute Budget

| Stage | GPU & Time | Context (`S`) | Tokens | LR Schedule | Key Metric / Artifact |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Phase 0 (`test_arch.py`)** | A100-40GB | `2K / 8K / 16K` | Unit tests | — | `0.0` `cu_seqlens` bleed, `0.0` untouched Engram `wd=0` delta |
| **Phase 2A (Pretrain)** | A100-40GB (`10.01h`) | `2,048` | `2.143B` | WSD `6e-4` (`3e-3` Engram) | Best held-out **`val_loss = 2.6732` (`ppl = 14.49`)** → `ckpt_10h.pt` |
| **Phase 2B (Long Ctx)** | A100-40GB (`3.51h`) | `8,192` | `+681M` (`2.824B`) | Stable `6e-4` | ≥60% long docs (PG-19, Long Wiki, Long FineWeb) |
| **Phase 2C (16K + RAG)** | A100-40GB (`1.51h`) | `16,384` | `+265M` (`3.089B`) | Stable `6e-4` | Long docs + multi-chunk HotpotQA/SQuAD v2 (`latest.pt` @ `3.053B`) |
| **Phase 3A (WSD Decay)** | L4-24GB (`~2.0h`) | `8,192` | `89.9M` | Cosine `6e-4 → 0` | **Frozen-Engram Full-FT** (`15.81 GiB`); 8K `val_ppl 17.47 → 16.14` |
| **Phase 3B (SFT)** | L4-24GB (`2.93h`) | `8,192` | `95.1M` (`50K × 2 ep`) | Cosine `8e-5 → 0` | Assistant loss `2.31 → 0.80–1.08` (`11.16 GiB`) → **`ckpt_3b_sft.pt`** |
| **Phase 3C v2 (ORPO)** | L4-24GB (`0.25h`) | `4,096` | `3.27M` (`2,048` pairs) | Cosine `5e-6 → 0` | Active ORPO term `0.47 → 0.16`, win `25% → 75–94%` → **`ckpt_3c_orpo.pt`** |

---

## Empirical Findings, Ablations & Honest Negative Results

We document both wins and failure modes observed during development:

1. **Tokenizer Pre-Tokenization Pathology (`-3.35` nats swing):** Our initial 32K BPE lacked a word-boundary regex, causing cross-space multi-word merges (`H_uni = 9.32`) and stalling Phase 1 loss at `9.26`. Switching to a Llama-3/Qwen2.5 regex + single-digit split dropped `H_uni → 7.47` and 15-min val loss `9.26 → 5.91`.
2. **D2H Synchronization & Zero-Init Engram Conv1d:** Eliminating 96 per-step CUDA D2H syncs (`loss.item()` inside grad-accum and unsized `repeat_interleave`) raised A100 throughput from `55.8K → 66.8K tok/s`; zero-initializing `engram.conv_weight` prevented step-0 residual noise amplification.
3. **ORPO Failure Modes in Post-SFT Alignment (v1 vs. v2):**
   - *v1 Collapse:* Using a shorter `<|think|>` template than Stage 3B spiked Step-1 SFT NLL to `3.24`, and `lr = 3e-5` memorized the narrow boilerplate down to `sft = 0.08` in 30 steps (collapsing the ORPO penalty `loss - sft` to `0.0001`). We halted v1 before overwriting `ckpt_3b_sft.pt`.
   - *v2 Refusal-Odds Imbalance:* Matching Stage 3B templates, introducing adversarial in-context distractors, mixing 30% held-out `smol-smoltalk` chat pairs, and dropping LR to `5e-6` kept ORPO gradients genuinely active (`0.47 → 0.16`, win `25% → 75–94%`). However, because refusals were *chosen* `716` times vs. *rejected* only `71` times (`10:1` ratio), the policy became overly conservative (`84%` refusal, `6%` answerable grounding). A strictly **1:1 refusal-balanced ORPO** pass is the clean fix.
4. **Retrieval vs. Long-Context Synthesis Gap at 226M / 3.05B Tokens:** Although the architecture achieves **`100%` NIAH retrieval at 16K** and runs `11.5K`-token prefills cleanly on an M2 MacBook (`48.9 MB` state), live stress tests ([`eval/mac_test_transcript.md`](eval/mac_test_transcript.md)) show that **single-shot 8.2K–11.5K multi-constraint email composition** still breaks down into repetition/hallucination loops, whereas **retrieve-then-draft RAG** (`236` tok top chunk → email at `51.2 tok/s`) extracts key dates/names cleanly. Bridging exact retrieval to long-context synthesis requires scaling pretraining tokens (`30B–100B+`) and adding 4K–8K long-context synthesis SFT data.

---

## Quickstart: Run Locally (Apple Silicon MPS / CUDA / CPU)

`src/inference.py` is standalone and requires **no CUDA, Triton, or FlashAttention** (`pip install torch safetensors tokenizers numpy huggingface_hub`):

```bash
git clone https://github.com/Rajat25022005/kda-engram-220m.git
cd kda-engram-220m
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download BF16 safetensors weights from Hugging Face (~1.15 GB default)
hf download rajat5039/kda-engram-220m model.safetensors --local-dir checkpoints

# Run the 4-part live demo (Grounded RAG, Refusal, Multi-Turn Chat, 2K NIAH)
python src/inference.py --ckpt checkpoints/model.safetensors --demo

# Interactive chat & RAG CLI (/rag <passage>, /clear, /quit)
python src/inference.py --ckpt checkpoints/model.safetensors --interactive
```

### Reproducing Training & Evaluation (A100 / L4)

```bash
pip install "flash-linear-attention>=0.6.2" "liger-kernel>=0.5.0" "datasets>=3.0.0"
export DRIVE_ROOT="$PWD"

python tests/test_arch.py            # Phase 0: architecture & 0.0 cu_seqlens bleed checks
python src/run_phase1_smoke.py       # Phase 1: matched Vanilla GQA vs KDA+Engram gate
python src/run_phase2_pretrain.py    # Phase 2: 15h A100 2K -> 8K -> 16K pretraining
python src/run_phase3_posttrain.py   # Phase 3 (3A/3B/3C) + Phase 4 eval on L4-24GB
```

---

## Repository Structure

```text
kda-engram-220m/
├── src/
│   ├── config.py                # ModelConfig, 16 Engram primes, matched Vanilla GQA baseline
│   ├── engram.py                # DeepSeek Engram N-gram memory + zero-bleed varlen Conv1d
│   ├── model.py                 # KDAEngramLM, FusedKDALayer, GlobalGQAAttention, optimizer groups
│   ├── data.py                  # Streaming 1D cu_seqlens-packed dataloader (2K / 8K / 16K)
│   ├── train.py                 # Resumable A100/L4 BF16 pretraining & WSD scheduler
│   ├── posttrain.py             # Frozen-Engram Full-FT Stage 3A Decay, 3B SFT, 3C ORPO
│   ├── eval.py                  # Phase 4 2K/8K/16K PPL, NIAH, 75-prompt RAG & speed/RAM harness
│   ├── inference.py             # Standalone Apple MPS / CUDA / CPU inference & interactive CLI
│   ├── run_phase{1,2,3}_*.py    # End-to-end resumable stage orchestrators
│   └── live_dashboard*.py       # Real-time training telemetry dashboards
├── tests/test_arch.py           # Phase 0 architecture, isolation & Engram wd=0.0 unit tests
├── tokenizer/                   # Custom 32K BPE tokenizer + NFKC canonical_map.npy
├── eval/
│   ├── full_run_report.md       # Complete Phase 0–4 + Apple M2 technical run report
│   ├── report.md                # Phase 4 evaluation report & 3B vs 3C comparison
│   ├── eval_results.json        # Machine-readable Phase 4 metrics
│   └── mac_test_transcript.md   # Unedited Apple M2 prompt/reply transcripts (2K–11.5K)
└── logs/phase1_gate_report.md   # Phase 1 iso-token Vanilla GQA vs KDA+Engram gate table
```

## Citation

If you build on this architecture implementation, evaluation harness, or empirical findings:

```bibtex
@misc{malik2026kdaengram220m,
  title  = {kda-engram-220m: Empirical Study of 3:1 Kimi Delta Attention and DeepSeek Engram Conditional Memory under Single-GPU Budgets},
  author = {Malik, Rajat},
  year   = {2026},
  url    = {https://github.com/Rajat25022005/kda-engram-220m}
}
```

## License

Released under the [MIT License](LICENSE).
