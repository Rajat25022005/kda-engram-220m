# Phase 1 Smoke Test & Gate Summary (A100-SXM4-40GB)

| Metric | Vanilla 16L GQA (RoPE) | KDA (3:1) + Engram (2K) | KDA+Engram (8K) | KDA+Engram (16K) |
| :--- | :---: | :---: | :---: | :---: |
| Active / Total Params | 226.53M / 226.53M | 225.86M / 575.90M | same | same |
| Peak VRAM (GiB / 39.5 GiB) | 16.58 GiB | 26.08 GiB | 31.74 GiB | 31.74 GiB |
| Steady Throughput (tok/s) | 65,120 | **66,788** | **61,028** | **56,697** |
| Steps / Tokens (15 min) | 109 (57.1M) | 109 (57.1M) | 3 (probe) | 3 (probe) |
| Final Val Loss (15 min) | 6.1361 (ppl 462.2) | **5.9085 (ppl 368.2)** (pre-resume: 6.0928) | N/A | N/A |
| Resume Continuity | N/A | step_exact=True, loss 6.05077 -> 6.02072 (jump=0.0301) | N/A | N/A |

- **Projected 10.0h Stage 2A (2K):** `2.40B` tokens
- **Projected 3.5h Stage 2B (8K):** `0.77B` tokens
- **Projected 1.5h Stage 2C (16K):** `0.31B` tokens
- **Projected 15.0h Total:** **`3.48B` tokens**
