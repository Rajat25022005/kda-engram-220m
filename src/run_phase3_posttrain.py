"""Resumable Phase 3 (L4 24GB Post-Training) + Phase 4 (Full Evaluation) Orchestrator.

Calibrated to measured NVIDIA L4 (23 GiB, CC 8.9) throughput (~12.5K tok/s @ S=8192, peak 15.8 GiB):
- Stage 3A (~2.0h): WSD Cosine Decay (6e-4 -> 0) over 90M ultra-clean QA/textbook/retrieval tokens @ S=8192 -> ckpt_3a_decay.pt
- Stage 3B (~1.9h): 50K curated Chat (40%) + Grounded 1-8 chunk Short-CoT <|think|> RAG (45%) + Unanswerable Refusal (15%) SFT (2 ep) -> ckpt_3b_sft.pt
- Stage 3C (~0.9h): Grounding ORPO on 5K chosen/rejected pairs -> ckpt_3c_orpo.pt
- Phase 4  (~0.3h): Full 2K/8K/16K PPL, NIAH (10/50/90%), 75-prompt RAG Faithfulness & Refusal, Chat & Speed -> eval/report.md

Memory Rule: Freezes all 350M Engram tables in BF16 (~0.70 GB VRAM, 0 opt state) and runs FULL-PARAMETER FT
on all 225.9M active backbone + Engram gate/proj/conv parameters. Saves lightweight weights-only (~1.15 GB) checkpoints.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/kda_engram_220m"))
SRC_DIR = DRIVE_ROOT / "src"
CKPT_DIR = DRIVE_ROOT / "checkpoints"
EVAL_DIR = DRIVE_ROOT / "eval"


def run_cmd(label: str, cmd: list[str], env: dict[str, str]):
    print(f"\n================ {label} ================", flush=True)
    print(">>>", " ".join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, env=env)
    print(f">>> {label} finished rc={p.returncode} in {(time.time()-t0)/60.0:.2f} min", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed with rc={p.returncode}")


def main():
    t_all = time.time()
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"

    s3a_tokens = os.environ.get("STAGE3A_TOKENS", "90000000")
    s3a_micro = os.environ.get("STAGE3A_MICRO_TOKENS", "16384")
    s3a_start_step = os.environ.get("STAGE3A_START_STEP", "0")
    s3a_start_tokens = os.environ.get("STAGE3A_START_TOKENS", "0")
    init_ckpt = os.environ.get("PHASE3_INIT_CKPT", "latest")

    # Stage 3A: WSD Cosine Decay / Annealing (S=8192, static T=16384 -> --compile safe, 6e-4 -> exact 0)
    if not (CKPT_DIR / "ckpt_3a_decay.pt").exists():
        run_cmd(
            "STAGE 3A: WSD COSINE DECAY / ANNEALING (S=8192, 90M TOK, 6e-4 -> 0)",
            [
                sys.executable, str(SRC_DIR / "posttrain.py"),
                "--stage", "3a_decay",
                "--drive-root", str(DRIVE_ROOT),
                "--init-from", init_ckpt,
                "--save-tag", "ckpt_3a_decay",
                "--seq-len", "8192",
                "--micro-tokens", s3a_micro,
                "--global-tokens-per-step", "262144",
                "--target-tokens", s3a_tokens,
                "--start-step", s3a_start_step,
                "--start-tokens", s3a_start_tokens,
                "--lr", "6e-4",
                "--weight-decay", "0.1",
                "--max-minutes", "150",
                "--compile",
                "--seed", "42",
            ],
            env,
        )
    else:
        print("[Skip] Found existing ckpt_3a_decay.pt", flush=True)

    # Stage 3B: Chat (40%) + Grounded Short-CoT RAG (45%) + Unanswerable Refusal (15%) SFT
    # Note: omit --compile since packed varlen SFT batches have slightly varying T (avoids Inductor recompiles)
    if not (CKPT_DIR / "ckpt_3b_sft.pt").exists():
        run_cmd(
            "STAGE 3B: CHAT + GROUNDED SHORT-COT RAG + REFUSAL SFT (50K EX, 2 EP)",
            [
                sys.executable, str(SRC_DIR / "posttrain.py"),
                "--stage", "3b_sft",
                "--drive-root", str(DRIVE_ROOT),
                "--init-from", "ckpt_3a_decay",
                "--save-tag", "ckpt_3b_sft",
                "--seq-len", "8192",
                "--micro-tokens", "8192",
                "--global-tokens-per-step", "65536",
                "--lr", "8e-5",
                "--weight-decay", "0.05",
                "--epochs", "2",
                "--n-chat", "20000",
                "--n-rag-pos", "22500",
                "--n-rag-neg", "7500",
                "--max-minutes", "200",
                "--seed", "42",
            ],
            env,
        )
    else:
        print("[Skip] Found existing ckpt_3b_sft.pt", flush=True)

    # Stage 3C: Hard-Negative Grounding + Chat-Preserving ORPO (2,048 pairs, conservative 5e-6 post-SFT LR)
    if not (CKPT_DIR / "ckpt_3c_orpo.pt").exists():
        run_cmd(
            "STAGE 3C: HARD-NEGATIVE GROUNDING + CHAT ORPO (2,048 PAIRS, LR=5e-6)",
            [
                sys.executable, str(SRC_DIR / "posttrain.py"),
                "--stage", "3c_orpo",
                "--drive-root", str(DRIVE_ROOT),
                "--init-from", "ckpt_3b_sft",
                "--save-tag", "ckpt_3c_orpo",
                "--seq-len", "4096",
                "--lr", "5e-6",
                "--weight-decay", "0.01",
                "--n-orpo-pairs", "2048",
                "--orpo-batch-pairs", "16",
                "--orpo-lambda", "0.25",
                "--max-minutes", "60",
                "--seed", "1337",
            ],
            env,
        )
    else:
        print("[Skip] Found existing ckpt_3c_orpo.pt", flush=True)

    # Phase 4: Full Evaluation & Handoff Report
    if not (EVAL_DIR / "report.md").exists():
        run_cmd(
            "PHASE 4: FULL EVALUATION & HANDOFF REPORT (2K/8K/16K PPL, NIAH, RAG, CHAT)",
            [
                sys.executable, str(SRC_DIR / "eval.py"),
                "--drive-root", str(DRIVE_ROOT),
                "--ckpt", "ckpt_3c_orpo",
            ],
            env,
        )
    else:
        print("[Skip] Found existing eval/report.md", flush=True)

    os.sync()
    print(f"\n=== ALL PHASE 3 & PHASE 4 STAGES COMPLETE in {(time.time()-t_all)/3600.0:.2f}h ===", flush=True)


if __name__ == "__main__":
    main()
