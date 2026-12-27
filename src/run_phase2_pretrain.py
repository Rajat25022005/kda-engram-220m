"""Resumable 15-Hour A100 Pretraining Orchestrator (Phase 2: WSD Stable + 2K -> 8K -> 16K).

Session-resilient: if Colab disconnects at any point, re-running this script inspects
`${DRIVE_ROOT}/checkpoints/phase2_progress.json` and `latest.pt` metadata to resume
the exact active stage with exact remaining wall-clock budget, preserving model weights,
optimizer state, scheduler state, RNG state, global step, token count, and dataloader offset.

Stages (constant 524,288 global tokens/step across every context jump):
- Stage 2A (Hours 0.0 - 10.0 | S=2048, T=16384, accum=32): FineWeb-Edu 65% + Cosmopedia 25% + Math/Code 10%.
  Saves immutable `${DRIVE_ROOT}/checkpoints/ckpt_10h.pt` at Hour 10.0.
- Stage 2B (Hours 10.0 - 13.5 | S=8192, T=32768, accum=16, selective ckpt): >= 60% long docs (>= 4K tokens).
- Stage 2C (Hours 13.5 - 15.0 | S=16384, T=32768, accum=16, selective ckpt): long docs + multi-chunk retrieval contexts.
  Saves final `${DRIVE_ROOT}/checkpoints/ckpt_15h_pretrain.pt`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/kda_engram_220m"))
SRC_DIR = DRIVE_ROOT / "src"
CKPT_DIR = DRIVE_ROOT / "checkpoints"
LOGS_DIR = DRIVE_ROOT / "logs"
PROGRESS_PATH = CKPT_DIR / "phase2_progress.json"

STAGE_2A_HOURS = 10.0
STAGE_2B_HOURS = 3.5
STAGE_2C_HOURS = 1.5
CUM_2A_SEC = STAGE_2A_HOURS * 3600.0
CUM_2B_SEC = (STAGE_2A_HOURS + STAGE_2B_HOURS) * 3600.0
CUM_2C_SEC = (STAGE_2A_HOURS + STAGE_2B_HOURS + STAGE_2C_HOURS) * 3600.0


def load_progress() -> dict:
    if PROGRESS_PATH.exists():
        return json.loads(PROGRESS_PATH.read_text())
    return {
        "stage_2a_done": False,
        "stage_2b_done": False,
        "stage_2c_done": False,
    }


def save_progress(prog: dict):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROGRESS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(prog, indent=2))
    tmp.replace(PROGRESS_PATH)


def peek_ckpt_meta(tag: str) -> dict | None:
    p = CKPT_DIR / f"{tag}.pt"
    if not p.exists():
        return None
    mp = CKPT_DIR / f"{tag}_meta.json"
    if mp.exists():
        try:
            return json.loads(mp.read_text())
        except Exception:
            pass
    payload = torch.load(p, map_location="cpu", weights_only=False)
    meta = dict(payload.get("meta", {}))
    del payload
    return meta


def run_stage(label: str, args: list[str], env: dict[str, str]):
    print(f"\n================ {label} ================", flush=True)
    cmd = [sys.executable, str(SRC_DIR / "train.py"), *args]
    print(">>>", " ".join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, env=env)
    print(f">>> {label} exited rc={p.returncode} in {(time.time()-t0)/3600.0:.2f}h", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed with rc={p.returncode}")


def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    prog = load_progress()

    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"

    common = [
        "--drive-root", str(DRIVE_ROOT),
        "--arch", "kda_engram",
        "--global-tokens-per-step", "524288",
        "--backbone-lr", "6e-4",
        "--engram-lr-mult", "5.0",
        "--backbone-wd", "0.1",
        "--grad-clip", "1.0",
        "--warmup-steps", "120",
        "--schedule-mode", "wsd_stable",
        "--compile",
        "--ckpt-every-minutes", "25.0",
        "--periodic-ckpt-tag", "latest",
        "--eval-every-steps", "200",
        "--val-batches", "6",
        "--log-every-steps", "10",
        "--seed", "42",
    ]

    # ---------- STAGE 2A (Hours 0.0 -> 10.0 | S=2048) ----------
    if not prog["stage_2a_done"]:
        if (CKPT_DIR / "ckpt_10h.pt").exists():
            print("[Phase2] Found existing immutable ckpt_10h.pt -> marking Stage 2A done.", flush=True)
            prog["stage_2a_done"] = True
            save_progress(prog)
        else:
            meta = peek_ckpt_meta("latest")
            resume_args: list[str] = []
            already_sec = 0.0
            if meta is not None and meta.get("run_name") == "phase2a_2k":
                already_sec = float(meta.get("elapsed_train_sec", 0.0))
                resume_args = ["--resume-from", "latest"]
                print(f"[Phase2A] Resuming from latest.pt (step={meta.get('step')}, elapsed={already_sec/3600.0:.2f}h)", flush=True)
            else:
                resume_args = ["--eval-at-start"]

            rem_min = max(1.0, (CUM_2A_SEC - already_sec) / 60.0)
            run_stage(
                f"STAGE 2A (S=2048, rem={rem_min/60.0:.2f}h / {STAGE_2A_HOURS:.1f}h)",
                [
                    *common,
                    "--run-name", "phase2a_2k",
                    "--seq-len", "2048",
                    "--micro-tokens", "16384",
                    "--data-mix", "stage_2a",
                    "--max-minutes", f"{rem_min:.2f}",
                    "--final-ckpt-tag", "ckpt_10h",
                    *resume_args,
                ],
                env,
            )
            # Keep latest.pt synced to ckpt_10h.pt so downstream resume always works
            shutil.copy2(CKPT_DIR / "ckpt_10h.pt", CKPT_DIR / "latest.pt")
            prog["stage_2a_done"] = True
            save_progress(prog)

    # ---------- STAGE 2B (Hours 10.0 -> 13.5 | S=8192) ----------
    if not prog["stage_2b_done"]:
        meta = peek_ckpt_meta("latest")
        if meta is not None and meta.get("run_name") == "phase2b_8k":
            already_sec = float(meta.get("elapsed_train_sec", CUM_2A_SEC))
            resume_args = ["--resume-from", "latest"]
            print(f"[Phase2B] Resuming from latest.pt (step={meta.get('step')}, total_elapsed={already_sec/3600.0:.2f}h)", flush=True)
        else:
            already_sec = CUM_2A_SEC
            resume_args = ["--resume-from", "ckpt_10h", "--reset-data-on-resume"]
            print("[Phase2B] Starting Stage 2B (S=8192) cleanly from immutable ckpt_10h.pt", flush=True)

        rem_min = max(1.0, (CUM_2B_SEC - already_sec) / 60.0)
        run_stage(
            f"STAGE 2B (S=8192, rem={rem_min/60.0:.2f}h / {STAGE_2B_HOURS:.1f}h)",
            [
                *common,
                "--run-name", "phase2b_8k",
                "--seq-len", "8192",
                "--micro-tokens", "32768",
                "--data-mix", "stage_2b_long",
                "--grad-ckpt",
                "--max-minutes", f"{rem_min:.2f}",
                "--final-ckpt-tag", "latest",
                *resume_args,
            ],
            env,
        )
        prog["stage_2b_done"] = True
        save_progress(prog)

    # ---------- STAGE 2C (Hours 13.5 -> 15.0 | S=16384) ----------
    if not prog["stage_2c_done"]:
        meta = peek_ckpt_meta("latest")
        if meta is not None and meta.get("run_name") == "phase2c_16k":
            already_sec = float(meta.get("elapsed_train_sec", CUM_2B_SEC))
            resume_args = ["--resume-from", "latest"]
            print(f"[Phase2C] Resuming from latest.pt (step={meta.get('step')}, total_elapsed={already_sec/3600.0:.2f}h)", flush=True)
        else:
            already_sec = CUM_2B_SEC
            resume_args = ["--resume-from", "latest", "--reset-data-on-resume"]
            print("[Phase2C] Starting Stage 2C (S=16384) cleanly from Stage 2B final latest.pt", flush=True)

        rem_min = max(1.0, (CUM_2C_SEC - already_sec) / 60.0)
        run_stage(
            f"STAGE 2C (S=16384, rem={rem_min/60.0:.2f}h / {STAGE_2C_HOURS:.1f}h)",
            [
                *common,
                "--run-name", "phase2c_16k",
                "--seq-len", "16384",
                "--micro-tokens", "32768",
                "--data-mix", "stage_2c_long_rag",
                "--grad-ckpt",
                "--max-minutes", f"{rem_min:.2f}",
                "--final-ckpt-tag", "ckpt_15h_pretrain",
                *resume_args,
            ],
            env,
        )
        prog["stage_2c_done"] = True
        save_progress(prog)

    print("\n=== PHASE 2 (15-HOUR PRETRAINING) COMPLETE! Saved ckpt_15h_pretrain.pt ===", flush=True)


if __name__ == "__main__":
    main()
