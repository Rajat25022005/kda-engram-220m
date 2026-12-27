"""Phase 1 Mandatory 30-Minute Smoke Test & Gate Runner (A100-SXM4-40GB).

Runs:
1. 15-min matched Vanilla 16-layer GQA (RoPE, FA2 varlen, 226.5M) baseline at S=2048 (524,288 tok/step).
2. 13-min KDA (3:1) + DeepSeek Engram (225.9M active / 575.9M total) at S=2048 -> atomic checkpoint save.
3. Full checkpoint reload + 2.5-min resumed KDA+Engram run (verifies exact step & smooth loss continuity).
4. Brief S=8192 & S=16384 throughput/VRAM probes (2 steps each at 524,288 tok/step with selective ckpt).
5. Emits Phase 1 Gate Summary Table to ${DRIVE_ROOT}/logs/phase1_gate_report.{json,md} and STOPS at Gate!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/kda_engram_220m"))
SRC_DIR = DRIVE_ROOT / "src"
LOGS_DIR = DRIVE_ROOT / "logs"
CKPT_DIR = DRIVE_ROOT / "checkpoints"


def run_step(label: str, args: list[str], env: dict[str, str]):
    print(f"\n================ {label} ================", flush=True)
    cmd = [sys.executable, str(SRC_DIR / "train.py"), *args]
    print(">>>", " ".join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, env=env)
    print(f">>> {label} finished rc={p.returncode} in {(time.time()-t0)/60.0:.2f} min", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed with rc={p.returncode}")


def main():
    t_all = time.time()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"

    # Clear prior Phase 1 smoke metrics so summaries are fresh
    for fn in (
        "phase1_baseline_gqa_metrics.jsonl",
        "phase1_kda_engram_part1_metrics.jsonl",
        "phase1_kda_engram_resumed_metrics.jsonl",
        "phase1_kda_engram_8k_probe_metrics.jsonl",
        "phase1_kda_engram_16k_probe_metrics.jsonl",
    ):
        p = LOGS_DIR / fn
        if p.exists():
            p.unlink()

    common = [
        "--drive-root", str(DRIVE_ROOT),
        "--global-tokens-per-step", "524288",
        "--backbone-lr", "6e-4",
        "--engram-lr-mult", "5.0",
        "--backbone-wd", "0.1",
        "--warmup-steps", "30",
        "--compile",
        "--disable-wandb",
        "--seed", "42",
    ]

    # 1. 15-min matched Vanilla 16L GQA (RoPE) baseline @ S=2048
    run_step("PHASE 1A: 15-MIN VANILLA 16L GQA BASELINE (S=2048)", [
        *common,
        "--run-name", "phase1_baseline_gqa",
        "--arch", "vanilla_gqa",
        "--seq-len", "2048",
        "--micro-tokens", "16384",
        "--data-mix", "stage_2a",
        "--max-minutes", "15.0",
        "--ckpt-every-minutes", "0",
        "--no-save-final",
        "--eval-every-steps", "25",
        "--eval-at-start",
        "--val-batches", "4",
        "--log-every-steps", "5",
    ], env)

    # 2. 13-min KDA (3:1) + DeepSeek Engram @ S=2048 + atomic checkpoint save
    run_step("PHASE 1B-1: 13-MIN KDA (3:1) + ENGRAM (S=2048) + SAVE", [
        *common,
        "--run-name", "phase1_kda_engram_part1",
        "--arch", "kda_engram",
        "--seq-len", "2048",
        "--micro-tokens", "16384",
        "--data-mix", "stage_2a",
        "--max-minutes", "13.0",
        "--ckpt-every-minutes", "0",
        "--final-ckpt-tag", "phase1_resume_test",
        "--eval-every-steps", "25",
        "--eval-at-start",
        "--val-batches", "4",
        "--log-every-steps", "5",
    ], env)

    # 3. Full reload + 2.5-min resumed KDA + Engram run (verifies exact continuity)
    run_step("PHASE 1B-2: FULL CHECKPOINT RESUME + 2.5-MIN CONTINUITY CHECK", [
        *common,
        "--run-name", "phase1_kda_engram_resumed",
        "--arch", "kda_engram",
        "--seq-len", "2048",
        "--micro-tokens", "16384",
        "--data-mix", "stage_2a",
        "--resume-from", "phase1_resume_test",
        "--max-minutes", "2.5",
        "--ckpt-every-minutes", "0",
        "--no-save-final",
        "--eval-every-steps", "10",
        "--val-batches", "4",
        "--log-every-steps", "2",
    ], env)

    # 4. Brief S=8192 & S=16384 3-step VRAM & throughput probes (selective ckpt, T=32768 optimal)
    run_step("PHASE 1C: S=8192 PROBE (3 STEPS, SELECTIVE CKPT, T=32768)", [
        *common,
        "--run-name", "phase1_kda_engram_8k_probe",
        "--arch", "kda_engram",
        "--seq-len", "8192",
        "--micro-tokens", "32768",
        "--data-mix", "stage_2b_long",
        "--grad-ckpt",
        "--max-steps", "3",
        "--ckpt-every-minutes", "0",
        "--no-save-final",
        "--eval-every-steps", "0",
        "--val-batches", "2",
        "--log-every-steps", "1",
    ], env)

    run_step("PHASE 1D: S=16384 PROBE (3 STEPS, SELECTIVE CKPT, T=32768)", [
        *common,
        "--run-name", "phase1_kda_engram_16k_probe",
        "--arch", "kda_engram",
        "--seq-len", "16384",
        "--micro-tokens", "32768",
        "--data-mix", "stage_2b_long",
        "--grad-ckpt",
        "--max-steps", "3",
        "--ckpt-every-minutes", "0",
        "--no-save-final",
        "--eval-every-steps", "0",
        "--val-batches", "2",
        "--log-every-steps", "1",
    ], env)

    # Clean up temporary smoke checkpoint file (~6.9 GB) to save Drive quota
    tmp_ckpt = CKPT_DIR / "phase1_resume_test.pt"
    if tmp_ckpt.exists():
        tmp_ckpt.unlink()

    # Build Phase 1 Gate Summary Table
    base_s = json.loads((LOGS_DIR / "phase1_baseline_gqa_summary.json").read_text())
    kda1_s = json.loads((LOGS_DIR / "phase1_kda_engram_part1_summary.json").read_text())
    kdar_s = json.loads((LOGS_DIR / "phase1_kda_engram_resumed_summary.json").read_text())
    p8k_s = json.loads((LOGS_DIR / "phase1_kda_engram_8k_probe_summary.json").read_text())
    p16k_s = json.loads((LOGS_DIR / "phase1_kda_engram_16k_probe_summary.json").read_text())

    res_rows = [json.loads(l) for l in (LOGS_DIR / "phase1_kda_engram_resumed_metrics.jsonl").read_text().splitlines() if "train_loss" in l]
    last_pre = kda1_s.get("final_train_loss")
    first_post = res_rows[0]["train_loss"] if res_rows else None
    step_exact = bool(res_rows and res_rows[0]["step"] == kda1_s["final_step"] + 1)
    jump = round(abs(first_post - last_pre), 4) if (last_pre is not None and first_post is not None) else None

    tps_2k = kda1_s["steady_tok_per_sec"]
    tps_8k = p8k_s["steady_tok_per_sec"]
    tps_16k = p16k_s["steady_tok_per_sec"]
    proj_2a = tps_2k * 10.0 * 3600.0
    proj_2b = tps_8k * 3.5 * 3600.0
    proj_2c = tps_16k * 1.5 * 3600.0
    proj_total = proj_2a + proj_2b + proj_2c

    report = {
        "baseline_gqa_15m": base_s,
        "kda_engram_13m": kda1_s,
        "kda_engram_resumed_2_5m": kdar_s,
        "probe_8k": p8k_s,
        "probe_16k": p16k_s,
        "resume_continuity": {
            "exact_step_match": step_exact,
            "last_train_loss_before_save": last_pre,
            "first_train_loss_after_resume": first_post,
            "abs_jump": jump,
        },
        "projected_15h_tokens": {
            "stage_2a_10h_2k_B": round(proj_2a / 1e9, 2),
            "stage_2b_3_5h_8k_B": round(proj_2b / 1e9, 2),
            "stage_2c_1_5h_16k_B": round(proj_2c / 1e9, 2),
            "total_15h_B": round(proj_total / 1e9, 2),
        },
        "total_wall_min": round((time.time() - t_all) / 60.0, 2),
        "status": "PHASE1_COMPLETE_AWAITING_GATE_APPROVAL",
    }
    (LOGS_DIR / "phase1_gate_report.json").write_text(json.dumps(report, indent=2))

    md = "\n".join([
        "# Phase 1 Smoke Test & Gate Summary (A100-SXM4-40GB)",
        "",
        "| Metric | Vanilla 16L GQA (RoPE) | KDA (3:1) + Engram (2K) | KDA+Engram (8K) | KDA+Engram (16K) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Active / Total Params | {base_s['param_counts']['active_params']/1e6:.2f}M / {base_s['param_counts']['total_params']/1e6:.2f}M | {kda1_s['param_counts']['active_params']/1e6:.2f}M / {kda1_s['param_counts']['total_params']/1e6:.2f}M | same | same |",
        f"| Peak VRAM (GiB / 39.5 GiB) | {base_s['peak_vram_gib']} GiB | {kda1_s['peak_vram_gib']} GiB | {p8k_s['peak_vram_gib']} GiB | {p16k_s['peak_vram_gib']} GiB |",
        f"| Steady Throughput (tok/s) | {base_s['steady_tok_per_sec']:,.0f} | **{tps_2k:,.0f}** | **{tps_8k:,.0f}** | **{tps_16k:,.0f}** |",
        f"| Steps / Tokens (15 min) | {base_s['final_step']} ({base_s['tokens_seen']/1e6:.1f}M) | {kdar_s['final_step']} ({kdar_s['tokens_seen']/1e6:.1f}M) | 3 (probe) | 3 (probe) |",
        f"| Final Val Loss (15 min) | {base_s['final_val_loss']:.4f} | **{kdar_s['final_val_loss']:.4f}** (pre-resume: {kda1_s['final_val_loss']:.4f}) | N/A | N/A |",
        f"| Resume Continuity | N/A | step_exact={step_exact}, loss {last_pre} -> {first_post} (jump={jump}) | N/A | N/A |",
        "",
        f"- **Projected 10.0h Stage 2A (2K):** `{report['projected_15h_tokens']['stage_2a_10h_2k_B']}B` tokens",
        f"- **Projected 3.5h Stage 2B (8K):** `{report['projected_15h_tokens']['stage_2b_3_5h_8k_B']}B` tokens",
        f"- **Projected 1.5h Stage 2C (16K):** `{report['projected_15h_tokens']['stage_2c_1_5h_16k_B']}B` tokens",
        f"- **Projected 15.0h Total:** **`{report['projected_15h_tokens']['total_15h_B']}B` tokens**",
    ])
    (LOGS_DIR / "phase1_gate_report.md").write_text(md)
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
