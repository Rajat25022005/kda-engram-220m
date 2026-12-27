"""Live Auto-Refreshing Mission Control Observatory for Phase 3 (L4 Post-Training) & Phase 4 (Eval).

Serves on 127.0.0.1:7866 (zero GPU impact, <30 MB CPU RAM):
  GET /           -> Interactive 6-Chart Mission Control Dashboard (auto-refreshes every 10s)
  GET /api/status -> Live JSON from Drive Phase 2/3 JSONL logs, checkpoints, eval results,
                     rolling 1-hour L4 hardware telemetry, and posttrain.log tail
"""

from __future__ import annotations

import collections
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/kda_engram_220m"))
LOGS_DIR = DRIVE_ROOT / "logs"
CKPT_DIR = DRIVE_ROOT / "checkpoints"
EVAL_DIR = DRIVE_ROOT / "eval"
PORT = int(os.environ.get("DASHBOARD_PORT", "7866"))

HW_HISTORY: collections.deque[dict] = collections.deque(maxlen=360)  # 10s * 360 = 1 hour
HW_LOCK = threading.Lock()


def _sample_gpu() -> dict:
    gpu = {"util": 0.0, "mem_used": 0.0, "mem_total": 23034.0, "temp": 0.0, "power": 0.0, "name": "NVIDIA L4"}
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            timeout=5,
        ).decode().strip().splitlines()[0]
        parts = [p.strip() for p in raw.split(",")]
        gpu = {
            "name": parts[0],
            "util": float(parts[1]),
            "mem_used": float(parts[2]),
            "mem_total": float(parts[3]),
            "temp": float(parts[4]),
            "power": float(parts[5]),
        }
    except Exception:
        pass
    return gpu


def _hw_sampler_loop():
    while True:
        g = _sample_gpu()
        sample = {
            "t": time.strftime("%H:%M:%S", time.gmtime()),
            "ts": int(time.time()),
            "util": g["util"],
            "mem_gib": round(g["mem_used"] / 1024.0, 2),
            "temp": g["temp"],
            "power": round(g["power"], 1),
        }
        with HW_LOCK:
            HW_HISTORY.append(sample)
        time.sleep(10.0)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(errors="ignore").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def _is_alive(pid_str: str) -> bool:
    if not pid_str.isdigit():
        return False
    stat_p = Path(f"/proc/{pid_str}/stat")
    if not stat_p.exists():
        return False
    return " Z " not in stat_p.read_text()


def _parse_3a_val_evals(log_text: str) -> list[dict]:
    vals = []
    seen_steps = set()
    for m in re.finditer(r"\[3A (?:Eval step=(\d+)|Final Eval)\] val_loss=([0-9.]+) \(ppl=([0-9.]+)\)", log_text):
        st = int(m.group(1)) if m.group(1) else 343
        if st not in seen_steps:
            seen_steps.add(st)
            vals.append({"step": st, "val_loss": float(m.group(2)), "val_ppl": float(m.group(3))})
    vals.sort(key=lambda x: x["step"])
    return vals


def collect_status() -> dict:
    # Phase 3 logs
    s3a_raw = _read_jsonl(LOGS_DIR / "stage3a_decay_metrics.jsonl")
    # Deduplicate by step keeping latest
    s3a_map = {r["step"]: r for r in s3a_raw if "step" in r}
    s3a_pts = [
        [r["step"], round(r.get("tokens", 0) / 1e6, 2), r["loss"], r.get("lr", 0), r.get("gn", 0), r.get("tps", 0)]
        for _, r in sorted(s3a_map.items())
    ]

    s3b_raw = _read_jsonl(LOGS_DIR / "stage3b_sft_metrics.jsonl")
    s3b_pts = [
        [r["step"], r.get("epoch", 1), round(r.get("tokens", 0) / 1e6, 2), r["loss"], r.get("lr", 0), r.get("gn", 0), r.get("step_sec", 0)]
        for r in s3b_raw
        if "step" in r
    ]

    s3c_raw = _read_jsonl(LOGS_DIR / "stage3c_orpo_metrics.jsonl")
    s3c_pts = [
        [r["step"], r["loss"], r.get("sft_nll", 0), r.get("odds_margin", 0), round(r.get("win_rate", 0) * 100.0, 1), r.get("lr", 0), r.get("gn", 0), r.get("step_sec", 0)]
        for r in s3c_raw
        if "step" in r
    ]

    # Phase 2 historical summary (downsampled every 4th point for fast chart rendering)
    p2_raw = []
    for name in ("phase2a_2k_metrics.jsonl", "phase2b_8k_metrics.jsonl", "phase2c_16k_metrics.jsonl"):
        p2_raw.extend(_read_jsonl(LOGS_DIR / name))
    p2_train = [r for r in p2_raw if "train_loss" in r]
    stride = max(1, len(p2_train) // 180)
    p2_pts = [
        [r["step"], round(r.get("tokens_seen", 0) / 1e9, 3), r["train_loss"], r.get("seq_len", 2048)]
        for r in p2_train[::stride]
    ]

    log_p = LOGS_DIR / "posttrain.log"
    log_text = log_p.read_text(errors="ignore") if log_p.exists() else ""
    log_lines = log_text.splitlines()
    log_tail = log_lines[-32:]
    s3a_vals = _parse_3a_val_evals(log_text)

    # Active stage detection
    has_3a = (CKPT_DIR / "ckpt_3a_decay.pt").exists()
    has_3b = (CKPT_DIR / "ckpt_3b_sft.pt").exists()
    has_3c = (CKPT_DIR / "ckpt_3c_orpo.pt").exists()
    has_eval = (EVAL_DIR / "report.md").exists()

    if has_eval:
        active_stage = "COMPLETE"
    elif has_3c:
        active_stage = "PHASE 4: EVAL"
    elif has_3b:
        active_stage = "STAGE 3C: ORPO"
    elif has_3a:
        active_stage = "STAGE 3B: SFT"
    else:
        active_stage = "STAGE 3A: WSD DECAY"

    pid_p = LOGS_DIR / "phase3.pid"
    pid = pid_p.read_text().strip() if pid_p.exists() else ""
    alive = _is_alive(pid)

    gpu = _sample_gpu()
    with HW_LOCK:
        hw_hist = list(HW_HISTORY)

    try:
        up_sec = float(Path("/proc/uptime").read_text().split()[0])
    except Exception:
        up_sec = 0.0

    du = shutil.disk_usage(DRIVE_ROOT) if DRIVE_ROOT.exists() else shutil.disk_usage("/")

    ckpts = []
    for name in ("ckpt_10h.pt", "latest.pt", "ckpt_3a_decay.pt", "ckpt_3b_latest.pt", "ckpt_3b_sft.pt", "ckpt_3c_orpo.pt"):
        p = CKPT_DIR / name
        if p.exists():
            st = p.stat()
            ckpts.append({
                "name": name,
                "gb": round(st.st_size / 1e9, 2),
                "mtime": time.strftime("%H:%M:%S UTC", time.gmtime(st.st_mtime)),
                "age_min": round((time.time() - st.st_mtime) / 60.0, 1),
            })

    eval_json = None
    ej_p = EVAL_DIR / "eval_results.json"
    if ej_p.exists():
        try:
            eval_json = json.loads(ej_p.read_text())
        except Exception:
            pass

    return {
        "server_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "active_stage": active_stage,
        "stages_done": {"p2": True, "s3a": has_3a, "s3b": has_3b, "s3c": has_3c, "p4": has_eval},
        "pid": pid,
        "alive": alive,
        "uptime_hours": round(up_sec / 3600.0, 2),
        "drive_free_gb": round(du.free / 1e9, 1),
        "drive_total_gb": round(du.total / 1e9, 1),
        "gpu": gpu,
        "hw_history": hw_hist,
        "s3a_pts": s3a_pts,
        "s3a_vals": s3a_vals,
        "s3b_pts": s3b_pts,
        "s3b_total_steps": 1565,
        "s3c_pts": s3c_pts,
        "s3c_total_steps": 128,
        "p2_pts": p2_pts,
        "checkpoints": ckpts,
        "eval_results": eval_json,
        "log_tail": log_tail,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>kda-engram-220m — Live Phase 3 & 4 Mission Control</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg: #0b0f17; --card: #121826; --card2: #171f31; --border: #232d42;
    --text: #e6edf7; --muted: #8b9bb4; --accent: #38bdf8; --green: #34d399;
    --amber: #fbbf24; --purple: #a78bfa; --rose: #fb7185; --cyan: #22d3ee;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif; padding: 18px 22px 40px; line-height: 1.4; }
  .top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; border-bottom: 1px solid var(--border); padding-bottom: 14px; }
  .title h1 { font-size: 20px; font-weight: 700; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }
  .subtitle { font-size: 12.5px; color: var(--muted); margin-top: 3px; }
  .badges { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .pill { font-size: 12px; font-weight: 600; padding: 5px 11px; border-radius: 999px; background: var(--card2); border: 1px solid var(--border); display: inline-flex; align-items: center; gap: 6px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
  .dot.live { background: var(--green); box-shadow: 0 0 8px var(--green); animation: pulse 1.8s infinite; }
  .dot.dead { background: var(--rose); }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }

  /* Stepper */
  .stepper { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 16px; }
  .step { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; position: relative; }
  .step.done { border-color: rgba(52,211,153,0.45); background: linear-gradient(180deg, rgba(52,211,153,0.08), var(--card)); }
  .step.active { border-color: rgba(56,189,248,0.7); background: linear-gradient(180deg, rgba(56,189,248,0.12), var(--card)); box-shadow: 0 0 18px rgba(56,189,248,0.12); }
  .step-hdr { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); display: flex; justify-content: space-between; }
  .step-name { font-size: 13.5px; font-weight: 700; margin-top: 3px; }
  .step-sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
  .bar-bg { height: 5px; background: #1e293b; border-radius: 4px; overflow: hidden; margin-top: 8px; }
  .bar-fill { height: 100%; border-radius: 4px; transition: width 0.5s ease; }

  /* KPI Grid */
  .kpis { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin-bottom: 16px; }
  .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .kpi-lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .kpi-val { font-size: 21px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }

  /* Charts */
  .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; margin-bottom: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
  .card-hdr { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 10px; gap: 8px; }
  .card-title { font-size: 14px; font-weight: 650; }
  .card-meta { font-size: 11.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .chart-wrap { position: relative; height: 225px; width: 100%; }

  /* Bottom panels */
  .bottom { display: grid; grid-template-columns: 1fr 1.6fr; gap: 14px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th { text-align: left; color: var(--muted); font-weight: 600; padding: 6px 8px; border-bottom: 1px solid var(--border); font-size: 11px; text-transform: uppercase; }
  td { padding: 7px 8px; border-bottom: 1px solid rgba(35,45,66,0.55); font-variant-numeric: tabular-nums; }
  .logbox { background: #070a10; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, monospace; font-size: 11.5px; color: #cbd5e1; max-height: 280px; overflow-y: auto; white-space: pre-wrap; word-break: break-word; line-height: 1.45; }
  .eval-box { margin-top: 14px; display: none; }

  @media (max-width: 1100px) { .kpis { grid-template-columns: repeat(3, 1fr); } .stepper { grid-template-columns: repeat(2, 1fr); } .grid, .bottom { grid-template-columns: 1fr; } }
</style>
</head>
<body>
  <div class="top">
    <div class="title">
      <h1>kda-engram-220m <span style="font-size:12px;font-weight:600;color:var(--accent);background:rgba(56,189,248,0.12);padding:3px 9px;border-radius:6px;">225.9M Active / 575.9M Total</span></h1>
      <div class="subtitle">3:1 Kimi Delta Attention + DeepSeek Engram (L2 & L9 Frozen BF16) • Full-FT L4 Post-Training & Phase 4 Evaluation</div>
    </div>
    <div class="badges">
      <span class="pill" id="pill-live"><span class="dot live" id="live-dot"></span><span id="live-txt">Connecting...</span></span>
      <span class="pill" id="pill-stage">STAGE: --</span>
      <span class="pill" id="pill-time">-- UTC</span>
    </div>
  </div>

  <div class="stepper" id="stepper"></div>

  <div class="kpis">
    <div class="kpi"><div class="kpi-lbl">Active Stage Progress</div><div class="kpi-val" id="k-prog">--</div><div class="kpi-sub" id="k-prog-sub">Waiting...</div></div>
    <div class="kpi"><div class="kpi-lbl">Current Loss</div><div class="kpi-val" id="k-loss" style="color:var(--green)">--</div><div class="kpi-sub" id="k-loss-sub">--</div></div>
    <div class="kpi"><div class="kpi-lbl">Step Speed & ETA</div><div class="kpi-val" id="k-eta" style="color:var(--accent)">--</div><div class="kpi-sub" id="k-eta-sub">--</div></div>
    <div class="kpi"><div class="kpi-lbl">L4 GPU Util / Power</div><div class="kpi-val" id="k-gpu">--</div><div class="kpi-sub" id="k-gpu-sub">--</div></div>
    <div class="kpi"><div class="kpi-lbl">VRAM Usage</div><div class="kpi-val" id="k-vram" style="color:var(--purple)">--</div><div class="kpi-sub" id="k-vram-sub">--</div></div>
    <div class="kpi"><div class="kpi-lbl">Latest Checkpoint</div><div class="kpi-val" id="k-ckpt" style="color:var(--amber)">--</div><div class="kpi-sub" id="k-ckpt-sub">--</div></div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="card-hdr"><div class="card-title">1. Stage 3B — Chat + Grounded Short-CoT RAG SFT Loss</div><div class="card-meta" id="m-3b">50K examples × 2 ep (1,565 steps)</div></div>
      <div class="chart-wrap"><canvas id="c-3b"></canvas></div>
    </div>
    <div class="card">
      <div class="card-hdr"><div class="card-title">2. Stage 3A — WSD Cosine Decay & 8K Validation PPL</div><div class="card-meta" id="m-3a">89.9M tok • val_loss 2.860 → 2.781</div></div>
      <div class="chart-wrap"><canvas id="c-3a"></canvas></div>
    </div>
    <div class="card">
      <div class="card-hdr"><div class="card-title">3. Stage 3C — Grounding ORPO (Win Rate & Odds Margin)</div><div class="card-meta" id="m-3c">5K chosen/rejected pairs (312 steps)</div></div>
      <div class="chart-wrap"><canvas id="c-3c"></canvas></div>
    </div>
    <div class="card">
      <div class="card-hdr"><div class="card-title">4. Learning Rate Schedule & Gradient Norm Stability</div><div class="card-meta" id="m-lr">Cosine LR & grad norm (clip=1.0)</div></div>
      <div class="chart-wrap"><canvas id="c-lr"></canvas></div>
    </div>
    <div class="card">
      <div class="card-hdr"><div class="card-title">5. Live NVIDIA L4 Hardware Telemetry (1-Hour Rolling)</div><div class="card-meta" id="m-hw">Sampled every 10s</div></div>
      <div class="chart-wrap"><canvas id="c-hw"></canvas></div>
    </div>
    <div class="card">
      <div class="card-hdr"><div class="card-title">6. Phase 2 Pretraining Trajectory (3.05B Tokens on A100)</div><div class="card-meta" id="m-p2">2K → 8K → 16K Ascending Context</div></div>
      <div class="chart-wrap"><canvas id="c-p2"></canvas></div>
    </div>
  </div>

  <div class="card eval-box" id="eval-box">
    <div class="card-hdr"><div class="card-title">Phase 4 Final Evaluation Summary</div><div class="card-meta" id="m-eval">eval_results.json</div></div>
    <div id="eval-content" style="font-size:13px;"></div>
  </div>

  <div class="bottom">
    <div class="card">
      <div class="card-hdr"><div class="card-title">Drive Checkpoint Vault</div><div class="card-meta" id="m-drive">--</div></div>
      <table><thead><tr><th>File</th><th>Size</th><th>Saved (UTC)</th><th>Age</th></tr></thead><tbody id="ckpt-tbody"></tbody></table>
    </div>
    <div class="card">
      <div class="card-hdr"><div class="card-title">Live posttrain.log Tail</div><div class="card-meta">Auto-refreshing every 10s</div></div>
      <div class="logbox" id="logbox">Loading logs...</div>
    </div>
  </div>

<script>
const C = {};
const gridCol = 'rgba(148,163,184,0.10)';
const tickCol = '#8b9bb4';

function baseOpts(yTitle, extraScales={}) {
  return {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: 'index', intersect: false },
    plugins: { legend: { labels: { color: '#cbd5e1', boxWidth: 11, font: { size: 11 } } } },
    scales: Object.assign({
      x: { ticks: { color: tickCol, maxTicksLimit: 8, font: { size: 10.5 } }, grid: { color: gridCol } },
      y: { title: { display: !!yTitle, text: yTitle, color: tickCol, font: { size: 11 } }, ticks: { color: tickCol, font: { size: 10.5 } }, grid: { color: gridCol } }
    }, extraScales)
  };
}

function ema(arr, a=0.22) {
  let out = [], v = null;
  for (const x of arr) { v = (v === null) ? x : a*x + (1-a)*v; out.push(+v.toFixed(4)); }
  return out;
}

function initCharts() {
  C.s3b = new Chart(document.getElementById('c-3b'), {
    type: 'line',
    data: { labels: [], datasets: [
      { label: 'SFT Loss (raw)', data: [], borderColor: 'rgba(56,189,248,0.35)', borderWidth: 1.5, pointRadius: 1.5, tension: 0.2 },
      { label: 'SFT Loss (EMA)', data: [], borderColor: '#38bdf8', borderWidth: 2.5, pointRadius: 0, tension: 0.3 }
    ]},
    options: baseOpts('Assistant Loss')
  });
  C.s3a = new Chart(document.getElementById('c-3a'), {
    type: 'line',
    data: { labels: [], datasets: [
      { label: '3A Train Loss', data: [], borderColor: 'rgba(167,139,250,0.45)', borderWidth: 1.5, pointRadius: 0, tension: 0.2 },
      { label: '3A Train EMA', data: [], borderColor: '#a78bfa', borderWidth: 2.2, pointRadius: 0, tension: 0.3 },
      { label: '8K Held-Out Val Loss', data: [], borderColor: '#34d399', backgroundColor: '#34d399', borderWidth: 2.2, pointRadius: 4.5, spanGaps: true }
    ]},
    options: baseOpts('Loss (nats)')
  });
  C.s3c = new Chart(document.getElementById('c-3c'), {
    type: 'line',
    data: { labels: [], datasets: [
      { label: 'Win Rate (%)', data: [], borderColor: '#34d399', borderWidth: 2.2, pointRadius: 2, yAxisID: 'y' },
      { label: 'Odds Margin', data: [], borderColor: '#fbbf24', borderWidth: 2, pointRadius: 1.5, yAxisID: 'y1' },
      { label: 'SFT NLL', data: [], borderColor: '#38bdf8', borderWidth: 1.6, borderDash: [4,3], pointRadius: 0, yAxisID: 'y1' }
    ]},
    options: baseOpts('Win Rate %', {
      y: { min: 0, max: 100, title: { display: true, text: 'Win %', color: '#34d399', font:{size:11} }, ticks: { color: tickCol }, grid: { color: gridCol } },
      y1: { position: 'right', title: { display: true, text: 'Margin / NLL', color: '#fbbf24', font:{size:11} }, ticks: { color: tickCol }, grid: { drawOnChartArea: false } }
    })
  });
  C.lr = new Chart(document.getElementById('c-lr'), {
    type: 'line',
    data: { labels: [], datasets: [
      { label: 'Grad Norm', data: [], borderColor: '#fb7185', borderWidth: 2, pointRadius: 1.5, yAxisID: 'y' },
      { label: 'LR (×1e-5)', data: [], borderColor: '#22d3ee', borderWidth: 2, pointRadius: 0, yAxisID: 'y1' }
    ]},
    options: baseOpts('Grad Norm', {
      y1: { position: 'right', title: { display: true, text: 'LR (×1e-5)', color: '#22d3ee', font:{size:11} }, ticks: { color: tickCol }, grid: { drawOnChartArea: false } }
    })
  });
  C.hw = new Chart(document.getElementById('c-hw'), {
    type: 'line',
    data: { labels: [], datasets: [
      { label: 'GPU Util (%)', data: [], borderColor: '#34d399', borderWidth: 2, pointRadius: 0, yAxisID: 'y' },
      { label: 'Power (W)', data: [], borderColor: '#fbbf24', borderWidth: 1.8, pointRadius: 0, yAxisID: 'y' },
      { label: 'VRAM (GiB)', data: [], borderColor: '#a78bfa', borderWidth: 2, pointRadius: 0, yAxisID: 'y1' }
    ]},
    options: baseOpts('Util % / Watts', {
      y: { min: 0, max: 105, ticks: { color: tickCol }, grid: { color: gridCol } },
      y1: { position: 'right', min: 0, max: 24, title: { display: true, text: 'VRAM (GiB)', color: '#a78bfa', font:{size:11} }, ticks: { color: tickCol }, grid: { drawOnChartArea: false } }
    })
  });
  C.p2 = new Chart(document.getElementById('c-p2'), {
    type: 'line',
    data: { labels: [], datasets: [
      { label: 'Pretrain Loss (A100)', data: [], borderColor: '#fbbf24', borderWidth: 2, pointRadius: 0, tension: 0.25 }
    ]},
    options: baseOpts('Train Loss')
  });
}

function renderStepper(d) {
  const s3bLast = d.s3b_pts.length ? d.s3b_pts[d.s3b_pts.length - 1] : null;
  const s3cLast = d.s3c_pts.length ? d.s3c_pts[d.s3c_pts.length - 1] : null;
  const s3bPct = d.stages_done.s3b ? 100 : (s3bLast ? Math.min(99, Math.round(100 * s3bLast[0] / d.s3b_total_steps)) : 0);
  const s3cPct = d.stages_done.s3c ? 100 : (s3cLast ? Math.min(99, Math.round(100 * s3cLast[0] / d.s3c_total_steps)) : 0);
  const steps = [
    { k:'Phase 2', name:'A100 Pretrain', sub:'3.05B tok • 2K→8K→16K', pct:100, done:true, active:false },
    { k:'Stage 3A', name:'WSD Decay', sub:'89.9M tok • 8K ppl 16.14', pct:d.stages_done.s3a?100:50, done:d.stages_done.s3a, active:d.active_stage==='STAGE 3A: WSD DECAY' },
    { k:'Stage 3B', name:'Chat + RAG SFT', sub: s3bLast ? `Step ${s3bLast[0]}/${d.s3b_total_steps} (ep ${s3bLast[1]})` : '50K ex × 2 ep', pct:s3bPct, done:d.stages_done.s3b, active:d.active_stage==='STAGE 3B: SFT' },
    { k:'Stage 3C', name:'Grounding ORPO', sub: s3cLast ? `Step ${s3cLast[0]}/${d.s3c_total_steps} (win ${s3cLast[4]}%)` : '5K pref pairs', pct:s3cPct, done:d.stages_done.s3c, active:d.active_stage==='STAGE 3C: ORPO' },
    { k:'Phase 4', name:'Full Eval & Report', sub: d.stages_done.p4 ? 'report.md ready' : 'PPL • NIAH • 75-RAG', pct:d.stages_done.p4?100:(d.active_stage==='PHASE 4: EVAL'?40:0), done:d.stages_done.p4, active:d.active_stage==='PHASE 4: EVAL' },
  ];
  document.getElementById('stepper').innerHTML = steps.map(s => `
    <div class="step ${s.done?'done':(s.active?'active':'')}">
      <div class="step-hdr"><span>${s.k}</span><span>${s.done?'DONE':(s.active?s.pct+'%':'PENDING')}</span></div>
      <div class="step-name">${s.name}</div>
      <div class="step-sub">${s.sub}</div>
      <div class="bar-bg"><div class="bar-fill" style="width:${s.pct}%;background:${s.done?'var(--green)':'var(--accent)'}"></div></div>
    </div>`).join('');
}

async function refresh() {
  try {
    const r = await fetch('/api/status', { cache: 'no-store' });
    const d = await r.json();

    document.getElementById('live-dot').className = 'dot ' + (d.alive ? 'live' : 'dead');
    document.getElementById('live-txt').textContent = d.alive ? `RUNNING (PID ${d.pid})` : (d.stages_done.p4 ? 'MISSION COMPLETE' : `STOPPED (PID ${d.pid||'none'})`);
    document.getElementById('pill-stage').textContent = d.active_stage;
    document.getElementById('pill-time').textContent = d.server_utc;

    renderStepper(d);

    // KPIs
    const g = d.gpu;
    document.getElementById('k-gpu').textContent = `${g.util.toFixed(0)}% • ${g.power.toFixed(0)}W`;
    document.getElementById('k-gpu-sub').textContent = `${g.name} • ${g.temp.toFixed(0)}°C • VM up ${d.uptime_hours}h`;
    document.getElementById('k-vram').textContent = `${(g.mem_used/1024).toFixed(2)} GiB`;
    document.getElementById('k-vram-sub').textContent = `of ${(g.mem_total/1024).toFixed(1)} GiB (${Math.round(100*g.mem_used/Math.max(1,g.mem_total))}%)`;

    if (d.active_stage === 'STAGE 3B: SFT' && d.s3b_pts.length) {
      const last = d.s3b_pts[d.s3b_pts.length - 1];
      const recent = d.s3b_pts.slice(-10);
      const avgDt = recent.reduce((a,b)=>a+b[6],0) / recent.length;
      const remSteps = Math.max(0, d.s3b_total_steps - last[0]);
      const etaMin = Math.round((remSteps * avgDt) / 60);
      const pct = (100 * last[0] / d.s3b_total_steps).toFixed(1);
      document.getElementById('k-prog').textContent = `${pct}%`;
      document.getElementById('k-prog-sub').textContent = `Step ${last[0]} / ${d.s3b_total_steps} (Epoch ${last[1]}/2 • ${last[2]}M tok)`;
      document.getElementById('k-loss').textContent = last[3].toFixed(4);
      document.getElementById('k-loss-sub').textContent = `gn=${last[5].toFixed(2)} • lr=${last[4].toExponential(2)}`;
      document.getElementById('k-eta').textContent = `~${etaMin} min`;
      document.getElementById('k-eta-sub').textContent = `${avgDt.toFixed(2)}s / step (+45m 3C +20m Eval)`;
    } else if (d.active_stage === 'STAGE 3C: ORPO' && d.s3c_pts.length) {
      const last = d.s3c_pts[d.s3c_pts.length - 1];
      const rem = Math.max(0, d.s3c_total_steps - last[0]);
      const avgDt = d.s3c_pts.slice(-8).reduce((a,b)=>a+b[7],0) / Math.min(8, d.s3c_pts.length);
      document.getElementById('k-prog').textContent = `${(100*last[0]/d.s3c_total_steps).toFixed(1)}%`;
      document.getElementById('k-prog-sub').textContent = `ORPO Step ${last[0]} / ${d.s3c_total_steps}`;
      document.getElementById('k-loss').textContent = `${last[4]}% win`;
      document.getElementById('k-loss-sub').textContent = `margin ${last[3]>=0?'+':''}${last[3].toFixed(3)} • sft=${last[2].toFixed(3)}`;
      document.getElementById('k-eta').textContent = `~${Math.round(rem*avgDt/60)} min`;
      document.getElementById('k-eta-sub').textContent = `${avgDt.toFixed(2)}s / step (+20m Phase 4 Eval)`;
    } else if (d.stages_done.p4) {
      document.getElementById('k-prog').textContent = '100%';
      document.getElementById('k-prog-sub').textContent = 'All Phase 3 & 4 stages complete';
      document.getElementById('k-eta').textContent = 'DONE';
      document.getElementById('k-eta-sub').textContent = 'eval/report.md generated';
    } else {
      document.getElementById('k-prog').textContent = d.active_stage;
      document.getElementById('k-prog-sub').textContent = 'Warming up / evaluating...';
    }

    if (d.checkpoints.length) {
      const newest = [...d.checkpoints].sort((a,b)=>a.age_min - b.age_min)[0];
      document.getElementById('k-ckpt').textContent = newest.name.replace('.pt','');
      document.getElementById('k-ckpt-sub').textContent = `${newest.gb} GB • ${newest.age_min}m ago`;
    }

    // Chart 1: Stage 3B SFT
    const bLoss = d.s3b_pts.map(p => p[3]);
    C.s3b.data.labels = d.s3b_pts.map(p => p[0]);
    C.s3b.data.datasets[0].data = bLoss;
    C.s3b.data.datasets[1].data = ema(bLoss, 0.2);
    C.s3b.update();

    // Chart 2: Stage 3A Decay
    const aSteps = d.s3a_pts.map(p => p[0]);
    const aLoss = d.s3a_pts.map(p => p[2]);
    const valMap = Object.fromEntries(d.s3a_vals.map(v => [v.step, v.val_loss]));
    const mergedSteps = [...new Set([...aSteps, ...d.s3a_vals.map(v=>v.step)])].sort((a,b)=>a-b);
    const aLossMap = Object.fromEntries(d.s3a_pts.map(p => [p[0], p[2]]));
    const aEmaArr = ema(aLoss, 0.25);
    const aEmaMap = Object.fromEntries(d.s3a_pts.map((p,i) => [p[0], aEmaArr[i]]));
    C.s3a.data.labels = mergedSteps;
    C.s3a.data.datasets[0].data = mergedSteps.map(s => aLossMap[s] ?? null);
    C.s3a.data.datasets[1].data = mergedSteps.map(s => aEmaMap[s] ?? null);
    C.s3a.data.datasets[2].data = mergedSteps.map(s => valMap[s] ?? null);
    C.s3a.update();

    // Chart 3: Stage 3C ORPO
    C.s3c.data.labels = d.s3c_pts.map(p => p[0]);
    C.s3c.data.datasets[0].data = d.s3c_pts.map(p => p[4]);
    C.s3c.data.datasets[1].data = d.s3c_pts.map(p => p[3]);
    C.s3c.data.datasets[2].data = d.s3c_pts.map(p => p[2]);
    C.s3c.update();
    if (!d.s3c_pts.length) document.getElementById('m-3c').textContent = 'Queued — starts automatically after Stage 3B';

    // Chart 4: LR & Grad Norm (active stage: 3C if started, else 3B)
    const srcPts = d.s3c_pts.length ? d.s3c_pts.map(p=>[p[0], p[6], p[5]*1e5]) : d.s3b_pts.map(p=>[p[0], p[5], p[4]*1e5]);
    C.lr.data.labels = srcPts.map(p => p[0]);
    C.lr.data.datasets[0].data = srcPts.map(p => p[1]);
    C.lr.data.datasets[1].data = srcPts.map(p => +(p[2].toFixed(3)));
    C.lr.update();

    // Chart 5: L4 HW telemetry
    C.hw.data.labels = d.hw_history.map(h => h.t);
    C.hw.data.datasets[0].data = d.hw_history.map(h => h.util);
    C.hw.data.datasets[1].data = d.hw_history.map(h => h.power);
    C.hw.data.datasets[2].data = d.hw_history.map(h => h.mem_gib);
    C.hw.update();

    // Chart 6: Phase 2 Pretrain history
    C.p2.data.labels = d.p2_pts.map(p => p[1] + 'B');
    C.p2.data.datasets[0].data = d.p2_pts.map(p => p[2]);
    C.p2.update();

    // Checkpoints
    document.getElementById('m-drive').textContent = `Drive free: ${d.drive_free_gb} / ${d.drive_total_gb} GB`;
    document.getElementById('ckpt-tbody').innerHTML = d.checkpoints.map(c =>
      `<tr><td style="font-weight:600;color:var(--text)">${c.name}</td><td>${c.gb} GB</td><td>${c.mtime}</td><td style="color:var(--muted)">${c.age_min}m ago</td></tr>`
    ).join('');

    // Eval results if ready
    if (d.eval_results) {
      document.getElementById('eval-box').style.display = 'block';
      const er = d.eval_results;
      const rag = er.rag_faithfulness || {};
      const ppl = er.perplexity || {};
      document.getElementById('eval-content').innerHTML =
        `<b>2K / 8K / 16K PPL:</b> ${ppl['2048']?.ppl ?? '--'} / ${ppl['8192']?.ppl ?? '--'} / ${ppl['16384']?.ppl ?? '--'} &nbsp;|&nbsp; ` +
        `<b>RAG Grounding:</b> ${rag.factual_grounding_rate_pct ?? '--'}% &nbsp;|&nbsp; ` +
        `<b>Refusal Acc:</b> ${rag.refusal_accuracy_pct ?? '--'}% &nbsp;|&nbsp; ` +
        `<b>Hallucination:</b> ${rag.false_answer_hallucination_rate_pct ?? '--'}%`;
    }

    // Logs
    const lb = document.getElementById('logbox');
    lb.textContent = d.log_tail.join('\n') || '(no logs yet)';
    lb.scrollTop = lb.scrollHeight;
  } catch (e) {
    document.getElementById('live-txt').textContent = 'Retrying...';
  }
}

initCharts();
refresh();
setInterval(refresh, 10000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path.startswith("/api/status"):
            body = json.dumps(collect_status()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    t = threading.Thread(target=_hw_sampler_loop, daemon=True)
    t.start()
    time.sleep(0.5)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[Live Dashboard] Serving on http://127.0.0.1:{PORT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
