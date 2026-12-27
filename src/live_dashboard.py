"""Pro-grade live auto-refreshing ML Systems Observatory for kda-engram-220m.

Serves on 127.0.0.1:7865 (zero GPU impact, <30 MB CPU RAM):
  GET /           -> Interactive 6-chart Mission Control Dashboard (auto-refreshes every 10s)
  GET /api/status -> Fresh JSON from Drive JSONL logs, Phase 1 baseline, checkpoints,
                     rolling 1-hour hardware telemetry ring buffer, and train.log tail
"""

from __future__ import annotations

import collections
import json
import math
import os
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/kda_engram_220m"))
LOGS_DIR = DRIVE_ROOT / "logs"
CKPT_DIR = DRIVE_ROOT / "checkpoints"
PORT = int(os.environ.get("DASHBOARD_PORT", "7865"))

# Rolling hardware telemetry history (sampled every 15s -> 240 pts = 1 hour)
HW_HISTORY: collections.deque[dict] = collections.deque(maxlen=240)
HW_LOCK = threading.Lock()


def _sample_gpu() -> dict:
    gpu = {"util": 0.0, "mem_used": 0.0, "mem_total": 40960.0, "temp": 0.0, "power": 0.0, "name": "NVIDIA A100-SXM4-40GB"}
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
        time.sleep(15.0)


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


def collect_status() -> dict:
    p2_rows = []
    for name in ("phase2a_2k_metrics.jsonl", "phase2b_8k_metrics.jsonl", "phase2c_16k_metrics.jsonl"):
        p2_rows.extend(_read_jsonl(LOGS_DIR / name))

    p1_base = _read_jsonl(LOGS_DIR / "phase1_baseline_gqa_metrics.jsonl")
    p1_kda = _read_jsonl(LOGS_DIR / "phase1_kda_engram_part1_metrics.jsonl") + _read_jsonl(LOGS_DIR / "phase1_kda_engram_resumed_metrics.jsonl")

    # Compact array per logged train step:
    # [0:step, 1:tok_M, 2:loss, 3:act_gn, 4:eng_gn, 5:avg_tps, 6:step_tps, 7:hours, 8:seq_len, 9:vram_gib, 10:lr_bb, 11:lr_eng, 12:step_sec, 13:fetch_sec, 14:run]
    train_pts = [
        [
            r["step"],
            round(r.get("tokens_seen", 0) / 1e6, 2),
            r["train_loss"],
            r.get("active_grad_norm", 0.0),
            r.get("engram_grad_norm", 0.0),
            r.get("avg_tok_per_sec", 0.0),
            r.get("step_tok_per_sec", r.get("avg_tok_per_sec", 0.0)),
            r.get("total_hours", 0.0),
            r.get("seq_len", 2048),
            r.get("peak_vram_gib", 0.0),
            r.get("lr_backbone", 6e-4),
            r.get("lr_engram", 3e-3),
            r.get("step_sec", 7.86),
            r.get("fetch_sec", 0.0),
            r.get("run", "phase2a_2k"),
        ]
        for r in p2_rows
        if "train_loss" in r
    ]
    val_pts = [
        [
            r["step"],
            round(r.get("tokens_seen", 0) / 1e6, 2),
            r["val_loss"],
            r.get("val_ppl", round(math.exp(min(r["val_loss"], 20)), 2)),
            r.get("total_hours", 0.0),
        ]
        for r in p2_rows
        if "val_loss" in r
    ]
    p1_base_val = [[r["step"], round(r.get("tokens_seen", 0) / 1e6, 2), r["val_loss"], r.get("val_ppl", 0)] for r in p1_base if "val_loss" in r]
    p1_kda_val = [[r["step"], round(r.get("tokens_seen", 0) / 1e6, 2), r["val_loss"], r.get("val_ppl", 0)] for r in p1_kda if "val_loss" in r]

    gpu = _sample_gpu()
    with HW_LOCK:
        hw_hist = list(HW_HISTORY)

    pid_p = LOGS_DIR / "phase2.pid"
    pid = pid_p.read_text().strip() if pid_p.exists() else ""
    stat_p = Path(f"/proc/{pid}/stat") if pid.isdigit() else None
    alive = bool(stat_p and stat_p.exists() and " Z " not in stat_p.read_text())

    try:
        uptime_s = subprocess.check_output(["uptime", "-p"], timeout=3).decode().strip()
        up_sec = float(Path("/proc/uptime").read_text().split()[0])
    except Exception:
        uptime_s, up_sec = "unknown", 0.0

    du = shutil.disk_usage("/content/drive") if Path("/content/drive").exists() else shutil.disk_usage("/")
    prog_p = CKPT_DIR / "phase2_progress.json"
    progress = json.loads(prog_p.read_text()) if prog_p.exists() else {"stage_2a_done": False, "stage_2b_done": False, "stage_2c_done": False}
    meta_p = CKPT_DIR / "latest_meta.json"
    ckpt_meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    ckpt_age = round((time.time() - meta_p.stat().st_mtime) / 60.0, 1) if meta_p.exists() else None
    ckpts = sorted(p.name for p in CKPT_DIR.glob("*.pt"))

    log_p = LOGS_DIR / "train.log"
    log_tail = log_p.read_text(errors="ignore").splitlines()[-28:] if log_p.exists() else []

    return {
        "server_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "pid": pid,
        "alive": alive,
        "uptime": uptime_s,
        "uptime_hours": round(up_sec / 3600.0, 2),
        "drive_free_gb": round(du.free / 1e9, 1),
        "drive_total_gb": round(du.total / 1e9, 1),
        "gpu": gpu,
        "hw_history": hw_hist,
        "progress": progress,
        "ckpts": ckpts,
        "latest_ckpt": {
            "step": ckpt_meta.get("step"),
            "tokens_m": round(ckpt_meta.get("tokens_seen", 0) / 1e6, 1) if ckpt_meta else 0.0,
            "elapsed_h": round(ckpt_meta.get("elapsed_train_sec", 0) / 3600.0, 2) if ckpt_meta else 0.0,
            "age_min": ckpt_age,
        },
        "train": train_pts[-1200:],
        "val": val_pts,
        "p1_base_val": p1_base_val,
        "p1_kda_val": p1_kda_val,
        "log_tail": log_tail,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>kda-engram-220m · Live ML Observatory</title>
  <style>
    :root {
      --bg: #090d16; --card: #111827; --card2: #0c1220; --border: #1f2b42;
      --fg: #e8eef8; --muted: #8b9bb4; --blue: #3b82f6; --cyan: #06b6d4;
      --green: #22c55e; --amber: #f59e0b; --purple: #a855f7; --rose: #f43f5e;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif; background: var(--bg); color: var(--fg); line-height: 1.4; }
    .wrap { max-width: 1320px; margin: 0 auto; padding: 18px 16px 48px; }
    .row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
    .header { border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 16px; }
    .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; background: var(--green); box-shadow: 0 0 10px var(--green); animation: pulse 2s infinite; }
    .dot.dead { background: var(--rose); box-shadow: 0 0 10px var(--rose); animation: none; }
    @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
    h1 { font-size: 20px; margin: 0; letter-spacing: -0.01em; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .sub { font-size: 12px; color: var(--muted); }
    .pill { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: var(--card); border: 1px solid var(--border); }
    .pill.live { border-color: var(--blue); color: #93c5fd; }
    .grid6 { display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 10px; margin-bottom: 16px; }
    .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; margin-bottom: 14px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; position: relative; }
    .kpi-label { font-size: 12px; color: var(--muted); }
    .kpi-val { font-size: 21px; font-weight: 700; margin-top: 3px; }
    .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 3px; }
    .bar-bg { width: 100%; height: 10px; border-radius: 999px; background: var(--card2); border: 1px solid var(--border); overflow: hidden; display: flex; }
    .bar-fill { height: 100%; transition: width 0.5s ease; }
    .phases { display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 10px; margin-top: 12px; }
    .pbox { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; font-size: 12px; }
    .pbox.active { border-color: var(--blue); }
    .pbox.done { border-color: rgba(34,197,94,0.45); }
    .chart-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }
    .chart-title { font-size: 14px; font-weight: 600; }
    .canvas-wrap { position: relative; width: 100%; }
    canvas { width: 100%; height: 235px; display: block; border-radius: 8px; background: var(--card2); cursor: crosshair; }
    .tip { display: none; position: absolute; top: 8px; right: 8px; background: rgba(15,23,42,0.94); border: 1px solid var(--blue); border-radius: 7px; padding: 5px 9px; font-size: 12px; pointer-events: none; z-index: 5; }
    .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin-top: 8px; }
    .sw { display: inline-block; width: 11px; height: 3px; vertical-align: middle; margin-right: 5px; border-radius: 2px; }
    .sw.dotm { width: 8px; height: 8px; border-radius: 50%; }
    button { background: var(--card2); color: var(--fg); border: 1px solid var(--border); border-radius: 7px; padding: 4px 10px; font-size: 12px; cursor: pointer; }
    button:hover { border-color: var(--blue); }
    button.on { background: var(--blue); border-color: var(--blue); color: #fff; }
    .layer-strip { display: grid; grid-template-columns: repeat(16, 1fr); gap: 4px; margin-top: 8px; }
    .lcell { padding: 7px 2px; text-align: center; border-radius: 6px; font-size: 11px; font-family: ui-monospace, monospace; border: 1px solid var(--border); position: relative; }
    .lcell.kda { background: rgba(59,130,246,0.16); border-color: rgba(59,130,246,0.45); color: #93c5fd; }
    .lcell.gqa { background: rgba(245,158,11,0.18); border-color: rgba(245,158,11,0.55); color: #fcd34d; font-weight: 700; }
    .lcell .ebadge { display: block; font-size: 10px; margin-top: 2px; color: #d8b4fe; font-weight: 700; }
    .gauge-row { margin-bottom: 10px; font-size: 12px; }
    .logbox { background: #060910; border: 1px solid var(--border); border-radius: 10px; padding: 12px; font-size: 12px; color: #cbd5e1; overflow-x: auto; white-space: pre; max-height: 260px; overflow-y: auto; }
  </style>
</head>
<body>
<div class="wrap">
  <div class="header row">
    <div>
      <div style="display:flex;align-items:center;gap:10px;">
        <span id="liveDot" class="dot"></span>
        <h1>kda-engram-220m · Live ML Systems Observatory</h1>
      </div>
      <div id="subMeta" class="sub mono" style="margin-top:4px;">Connecting to Colab A100 telemetry...</div>
    </div>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <span id="stagePill" class="pill live mono">Loading...</span>
      <span id="countPill" class="pill mono">Next poll: 10s</span>
      <button onclick="fetchNow()">Refresh Now</button>
    </div>
  </div>

  <!-- 6 KPI Cards -->
  <div class="grid6">
    <div class="card"><div class="kpi-label">Tokens Trained</div><div id="kTok" class="kpi-val mono">—</div><div id="kStep" class="kpi-sub mono">—</div></div>
    <div class="card"><div class="kpi-label">Train / Best Val Loss</div><div id="kLoss" class="kpi-val mono">—</div><div id="kPpl" class="kpi-sub mono">—</div></div>
    <div class="card"><div class="kpi-label">Loss Drop &amp; Rate</div><div id="kDelta" class="kpi-val mono">—</div><div id="kSlope" class="kpi-sub mono">—</div></div>
    <div class="card"><div class="kpi-label">Throughput &amp; I/O</div><div id="kTps" class="kpi-val mono">—</div><div id="kFetch" class="kpi-sub mono">—</div></div>
    <div class="card"><div class="kpi-label">A100 GPU / VRAM</div><div id="kGpu" class="kpi-val mono">—</div><div id="kPwr" class="kpi-sub mono">—</div></div>
    <div class="card"><div class="kpi-label">VM Session &amp; Ckpt</div><div id="kUp" class="kpi-val mono">—</div><div id="kCkpt" class="kpi-sub mono">—</div></div>
  </div>

  <!-- 15h Pretraining Stage Roadmap -->
  <div class="card" style="margin-bottom:14px;">
    <div class="row" style="margin-bottom:8px;">
      <strong style="font-size:14px;">End-to-End Mission Progress (Phases 0 → 4 · 15h Pretrain Budget)</strong>
      <span id="etaTxt" class="sub mono">—</span>
    </div>
    <div class="bar-bg">
      <div id="barDone" class="bar-fill" style="width:0%;background:linear-gradient(90deg,#3b82f6,#22c55e);"></div>
    </div>
    <div class="phases" id="phaseCards"></div>
  </div>

  <!-- Row 1: Loss Curve (Linear / Log-Log Scaling Law) + Held-Out Perplexity -->
  <div class="grid2">
    <div class="card">
      <div class="chart-head">
        <span class="chart-title">1. Training Loss (Raw + EMA) &amp; Held-Out Val</span>
        <div style="display:flex;gap:6px;align-items:center;">
          <button id="btnLin" class="on" onclick="setLossScale('linear')">Linear</button>
          <button id="btnLog" onclick="setLossScale('loglog')">Log-Log Scaling Law</button>
        </div>
      </div>
      <div class="canvas-wrap">
        <canvas id="cLoss"></canvas>
        <div id="tipLoss" class="tip mono"></div>
      </div>
      <div class="legend">
        <span><span class="sw" style="background:#3b82f6;opacity:0.45;"></span>Raw Step Loss</span>
        <span><span class="sw" style="background:#60a5fa;"></span>EMA Trend</span>
        <span><span class="sw dotm" style="background:#22c55e;"></span>Held-out Val</span>
        <span><span class="sw" style="background:#f59e0b;"></span>Ph1 Vanilla GQA Val</span>
      </div>
    </div>

    <div class="card">
      <div class="chart-head">
        <span class="chart-title">2. Held-Out Perplexity Descent (exp(loss))</span>
        <span id="pplBadge" class="sub mono">—</span>
      </div>
      <div class="canvas-wrap">
        <canvas id="cPpl"></canvas>
        <div id="tipPpl" class="tip mono"></div>
      </div>
      <div class="legend">
        <span><span class="sw dotm" style="background:#22c55e;"></span>Phase 2A Held-out Val PPL</span>
        <span><span class="sw" style="background:#38bdf8;"></span>Train Instant PPL (smoothed)</span>
        <span><span class="sw" style="background:#f59e0b;"></span>Ph1 Vanilla GQA Val PPL</span>
      </div>
    </div>
  </div>

  <!-- Row 2: Engram vs Backbone Gradients + Throughput / WSD LR / Fetch Latency -->
  <div class="grid2">
    <div class="card">
      <div class="chart-head">
        <span class="chart-title">3. DeepSeek Engram vs. Backbone Gradient Health</span>
        <span id="gradBadge" class="sub mono">—</span>
      </div>
      <div class="canvas-wrap">
        <canvas id="cGrad"></canvas>
        <div id="tipGrad" class="tip mono"></div>
      </div>
      <div class="legend">
        <span><span class="sw" style="background:#a855f7;"></span>Engram Table Grad (wd=0, lr=3e-3)</span>
        <span><span class="sw" style="background:#38bdf8;"></span>Active Backbone Grad (÷100)</span>
        <span><span class="sw" style="background:#22c55e;"></span>Engram/Active Ratio (×0.2)</span>
      </div>
    </div>

    <div class="card">
      <div class="chart-head">
        <span class="chart-title">4. Throughput Stability (tok/s) &amp; WSD LR Schedule</span>
        <span id="tpsBadge" class="sub mono">—</span>
      </div>
      <div class="canvas-wrap">
        <canvas id="cTps"></canvas>
        <div id="tipTps" class="tip mono"></div>
      </div>
      <div class="legend">
        <span><span class="sw" style="background:#06b6d4;"></span>Step Throughput (tok/s)</span>
        <span><span class="sw" style="background:#22c55e;"></span>Running Avg tok/s</span>
        <span><span class="sw" style="background:#f59e0b;"></span>Backbone LR (0→6e-4 WSD)</span>
      </div>
    </div>
  </div>

  <!-- Row 3: Live A100 Hardware Telemetry Timeline + Architecture & Resource Gauges -->
  <div class="grid2">
    <div class="card">
      <div class="chart-head">
        <span class="chart-title">5. Live A100 Hardware Telemetry (15s Rolling Window)</span>
        <span id="hwBadge" class="sub mono">—</span>
      </div>
      <div class="canvas-wrap">
        <canvas id="cHw"></canvas>
        <div id="tipHw" class="tip mono"></div>
      </div>
      <div class="legend">
        <span><span class="sw" style="background:#22c55e;"></span>GPU Util (%)</span>
        <span><span class="sw" style="background:#f59e0b;"></span>Power Draw (% of 400W TDP)</span>
        <span><span class="sw" style="background:#f43f5e;"></span>Temp (°C)</span>
      </div>
    </div>

    <div class="card">
      <div class="chart-head">
        <span class="chart-title">6. Architecture Map (3:1 KDA + Engram) &amp; Guard Gauges</span>
        <span class="sub mono">225.9M Active · 350.0M Engram</span>
      </div>
      <div class="sub" style="margin-bottom:4px;">16-Layer Hybrid Backbone (12 KDA · 4 NoPE GQA @ L4/8/12/16 · Engram @ L2/9)</div>
      <div class="layer-strip" id="layerStrip"></div>
      <div style="margin-top:14px;">
        <div class="gauge-row">
          <div class="row"><span>A100 VRAM Footprint</span><span id="gVramTxt" class="mono">—</span></div>
          <div class="bar-bg" style="height:8px;margin-top:4px;"><div id="gVramBar" class="bar-fill" style="background:#3b82f6;width:66%;"></div></div>
        </div>
        <div class="gauge-row">
          <div class="row"><span>Colab VM Age vs. 12h Cap (auto-resumes)</span><span id="gVmTxt" class="mono">—</span></div>
          <div class="bar-bg" style="height:8px;margin-top:4px;"><div id="gVmBar" class="bar-fill" style="background:#f59e0b;width:34%;"></div></div>
        </div>
        <div class="gauge-row">
          <div class="row"><span>Google Drive Free Space (6.91 GB / ckpt)</span><span id="gDrvTxt" class="mono">—</span></div>
          <div class="bar-bg" style="height:8px;margin-top:4px;"><div id="gDrvBar" class="bar-fill" style="background:#22c55e;width:85%;"></div></div>
        </div>
        <div class="gauge-row" style="margin-bottom:0;">
          <div class="row"><span>Parameter Split (Active 39.2% / Engram 60.8%)</span><span class="mono">575.90M Total</span></div>
          <div class="bar-bg" style="height:8px;margin-top:4px;">
            <div class="bar-fill" style="background:#3b82f6;width:39.2%;"></div>
            <div class="bar-fill" style="background:#a855f7;width:60.8%;"></div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- Live train.log -->
  <div class="card">
    <div class="chart-head">
      <span class="chart-title">Live train.log Stream (last 28 lines)</span>
      <span id="driveInfo" class="sub mono">—</span>
    </div>
    <div id="logBox" class="logbox mono">Loading logs...</div>
  </div>
</div>

<script>
let lastData = null;
let lossScale = 'linear';
let countdown = 10;
const hoverState = { cLoss: -1, cPpl: -1, cGrad: -1, cTps: -1, cHw: -1 };

// Build 16-layer hybrid visual map once
(function buildLayers() {
  const gqaSet = new Set([4, 8, 12, 16]);
  const engSet = new Set([2, 9]);
  let html = '';
  for (let i = 1; i <= 16; i++) {
    const isGqa = gqaSet.has(i);
    const hasEng = engSet.has(i);
    html += `<div class="lcell ${isGqa ? 'gqa' : 'kda'}" title="Layer ${i}: ${isGqa ? 'Global NoPE GQA (FA2)' : 'Kimi Delta Attention (chunk_kda)'}${hasEng ? ' + DeepSeek Engram' : ''}">L${i}<span style="display:block;font-size:9px;opacity:.85">${isGqa ? 'GQA' : 'KDA'}</span>${hasEng ? '<span class="ebadge">+ENG</span>' : ''}</div>`;
  }
  document.getElementById('layerStrip').innerHTML = html;
})();

function setLossScale(mode) {
  lossScale = mode;
  document.getElementById('btnLin').className = mode === 'linear' ? 'on' : '';
  document.getElementById('btnLog').className = mode === 'loglog' ? 'on' : '';
  if (lastData) drawLoss(lastData);
}

function ema(arr, alpha = 0.28) {
  const out = [];
  for (let i = 0; i < arr.length; i++) {
    out.push(i === 0 ? arr[i] : alpha * arr[i] + (1 - alpha) * out[i - 1]);
  }
  return out;
}

function setupCanvas(id) {
  const c = document.getElementById(id);
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth || 480, h = 235;
  c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);
  return { c, ctx, w, h, pad: { l: 50, r: 16, t: 16, b: 28 } };
}

function drawGrid(ctx, w, h, pad, yTicks, yFmt, xTicks, xFmt, sx, sy) {
  ctx.strokeStyle = '#1f2b42'; ctx.lineWidth = 1; ctx.fillStyle = '#8b9bb4'; ctx.font = '11px ui-monospace, monospace';
  for (const yt of yTicks) {
    const y = sy(yt);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.textAlign = 'right'; ctx.fillText(yFmt(yt), pad.l - 6, y + 4);
  }
  for (const xt of xTicks) {
    const x = sx(xt);
    ctx.textAlign = 'center'; ctx.fillText(xFmt(xt), x, h - 8);
  }
}

function drawLoss(d) {
  const { ctx, w, h, pad } = setupCanvas('cLoss');
  const pts = d.train || [];
  if (!pts.length) return;
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const tip = document.getElementById('tipLoss');

  if (lossScale === 'linear') {
    const maxS = Math.max(100, pts[pts.length - 1][0] * 1.03);
    const minL = Math.min(...pts.map(p => p[2]));
    const yMin = Math.max(1.5, Math.floor((minL - 0.3) * 2) / 2), yMax = 11.0;
    const sx = x => pad.l + (x / maxS) * pw;
    const sy = y => pad.t + (1 - (Math.min(yMax, Math.max(yMin, y)) - yMin) / Math.max(1e-6, yMax - yMin)) * ph;
    const yTicks = [0,1,2,3,4].map(i => yMin + (i/4)*(yMax-yMin));
    const xTicks = [0,1,2,3,4,5].map(i => Math.round((i/5)*maxS));
    drawGrid(ctx, w, h, pad, yTicks, v => v.toFixed(1), xTicks, v => String(v), sx, sy);

    // Phase 1 Vanilla GQA Val
    if (d.p1_base_val && d.p1_base_val.length) {
      ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 1.6; ctx.setLineDash([4,4]); ctx.beginPath();
      d.p1_base_val.forEach((p, i) => i ? ctx.lineTo(sx(p[0]), sy(p[2])) : ctx.moveTo(sx(p[0]), sy(p[2])));
      ctx.stroke(); ctx.setLineDash([]);
    }
    // Raw step loss
    ctx.strokeStyle = 'rgba(59,130,246,0.42)'; ctx.lineWidth = 1.4; ctx.beginPath();
    pts.forEach((p, i) => i ? ctx.lineTo(sx(p[0]), sy(p[2])) : ctx.moveTo(sx(p[0]), sy(p[2])));
    ctx.stroke();
    // EMA smoothed loss
    const sm = ema(pts.map(p => p[2]), 0.25);
    ctx.strokeStyle = '#60a5fa'; ctx.lineWidth = 2.4; ctx.beginPath();
    pts.forEach((p, i) => i ? ctx.lineTo(sx(p[0]), sy(sm[i])) : ctx.moveTo(sx(p[0]), sy(sm[i])));
    ctx.stroke();
    // Held-out val dots
    for (const v of (d.val || [])) {
      ctx.fillStyle = '#22c55e'; ctx.beginPath(); ctx.arc(sx(v[0]), sy(v[2]), 4.5, 0, Math.PI*2); ctx.fill();
    }

    const hi = hoverState.cLoss;
    if (hi >= 0 && hi < pts.length) {
      const p = pts[hi], x = sx(p[0]);
      ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
      tip.style.display = 'block';
      tip.textContent = `Step ${p[0]} (${p[1]}M tok) · Loss ${p[2].toFixed(3)} · EMA ${sm[hi].toFixed(3)}`;
    } else tip.style.display = 'none';
  } else {
    // Log-Log Chinchilla scaling curve: log10(tokens_M) vs log10(loss)
    const valid = pts.filter(p => p[1] >= 1.0 && p[2] > 0);
    if (!valid.length) return;
    const lxMin = Math.log10(1.0), lxMax = Math.max(Math.log10(500), Math.log10(valid[valid.length-1][1] * 1.15));
    const lyMin = Math.log10(2.0), lyMax = Math.log10(11.0);
    const sx = tokM => pad.l + ((Math.log10(Math.max(1, tokM)) - lxMin) / (lxMax - lxMin)) * pw;
    const sy = l => pad.t + (1 - (Math.log10(Math.max(2, l)) - lyMin) / (lyMax - lyMin)) * ph;
    drawGrid(ctx, w, h, pad, [2.5, 3.5, 5, 7, 10], v => v.toFixed(1), [1, 10, 50, 100, 300, 1000].filter(v => Math.log10(v) <= lxMax), v => v+'M', sx, sy);

    ctx.strokeStyle = '#60a5fa'; ctx.lineWidth = 2.4; ctx.beginPath();
    valid.forEach((p, i) => i ? ctx.lineTo(sx(p[1]), sy(p[2])) : ctx.moveTo(sx(p[1]), sy(p[2])));
    ctx.stroke();
    for (const v of (d.val || [])) {
      ctx.fillStyle = '#22c55e'; ctx.beginPath(); ctx.arc(sx(v[1]), sy(v[2]), 4.5, 0, Math.PI*2); ctx.fill();
    }
    tip.style.display = 'none';
  }
}

function drawPpl(d) {
  const { ctx, w, h, pad } = setupCanvas('cPpl');
  const pts = (d.train || []).filter(p => p[0] >= 40);
  if (!pts.length) return;
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const maxS = Math.max(120, pts[pts.length - 1][0] * 1.04);
  const smLoss = ema(pts.map(p => p[2]), 0.25);
  const trainPpls = smLoss.map(l => Math.exp(Math.min(l, 10)));
  // Log scale for PPL so 1000 -> 100 -> 20 is super readable!
  const yMin = Math.log10(12), yMax = Math.log10(1500);
  const sx = x => pad.l + (x / maxS) * pw;
  const sy = ppl => pad.t + (1 - (Math.log10(Math.min(1500, Math.max(12, ppl))) - yMin) / (yMax - yMin)) * ph;
  const xTicks = [0,1,2,3,4,5].map(i => Math.round((i/5)*maxS));
  drawGrid(ctx, w, h, pad, [15, 30, 60, 150, 400, 1000], v => String(v), xTicks, v => String(v), sx, sy);

  // Phase 1 Vanilla GQA Val PPL
  const bVals = (d.p1_base_val || []).filter(v => v[3] > 0 && v[3] <= 1500);
  if (bVals.length) {
    ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 1.7; ctx.setLineDash([4,4]); ctx.beginPath();
    bVals.forEach((v, i) => i ? ctx.lineTo(sx(v[0]), sy(v[3])) : ctx.moveTo(sx(v[0]), sy(v[3])));
    ctx.stroke(); ctx.setLineDash([]);
  }
  // Train smoothed PPL
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.0; ctx.beginPath();
  pts.forEach((p, i) => i ? ctx.lineTo(sx(p[0]), sy(trainPpls[i])) : ctx.moveTo(sx(p[0]), sy(trainPpls[i])));
  ctx.stroke();
  // Held-out Val PPL line + annotated dots
  const vals = d.val || [];
  if (vals.length) {
    ctx.strokeStyle = '#22c55e'; ctx.lineWidth = 2.2; ctx.beginPath();
    vals.forEach((v, i) => i ? ctx.lineTo(sx(v[0]), sy(v[3])) : ctx.moveTo(sx(v[0]), sy(v[3])));
    ctx.stroke();
    ctx.fillStyle = '#22c55e'; ctx.font = '11px ui-monospace, monospace';
    for (const v of vals) {
      const x = sx(v[0]), y = sy(v[3]);
      ctx.beginPath(); ctx.arc(x, y, 4.5, 0, Math.PI*2); ctx.fill();
      ctx.textAlign = 'left'; ctx.fillText(v[3].toFixed(1), x + 7, y - 5);
    }
  }
  const tip = document.getElementById('tipPpl');
  const hi = hoverState.cPpl;
  if (hi >= 0 && hi < pts.length) {
    const x = sx(pts[hi][0]);
    ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
    tip.style.display = 'block';
    tip.textContent = `Step ${pts[hi][0]} · Smoothed Train PPL ${trainPpls[hi].toFixed(1)}`;
  } else tip.style.display = 'none';
}

function drawGrad(d) {
  const { ctx, w, h, pad } = setupCanvas('cGrad');
  const pts = (d.train || []).filter(p => p[0] >= 10);
  if (!pts.length) return;
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const maxS = Math.max(100, pts[pts.length - 1][0] * 1.03);
  const maxY = Math.max(0.014, ...pts.map(p => p[4]), ...pts.map(p => p[3] / 100), ...pts.map(p => (p[4] / Math.max(0.05, p[3])) * 0.2));
  const yMax = Math.ceil(maxY * 500) / 500;
  const sx = x => pad.l + (x / maxS) * pw;
  const sy = y => pad.t + (1 - Math.min(yMax, Math.max(0, y)) / Math.max(1e-9, yMax)) * ph;
  const yTicks = [0,1,2,3,4].map(i => (i/4)*yMax);
  const xTicks = [0,1,2,3,4,5].map(i => Math.round((i/5)*maxS));
  drawGrid(ctx, w, h, pad, yTicks, v => (v*1000).toFixed(1)+'m', xTicks, v => String(v), sx, sy);

  // Backbone grad / 100
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 1.6; ctx.setLineDash([4,3]); ctx.beginPath();
  pts.forEach((p, i) => i ? ctx.lineTo(sx(p[0]), sy(p[3] / 100)) : ctx.moveTo(sx(p[0]), sy(p[3] / 100)));
  ctx.stroke(); ctx.setLineDash([]);
  // Engram/Active ratio * 0.2
  ctx.strokeStyle = 'rgba(34,197,94,0.75)'; ctx.lineWidth = 1.6; ctx.beginPath();
  pts.forEach((p, i) => {
    const r = (p[4] / Math.max(0.05, p[3])) * 0.2;
    i ? ctx.lineTo(sx(p[0]), sy(r)) : ctx.moveTo(sx(p[0]), sy(r));
  });
  ctx.stroke();
  // Engram grad
  ctx.strokeStyle = '#a855f7'; ctx.lineWidth = 2.3; ctx.beginPath();
  pts.forEach((p, i) => i ? ctx.lineTo(sx(p[0]), sy(p[4])) : ctx.moveTo(sx(p[0]), sy(p[4])));
  ctx.stroke();

  const tip = document.getElementById('tipGrad');
  const hi = hoverState.cGrad;
  if (hi >= 0 && hi < pts.length) {
    const p = pts[hi], x = sx(p[0]);
    ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
    tip.style.display = 'block';
    tip.textContent = `Step ${p[0]} · Engram ${p[4].toExponential(2)} · Act ${p[3].toFixed(2)} · Ratio ${(100*p[4]/Math.max(1e-6,p[3])).toFixed(2)}%`;
  } else tip.style.display = 'none';
}

function drawTps(d) {
  const { ctx, w, h, pad } = setupCanvas('cTps');
  const pts = (d.train || []).filter(p => p[0] >= 2);
  if (!pts.length) return;
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const maxS = Math.max(100, pts[pts.length - 1][0] * 1.03);
  const yMin = 45000, yMax = 75000;
  const sx = x => pad.l + (x / maxS) * pw;
  const sy = y => pad.t + (1 - (Math.min(yMax, Math.max(yMin, y)) - yMin) / (yMax - yMin)) * ph;
  const syLr = lr => pad.t + (1 - Math.min(1, lr / 6e-4)) * (ph * 0.85) + ph * 0.08;
  const xTicks = [0,1,2,3,4,5].map(i => Math.round((i/5)*maxS));
  drawGrid(ctx, w, h, pad, [45000, 52500, 60000, 67500, 75000], v => (v/1000).toFixed(0)+'k', xTicks, v => String(v), sx, sy);

  // LR schedule overlay
  ctx.strokeStyle = 'rgba(245,158,11,0.75)'; ctx.lineWidth = 1.6; ctx.setLineDash([3,3]); ctx.beginPath();
  pts.forEach((p, i) => i ? ctx.lineTo(sx(p[0]), syLr(p[10])) : ctx.moveTo(sx(p[0]), syLr(p[10])));
  ctx.stroke(); ctx.setLineDash([]);
  // Step tok/s
  ctx.strokeStyle = 'rgba(6,182,212,0.55)'; ctx.lineWidth = 1.5; ctx.beginPath();
  pts.forEach((p, i) => i ? ctx.lineTo(sx(p[0]), sy(p[6])) : ctx.moveTo(sx(p[0]), sy(p[6])));
  ctx.stroke();
  // Avg tok/s
  ctx.strokeStyle = '#22c55e'; ctx.lineWidth = 2.3; ctx.beginPath();
  pts.forEach((p, i) => i ? ctx.lineTo(sx(p[0]), sy(p[5])) : ctx.moveTo(sx(p[0]), sy(p[5])));
  ctx.stroke();

  const tip = document.getElementById('tipTps');
  const hi = hoverState.cTps;
  if (hi >= 0 && hi < pts.length) {
    const p = pts[hi], x = sx(p[0]);
    ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
    tip.style.display = 'block';
    tip.textContent = `Step ${p[0]} · Avg ${Math.round(p[5]).toLocaleString()} · Step ${Math.round(p[6]).toLocaleString()} tok/s · LR ${p[10].toExponential(1)} · Fetch ${p[13].toFixed(2)}s`;
  } else tip.style.display = 'none';
}

function drawHw(d) {
  const { ctx, w, h, pad } = setupCanvas('cHw');
  const hist = d.hw_history || [];
  if (!hist.length) return;
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const n = Math.max(2, hist.length);
  const sx = i => pad.l + (i / (n - 1)) * pw;
  const sy = v => pad.t + (1 - Math.min(100, Math.max(0, v)) / 100) * ph;
  const xIdx = [0, Math.floor((n-1)/2), n-1];
  drawGrid(ctx, w, h, pad, [0, 25, 50, 75, 100], v => v + '%', xIdx, i => hist[Math.min(hist.length-1, i)].t.slice(0,5), sx, sy);

  // Power (% of 400W)
  ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 1.9; ctx.beginPath();
  hist.forEach((s, i) => i ? ctx.lineTo(sx(i), sy(s.power / 4.0)) : ctx.moveTo(sx(i), sy(s.power / 4.0)));
  ctx.stroke();
  // Temp (°C mapped 0..100)
  ctx.strokeStyle = '#f43f5e'; ctx.lineWidth = 1.8; ctx.beginPath();
  hist.forEach((s, i) => i ? ctx.lineTo(sx(i), sy(s.temp)) : ctx.moveTo(sx(i), sy(s.temp)));
  ctx.stroke();
  // GPU Util %
  ctx.strokeStyle = '#22c55e'; ctx.lineWidth = 2.3; ctx.beginPath();
  hist.forEach((s, i) => i ? ctx.lineTo(sx(i), sy(s.util)) : ctx.moveTo(sx(i), sy(s.util)));
  ctx.stroke();

  const tip = document.getElementById('tipHw');
  const hi = hoverState.cHw;
  if (hi >= 0 && hi < hist.length) {
    const s = hist[hi], x = sx(hi);
    ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
    tip.style.display = 'block';
    tip.textContent = `${s.t} UTC · GPU ${Math.round(s.util)}% · ${Math.round(s.power)}W · ${Math.round(s.temp)}°C · ${s.mem_gib}G`;
  } else tip.style.display = 'none';
}

function bindHover(canvasId, getPts, redrawFn) {
  const c = document.getElementById(canvasId);
  c.addEventListener('mousemove', e => {
    if (!lastData) return;
    const pts = getPts(lastData);
    if (!pts.length) return;
    const rect = c.getBoundingClientRect();
    const rel = Math.max(0, Math.min(1, (e.clientX - rect.left - 50) / Math.max(1, rect.width - 66)));
    hoverState[canvasId] = Math.min(pts.length - 1, Math.round(rel * (pts.length - 1)));
    redrawFn(lastData);
  });
  c.addEventListener('mouseleave', () => {
    hoverState[canvasId] = -1;
    if (lastData) redrawFn(lastData);
  });
}

bindHover('cLoss', d => d.train || [], drawLoss);
bindHover('cPpl', d => (d.train || []).filter(p => p[0] >= 40), drawPpl);
bindHover('cGrad', d => (d.train || []).filter(p => p[0] >= 10), drawGrad);
bindHover('cTps', d => (d.train || []).filter(p => p[0] >= 2), drawTps);
bindHover('cHw', d => d.hw_history || [], drawHw);

function render(d) {
  lastData = d;
  document.getElementById('liveDot').className = d.alive ? 'dot' : 'dot dead';

  const pts = d.train || [];
  const last = pts.length ? pts[pts.length - 1] : null;
  const vals = d.val || [];
  const bestVal = vals.length ? vals.reduce((a, b) => a[2] < b[2] ? a : b) : null;
  const hours = last ? last[7] : (d.latest_ckpt.elapsed_h || 0);
  const pct = Math.min(100, (hours / 15.0) * 100);

  document.getElementById('subMeta').textContent =
    `${d.gpu.name} · PID ${d.pid || '?'} (${d.alive ? 'RUNNING' : 'STOPPED'}) · Updated ${d.server_utc}`;
  document.getElementById('stagePill').textContent = last ? `${last[14]} · S=${last[8]}` : 'Initializing';

  document.getElementById('kTok').textContent = last ? `${last[1].toFixed(1)}M` : '0.0M';
  document.getElementById('kStep').textContent = last ? `Step ${last[0]} · ~3.48B target` : 'Warming up';

  document.getElementById('kLoss').textContent = last ? `${last[2].toFixed(3)} / ${bestVal ? bestVal[2].toFixed(3) : '—'}` : '—';
  document.getElementById('kPpl').textContent = bestVal ? `Val PPL ${bestVal[3].toFixed(2)} (@step ${bestVal[0]})` : 'Awaiting first val';

  // Loss drop & recent rate over last 100 steps
  if (pts.length >= 2) {
    const drop = pts[0][2] - last[2];
    const prevIdx = Math.max(0, pts.length - 11);
    const dStep = Math.max(1, last[0] - pts[prevIdx][0]);
    const rate100 = ((pts[prevIdx][2] - last[2]) / dStep) * 100;
    document.getElementById('kDelta').textContent = `-${drop.toFixed(2)} nats`;
    document.getElementById('kSlope').textContent = `Recent: ${rate100 >= 0 ? '-' : '+'}${Math.abs(rate100).toFixed(2)} / 100 steps`;
  }

  document.getElementById('kTps').textContent = last ? `${Math.round(last[5]).toLocaleString()}` : '—';
  document.getElementById('kFetch').textContent = last ? `tok/s · ${last[12].toFixed(2)}s/step · fetch ${last[13].toFixed(2)}s` : '—';

  document.getElementById('kGpu').textContent = `${Math.round(d.gpu.util)}% · ${(d.gpu.mem_used/1024).toFixed(1)}G`;
  document.getElementById('kPwr').textContent = `${Math.round(d.gpu.power)}W · ${Math.round(d.gpu.temp)}°C / 40GB`;

  document.getElementById('kUp').textContent = `${d.uptime_hours.toFixed(1)}h VM`;
  document.getElementById('kCkpt').textContent = d.latest_ckpt.step
    ? `ckpt @${d.latest_ckpt.step} (${d.latest_ckpt.age_min}m ago)` : 'No ckpt yet';

  document.getElementById('barDone').style.width = `${pct.toFixed(1)}%`;
  document.getElementById('etaTxt').textContent =
    `${hours.toFixed(2)}h / 15.00h (${pct.toFixed(1)}%) · ~${Math.max(0, 15.0 - hours).toFixed(1)}h left`;

  const p = d.progress || {};
  const s2a = p.stage_2a_done ? 100 : Math.min(100, (hours / 10.0) * 100);
  const s2b = p.stage_2b_done ? 100 : (p.stage_2a_done ? Math.min(100, (Math.max(0, hours - 10.0) / 3.5) * 100) : 0);
  const s2c = p.stage_2c_done ? 100 : (p.stage_2b_done ? Math.min(100, (Math.max(0, hours - 13.5) / 1.5) * 100) : 0);
  const cards = [
    { t: 'Phase 0 & 1 Gate', s: 'PASS', desc: 'Clean 32K BPE · -0.23 nats vs GQA', cls: 'done' },
    { t: 'Stage 2A · 2K (10h)', s: p.stage_2a_done ? 'DONE' : `${s2a.toFixed(1)}%`, desc: 'FineWeb+Cosmo+Math+Code → ckpt_10h', cls: p.stage_2a_done ? 'done' : 'active' },
    { t: 'Stage 2B · 8K (3.5h)', s: p.stage_2b_done ? 'DONE' : (p.stage_2a_done ? `${s2b.toFixed(1)}%` : 'QUEUED'), desc: '≥60% long PG19/Wiki/FineWeb', cls: p.stage_2b_done ? 'done' : (p.stage_2a_done ? 'active' : '') },
    { t: 'Stage 2C · 16K (1.5h)', s: p.stage_2c_done ? 'DONE' : (p.stage_2b_done ? `${s2c.toFixed(1)}%` : 'QUEUED'), desc: 'Long docs + multi-chunk RAG → 15h', cls: p.stage_2c_done ? 'done' : (p.stage_2b_done ? 'active' : '') },
    { t: 'Phase 3 & 4 (L4)', s: 'READY', desc: 'Freeze Engram · Decay+SFT+ORPO+Eval', cls: '' },
  ];
  document.getElementById('phaseCards').innerHTML = cards.map(c =>
    `<div class="pbox ${c.cls}"><div class="row"><strong>${c.t}</strong><span class="mono" style="color:${c.cls==='done'?'#22c55e':(c.cls==='active'?'#60a5fa':'#8b9bb4')}">${c.s}</span></div><div style="color:#8b9bb4;margin-top:4px;">${c.desc}</div></div>`
  ).join('');

  // Chart badges
  document.getElementById('pplBadge').textContent = bestVal ? `40,304 → ${bestVal[3].toFixed(2)}` : '—';
  document.getElementById('gradBadge').textContent = last ? `Engram ${last[4].toExponential(2)} · Act ${last[3].toFixed(2)}` : '—';
  document.getElementById('tpsBadge').textContent = last ? `Avg ${Math.round(last[5]).toLocaleString()} tok/s · LR ${last[10].toExponential(1)}` : '—';
  document.getElementById('hwBadge').textContent = `${(d.hw_history||[]).length} samples · ${Math.round(d.gpu.util)}% · ${Math.round(d.gpu.power)}W · ${Math.round(d.gpu.temp)}°C`;

  // Resource gauges
  const vramG = last ? last[9] : (d.gpu.mem_used / 1024);
  document.getElementById('gVramTxt').textContent = `${vramG.toFixed(2)} / 39.49 GiB (${(vramG/39.49*100).toFixed(0)}%)`;
  document.getElementById('gVramBar').style.width = `${Math.min(100, vramG/39.49*100).toFixed(1)}%`;
  const vmPct = Math.min(100, (d.uptime_hours / 12.0) * 100);
  document.getElementById('gVmTxt').textContent = `${d.uptime_hours.toFixed(2)}h / 12.0h (${vmPct.toFixed(0)}%)`;
  document.getElementById('gVmBar').style.width = `${vmPct.toFixed(1)}%`;
  document.getElementById('gVmBar').style.background = vmPct > 80 ? '#f43f5e' : '#f59e0b';
  const drvPct = Math.min(100, (d.drive_free_gb / Math.max(1, d.drive_total_gb)) * 100);
  document.getElementById('gDrvTxt').textContent = `${d.drive_free_gb} / ${d.drive_total_gb} GB free`;
  document.getElementById('gDrvBar').style.width = `${drvPct.toFixed(1)}%`;

  document.getElementById('driveInfo').textContent = `Ckpts: [${(d.ckpts||[]).join(', ')}] · Drive free: ${d.drive_free_gb} GB`;
  document.getElementById('logBox').textContent = (d.log_tail || []).join('\n') || 'Waiting for log output...';

  drawLoss(d);
  drawPpl(d);
  drawGrad(d);
  drawTps(d);
  drawHw(d);
}

async function fetchNow() {
  countdown = 10;
  try {
    const r = await fetch('/api/status?t=' + Date.now());
    const d = await r.json();
    render(d);
  } catch (e) {
    document.getElementById('subMeta').textContent = 'Polling error: ' + e;
  }
}

setInterval(() => {
  countdown -= 1;
  if (countdown <= 0) fetchNow();
  document.getElementById('countPill').textContent = `Next poll: ${countdown}s`;
}, 1000);
window.addEventListener('resize', () => { if (lastData) render(lastData); });
fetchNow();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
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
        else:
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def main():
    t = threading.Thread(target=_hw_sampler_loop, daemon=True)
    t.start()
    time.sleep(0.5)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[Dashboard] Serving live ML Observatory on http://127.0.0.1:{PORT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
