"""Resumable A100/L4 PyTorch Pretraining & Phase 1 Smoke Test CLI Engine.

Features:
- Constant global tokens/step (524,288) across 2K -> 8K -> 16K via packed 1D cu_seqlens microbatches.
- Native BF16 autocast + fla KimiDeltaAttention + native FA2 varlen_attn + LigerFusedLinearCrossEntropyLoss.
- Strict Fused AdamW param-group separation: backbone (lr=6e-4, wd=0.1) vs. Engram tables (lr=3e-3, wd=0.0).
- Atomic 30-min checkpointing (model, optimizer, step, tokens, Python/NumPy/Torch/CUDA RNG, dataloader cursor).
- Immutable ckpt_10h fork checkpoint + ckpt_15h_pretrain + structured JSONL metrics logging.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import ModelConfig, make_baseline_config
from data import (
    STAGE_2A_SOURCES,
    STAGE_2B_LONG_SOURCES,
    STAGE_2C_LONG_RAG_SOURCES,
    PackedVarlenDataLoader,
    build_fixed_validation_batches,
    ensure_tokenizer_from_hf,
)
from model import KDAEngramLM, build_optimizer, count_parameters


def load_dotenv(env_path: Path):
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def compute_wsd_lr(
    step: int,
    peak_lr: float,
    warmup_steps: int,
    schedule_mode: str = "wsd_stable",
    decay_start_step: int = 0,
    decay_steps: int = 1000,
) -> float:
    if schedule_mode == "wsd_stable":
        if step < warmup_steps:
            return peak_lr * float(step + 1) / float(max(1, warmup_steps))
        return peak_lr
    elif schedule_mode == "wsd_decay":
        progress = min(1.0, max(0.0, float(step - decay_start_step) / float(max(1, decay_steps))))
        return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"Unknown schedule_mode: {schedule_mode}")


def set_optimizer_lr(optimizer: torch.optim.Optimizer, backbone_lr: float, engram_lr_mult: float):
    for g in optimizer.param_groups:
        if g.get("name") == "engram_tables":
            g["lr"] = backbone_lr * engram_lr_mult
        else:
            g["lr"] = backbone_lr


def _clean_state_dict(sd: dict) -> dict:
    return {k.replace("._orig_mod.", "."): v for k, v in sd.items()}


def save_checkpoint(
    ckpt_root: Path,
    tag: str,
    model: KDAEngramLM,
    optimizer: torch.optim.Optimizer | None,
    meta: dict,
    weights_only: bool = False,
) -> Path:
    t0 = time.time()
    ckpt_root.mkdir(parents=True, exist_ok=True)
    target_path = ckpt_root / f"{tag}.pt"
    tmp_path = ckpt_root / f"{tag}.pt.tmp.{os.getpid()}"

    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    payload = {
        "model_state_dict": _clean_state_dict(raw_model.state_dict()),
        "meta": meta,
        "weights_only": weights_only,
    }
    if not weights_only and optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
        payload["rng_state"] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
        }

    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)
    # Clean up any orphaned .tmp files from prior hard VM kills
    for stale in ckpt_root.glob(f"{tag}.pt.tmp.*"):
        try:
            stale.unlink()
        except OSError:
            pass
    meta_path = ckpt_root / f"{tag}_meta.json"
    meta_tmp = ckpt_root / f"{tag}_meta.json.tmp.{os.getpid()}"
    meta_tmp.write_text(json.dumps(meta, indent=2))
    os.replace(meta_tmp, meta_path)
    tok_n = int(meta.get("tokens_seen") or meta.get("tokens") or 0)
    print(
        f"[Checkpoint] Saved {target_path.name} ({target_path.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.1f}s "
        f"| step={meta.get('step')} | tokens={tok_n:,}",
        flush=True,
    )
    return target_path


def load_checkpoint(
    path_or_tag: str,
    ckpt_root: Path,
    model: KDAEngramLM,
    optimizer: torch.optim.Optimizer | None,
    weights_only: bool = False,
) -> dict:
    p = Path(path_or_tag)
    if not p.exists():
        p = ckpt_root / f"{path_or_tag}.pt"
    if not p.exists():
        p = ckpt_root / path_or_tag
    assert p.exists(), f"Checkpoint not found: {path_or_tag}"

    payload = torch.load(p, map_location="cuda", weights_only=False)
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    # Load before compile_hot_submodules() so keys are clean without ._orig_mod.
    raw_model.load_state_dict(_clean_state_dict(payload["model_state_dict"]), strict=True)

    if not weights_only and optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        rng_s = payload.get("rng_state")
        if rng_s:
            random.setstate(rng_s["python"])
            np.random.set_state(rng_s["numpy"])
            torch.set_rng_state(rng_s["torch"].cpu())
            torch.cuda.set_rng_state(rng_s["cuda"].cpu())

    meta = payload["meta"]
    tok_n = int(meta.get("tokens_seen") or meta.get("tokens") or 0)
    print(
        f"[Resume] Restored {p.name} (weights_only={weights_only}) | "
        f"step={meta.get('step')} | tokens={tok_n:,}",
        flush=True,
    )
    return meta


@torch.no_grad()
def evaluate_batches(model: KDAEngramLM, val_batches: list[dict], device: torch.device) -> float:
    was_train = model.training
    model.eval()
    tot_loss = 0.0
    tot_toks = 0
    for vb in val_batches:
        inp = torch.from_numpy(vb["input_ids"]).to(device, non_blocking=True)
        tgt = torch.from_numpy(vb["target_ids"]).to(device, non_blocking=True)
        cu = torch.from_numpy(vb["cu_seqlens"]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model.compute_loss(inp, tgt, cu, vb["max_seqlen"])
        n = int(inp.numel())
        tot_loss += float(loss.item()) * n
        tot_toks += n
    if was_train:
        model.train()
    return tot_loss / max(1, tot_toks)


def run_training(args: argparse.Namespace) -> dict:
    run_start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    drive_root = Path(args.drive_root)
    load_dotenv(drive_root / ".env")
    logs_dir = drive_root / "logs"
    ckpt_dir = drive_root / "checkpoints"
    tok_dir = drive_root / "tokenizer"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = logs_dir / f"{args.run_name}_metrics.jsonl"
    global_metrics_path = logs_dir / "metrics.jsonl"

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # 1. Load locked 32,768 BPE tokenizer & canonical_map.npy
    tokenizer, cmap_np = ensure_tokenizer_from_hf(
        tok_dir, hf_repo=args.hf_tokenizer_repo, hf_token=os.environ.get("HF_TOKEN")
    )
    cmap_t = torch.from_numpy(cmap_np)

    # 2. Constant global tokens/step geometry
    assert args.global_tokens_per_step % args.micro_tokens == 0, (
        f"global_tokens_per_step={args.global_tokens_per_step} must be divisible by micro_tokens={args.micro_tokens}"
    )
    grad_accum = args.global_tokens_per_step // args.micro_tokens
    print(
        f"[Init] run={args.run_name} | arch={args.arch} | GPU={torch.cuda.get_device_name(0)} | "
        f"seq_len={args.seq_len} | micro_tokens={args.micro_tokens:,} | grad_accum={grad_accum} "
        f"=> {args.global_tokens_per_step:,} tok/step",
        flush=True,
    )

    # 3. Model + selective activation checkpointing + Fused AdamW
    use_ckpt = args.grad_ckpt or (args.seq_len >= 8192)
    if args.arch == "vanilla_gqa":
        mcfg = make_baseline_config(ckpt_ffn=use_ckpt, ckpt_attn=use_ckpt)
    else:
        mcfg = ModelConfig(ckpt_ffn=use_ckpt, ckpt_attn=use_ckpt)

    model = KDAEngramLM(mcfg, canonical_map=cmap_t).to(device)
    p_counts = count_parameters(model)
    print(
        f"[Params] Active={p_counts['active_params']/1e6:.2f}M | "
        f"Engram={p_counts['engram_table_params']/1e6:.2f}M | Total={p_counts['total_params']/1e6:.2f}M | "
        f"selective_ckpt={use_ckpt}",
        flush=True,
    )

    optimizer = build_optimizer(
        model,
        backbone_lr=args.backbone_lr,
        engram_lr_mult=args.engram_lr_mult,
        weight_decay=args.backbone_wd,
        betas=(0.9, 0.95),
    )

    # Optional W&B
    wandb_run = None
    if os.environ.get("WANDB_API_KEY") and not args.disable_wandb:
        try:
            import wandb
            wandb_run = wandb.init(project="kda-engram-220m", name=args.run_name, config=vars(args), resume="allow")
        except Exception as e:
            print(f"[W&B WARNING] Unavailable ({e}); logging strictly to JSONL.", flush=True)

    # 4. Optional resume
    step = 0
    tokens_seen = 0
    prior_train_sec = 0.0
    best_val_loss = float("inf")
    resume_data_state = None
    if args.resume_from:
        meta = load_checkpoint(args.resume_from, ckpt_dir, model, optimizer, weights_only=args.weights_only_resume)
        step = 0 if args.reset_step_on_resume else int(meta.get("step", 0))
        tokens_seen = int(meta.get("tokens_seen", 0))
        prior_train_sec = float(meta.get("elapsed_train_sec", 0.0))
        best_val_loss = float(meta.get("best_val_loss", float("inf")))
        resume_data_state = None if args.reset_data_on_resume else meta.get("data_state")

    # 5. Compile hot pure-PyTorch frontends (Engram + KDA pre-conv + GQA pre) — zero graph breaks!
    active_model: KDAEngramLM = model
    if args.compile:
        print("[Compile] Enabling torch.compile on Engram, KDA pre-conv, and GQA pre frontends...", flush=True)
        model.compile_hot_submodules()

    # 6. Fixed held-out validation batches & background-prefetched training stream
    print(f"[Data] Preparing {args.val_batches} fixed held-out val batches (T={args.micro_tokens}, max_doc={args.seq_len})...", flush=True)
    val_batches = build_fixed_validation_batches(
        tokenizer, total_tokens=args.micro_tokens, max_doc_len=args.seq_len, num_batches=args.val_batches, seed=9999
    )

    if args.data_mix == "stage_2b_long":
        sources = STAGE_2B_LONG_SOURCES
    elif args.data_mix == "stage_2c_long_rag":
        sources = STAGE_2C_LONG_RAG_SOURCES
    else:
        sources = STAGE_2A_SOURCES
    train_loader = PackedVarlenDataLoader(
        tokenizer=tokenizer,
        sources=sources,
        total_tokens=args.micro_tokens,
        max_doc_len=args.seq_len,
        seed=args.seed,
        prefetch_batches=max(16, grad_accum),
        resume_state=resume_data_state,
    )

    # 7. Training loop
    active_params_list = [p for p in model.parameters() if p.requires_grad and not getattr(p, "_is_engram_table", False)]
    engram_params_list = [p for p in model.parameters() if p.requires_grad and getattr(p, "_is_engram_table", False)]

    last_ckpt_time = time.time()
    last_data_state = resume_data_state
    steady_tokens = 0
    steady_sec = 0.0
    first_step_done = False
    latest_val_loss = None
    final_train_loss = None
    milestone_saved = False
    start_step = step
    completed_normally = False
    stop_signal: int | None = None

    def _handle_stop_signal(signum, _frame):
        nonlocal stop_signal
        stop_signal = signum
        print(f"\n[Signal] Received signal {signum}; will checkpoint cleanly after current step and exit.", flush=True)

    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)

    torch.cuda.reset_peak_memory_stats()

    try:
        if step == 0 and args.eval_at_start:
            v0 = evaluate_batches(active_model, val_batches, device)
            latest_val_loss = v0
            print(f"[Eval step=0] val_loss={v0:.4f} (ppl={math.exp(min(v0, 20)):.2f})", flush=True)

        active_model.train()
        while True:
            if stop_signal is not None:
                print(f"[Stop] Exiting cleanly on signal {stop_signal} (saving emergency resume checkpoint).", flush=True)
                break
            elapsed_min = (time.time() - run_start) / 60.0
            total_hours = (prior_train_sec + (time.time() - run_start)) / 3600.0
            if args.max_steps > 0 and (step - start_step) >= args.max_steps:
                print(f"[Stop] Reached max_steps={args.max_steps}.", flush=True)
                completed_normally = True
                break
            if args.max_minutes > 0 and elapsed_min >= args.max_minutes:
                print(f"[Stop] Reached max_minutes={args.max_minutes:.1f}m.", flush=True)
                completed_normally = True
                break
            if args.target_total_tokens > 0 and tokens_seen >= args.target_total_tokens:
                print(f"[Stop] Reached target_total_tokens={args.target_total_tokens:,}.", flush=True)
                completed_normally = True
                break

            cur_lr = compute_wsd_lr(
                step, args.backbone_lr, args.warmup_steps,
                schedule_mode=args.schedule_mode,
                decay_start_step=args.decay_start_step,
                decay_steps=args.decay_steps,
            )
            set_optimizer_lr(optimizer, cur_lr, args.engram_lr_mult)

            t_step0 = time.time()
            optimizer.zero_grad(set_to_none=True)
            accum_loss_t = torch.zeros((), device=device, dtype=torch.float32)
            fetch_sec = 0.0

            for _ in range(grad_accum):
                tf0 = time.time()
                b = train_loader.next_batch(timeout=180.0)
                fetch_sec += (time.time() - tf0)
                last_data_state = b["state"]

                inp = torch.from_numpy(b["input_ids"]).pin_memory().to(device, non_blocking=True)
                tgt = torch.from_numpy(b["target_ids"]).pin_memory().to(device, non_blocking=True)
                cu = torch.from_numpy(b["cu_seqlens"]).pin_memory().to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = active_model.compute_loss(inp, tgt, cu, b["max_seqlen"])
                    scaled = loss / float(grad_accum)
                scaled.backward()
                accum_loss_t.add_(loss.detach().float())

            accum_loss = float((accum_loss_t / float(grad_accum)).item())

            act_gn = float(torch.nn.utils.clip_grad_norm_(active_params_list, args.grad_clip).item())
            eng_gn = float(torch.nn.utils.clip_grad_norm_(engram_params_list, args.grad_clip).item()) if engram_params_list else 0.0

            if not (math.isfinite(accum_loss) and math.isfinite(act_gn) and math.isfinite(eng_gn)):
                raise RuntimeError(f"NaN/Inf at step={step}: loss={accum_loss}, act_gn={act_gn}, eng_gn={eng_gn}")

            optimizer.step()
            torch.cuda.synchronize()
            dt_step = time.time() - t_step0

            step += 1
            tokens_seen += args.global_tokens_per_step
            final_train_loss = accum_loss

            if not first_step_done:
                first_step_done = True
                peak_g = torch.cuda.max_memory_allocated() / (1024**3)
                print(
                    f"[Step 1 Warmup] loss={accum_loss:.4f} | dt={dt_step:.2f}s | fetch={fetch_sec:.2f}s | peak_vram={peak_g:.2f} GiB",
                    flush=True,
                )
            else:
                steady_tokens += args.global_tokens_per_step
                steady_sec += dt_step

            if step % args.log_every_steps == 0 or (step - start_step) <= 3:
                step_tps = args.global_tokens_per_step / max(dt_step, 1e-6)
                avg_tps = steady_tokens / max(steady_sec, 1e-6) if steady_sec > 0 else step_tps
                peak_g = torch.cuda.max_memory_allocated() / (1024**3)
                rec = {
                    "run": args.run_name,
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "seq_len": args.seq_len,
                    "train_loss": round(accum_loss, 5),
                    "lr_backbone": cur_lr,
                    "lr_engram": cur_lr * args.engram_lr_mult if engram_params_list else 0.0,
                    "active_grad_norm": round(act_gn, 4),
                    "engram_grad_norm": float(f"{eng_gn:.4e}"),
                    "step_sec": round(dt_step, 3),
                    "fetch_sec": round(fetch_sec, 3),
                    "step_tok_per_sec": round(step_tps, 1),
                    "avg_tok_per_sec": round(avg_tps, 1),
                    "peak_vram_gib": round(peak_g, 2),
                    "total_hours": round(total_hours, 3),
                }
                for mp in (metrics_path, global_metrics_path):
                    with mp.open("a") as mf:
                        mf.write(json.dumps(rec) + "\n")
                if wandb_run is not None:
                    wandb_run.log(rec, step=step)
                print(
                    f"[Step {step:5d}] tok={tokens_seen/1e6:7.1f}M | loss={accum_loss:.4f} | "
                    f"gn=({act_gn:.2f}/{eng_gn:.2e}) | lr={cur_lr:.2e} | "
                    f"tps={avg_tps:,.0f} (step={dt_step:.2f}s, fetch={fetch_sec:.2f}s) | VRAM={peak_g:.2f}G",
                    flush=True,
                )

            if args.eval_every_steps > 0 and step % args.eval_every_steps == 0:
                vl = evaluate_batches(active_model, val_batches, device)
                latest_val_loss = vl
                if vl < best_val_loss:
                    best_val_loss = vl
                vrec = {
                    "run": args.run_name,
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "seq_len": args.seq_len,
                    "val_loss": round(vl, 5),
                    "val_ppl": round(math.exp(min(vl, 20)), 3),
                    "total_hours": round(total_hours, 3),
                }
                for mp in (metrics_path, global_metrics_path):
                    with mp.open("a") as mf:
                        mf.write(json.dumps(vrec) + "\n")
                if wandb_run is not None:
                    wandb_run.log(vrec, step=step)
                print(
                    f"[Eval step={step}] val_loss={vl:.4f} (ppl={math.exp(min(vl, 20)):.2f}, best={best_val_loss:.4f})",
                    flush=True,
                )

            # Immutable milestone checkpoint (e.g. ckpt_10h fork point)
            if (
                args.milestone_tag
                and not milestone_saved
                and (
                    (args.milestone_hours > 0 and total_hours >= args.milestone_hours)
                    or (args.milestone_tokens > 0 and tokens_seen >= args.milestone_tokens)
                )
            ):
                meta = {
                    "run_name": args.run_name,
                    "arch": args.arch,
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "elapsed_train_sec": prior_train_sec + (time.time() - run_start),
                    "best_val_loss": best_val_loss,
                    "data_state": last_data_state,
                    "model_config": dataclasses.asdict(mcfg),
                }
                save_checkpoint(ckpt_dir, args.milestone_tag, active_model, optimizer, meta, weights_only=False)
                milestone_saved = True

            # Automatic 30-min resumable checkpoint
            if args.ckpt_every_minutes > 0 and (time.time() - last_ckpt_time) >= args.ckpt_every_minutes * 60.0:
                meta = {
                    "run_name": args.run_name,
                    "arch": args.arch,
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "elapsed_train_sec": prior_train_sec + (time.time() - run_start),
                    "best_val_loss": best_val_loss,
                    "data_state": last_data_state,
                    "model_config": dataclasses.asdict(mcfg),
                }
                save_checkpoint(ckpt_dir, args.periodic_ckpt_tag, active_model, optimizer, meta, weights_only=False)
                last_ckpt_time = time.time()

    finally:
        if completed_normally:
            try:
                vl_final = evaluate_batches(active_model, val_batches, device)
                latest_val_loss = vl_final
                if vl_final < best_val_loss:
                    best_val_loss = vl_final
                print(f"[Final Eval step={step}] val_loss={vl_final:.4f} (ppl={math.exp(min(vl_final, 20)):.2f})", flush=True)
            except Exception as e:
                print(f"[Final Eval WARNING] {e}", flush=True)

        save_tag = None
        if completed_normally and not args.no_save_final:
            save_tag = args.final_ckpt_tag
        elif (not completed_normally) and step > start_step and args.ckpt_every_minutes > 0:
            # Never overwrite milestone tag (e.g. ckpt_10h) on interrupt; save to periodic resume tag instead!
            save_tag = args.periodic_ckpt_tag

        if save_tag is not None:
            meta = {
                "run_name": args.run_name,
                "arch": args.arch,
                "step": step,
                "tokens_seen": tokens_seen,
                "elapsed_train_sec": prior_train_sec + (time.time() - run_start),
                "best_val_loss": best_val_loss,
                "final_val_loss": latest_val_loss,
                "final_train_loss": final_train_loss,
                "data_state": last_data_state,
                "model_config": dataclasses.asdict(mcfg),
            }
            save_checkpoint(ckpt_dir, save_tag, active_model, optimizer, meta, weights_only=False)

        train_loader.close()
        if wandb_run is not None:
            wandb_run.finish()

    avg_tps = steady_tokens / max(steady_sec, 1e-6) if steady_sec > 0 else 0.0
    summary = {
        "run_name": args.run_name,
        "arch": args.arch,
        "seq_len": args.seq_len,
        "micro_tokens": args.micro_tokens,
        "grad_accum": grad_accum,
        "steps_completed": step - start_step,
        "final_step": step,
        "tokens_seen": tokens_seen,
        "steady_tok_per_sec": round(avg_tps, 1),
        "final_train_loss": round(final_train_loss, 5) if final_train_loss is not None else None,
        "final_val_loss": round(latest_val_loss, 5) if latest_val_loss is not None else None,
        "best_val_loss": round(best_val_loss, 5) if math.isfinite(best_val_loss) else None,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "param_counts": p_counts,
        "elapsed_min": round((time.time() - run_start) / 60.0, 2),
        "completed_normally": completed_normally,
    }
    (logs_dir / f"{args.run_name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[Summary {args.run_name}] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--arch", type=str, choices=("kda_engram", "vanilla_gqa"), default="kda_engram")
    p.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/kda_engram_220m")
    p.add_argument("--hf-tokenizer-repo", type=str, default="rajat5039/kda-engram-220m-tpu-8k")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--micro-tokens", type=int, default=16384)
    p.add_argument("--global-tokens-per-step", type=int, default=524288)
    p.add_argument("--data-mix", type=str, choices=("stage_2a", "stage_2b_long", "stage_2c_long_rag"), default="stage_2a")
    p.add_argument("--backbone-lr", type=float, default=6e-4)
    p.add_argument("--engram-lr-mult", type=float, default=5.0)
    p.add_argument("--backbone-wd", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--schedule-mode", type=str, choices=("wsd_stable", "wsd_decay"), default="wsd_stable")
    p.add_argument("--decay-start-step", type=int, default=0)
    p.add_argument("--decay-steps", type=int, default=1000)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--target-total-tokens", type=int, default=0)
    p.add_argument("--ckpt-every-minutes", type=float, default=30.0)
    p.add_argument("--periodic-ckpt-tag", type=str, default="latest")
    p.add_argument("--final-ckpt-tag", type=str, default="latest")
    p.add_argument("--no-save-final", action="store_true")
    p.add_argument("--milestone-tag", type=str, default=None)
    p.add_argument("--milestone-hours", type=float, default=0.0)
    p.add_argument("--milestone-tokens", type=int, default=0)
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--weights-only-resume", action="store_true")
    p.add_argument("--reset-step-on-resume", action="store_true")
    p.add_argument("--reset-data-on-resume", action="store_true")
    p.add_argument("--eval-every-steps", type=int, default=100)
    p.add_argument("--eval-at-start", action="store_true")
    p.add_argument("--val-batches", type=int, default=4)
    p.add_argument("--log-every-steps", type=int, default=5)
    p.add_argument("--disable-wandb", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    s = run_training(build_argparser().parse_args())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if s.get("completed_normally", True) else 130)
