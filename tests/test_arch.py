"""Phase 0 Architecture Verification Suite for A100 PyTorch KDA (3:1) + DeepSeek Engram.

Verifies:
1. Exact active (~220M-226M) vs. Engram hash table (~350M) vs. total (~570M-576M) parameter counts.
2. Strict cu_seqlens document isolation: changing tokens in Document 1 does NOT alter logits OR
   gradients in Document 2 (exact 0.0 across KDA, FA2 varlen GQA, Conv1d, AND Engram N-grams!).
3. Forward + backward + Fused AdamW step in BF16 at seq_len = 2048, 8192, and 16384 without OOM or NaN.
4. Engram hash embedding table receives non-zero gradients with weight_decay == 0.0 (verified both by
   param group config AND exact 0.0 delta on untouched rows!) and lr == 5 * backbone_lr.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import ModelConfig, make_baseline_config
from model import KDAEngramLM, build_optimizer, count_parameters


def test_parameter_counts(device: torch.device) -> dict:
    print("\n=== TEST 1: EXACT PARAMETER COUNTS ===", flush=True)
    with torch.device("meta"):
        m_meta = KDAEngramLM(ModelConfig())
        counts = count_parameters(m_meta)
        b_meta = KDAEngramLM(make_baseline_config())
        b_counts = count_parameters(b_meta)

    active_m = counts["active_params"] / 1e6
    engram_m = counts["engram_table_params"] / 1e6
    total_m = counts["total_params"] / 1e6
    print(f"KDA-3:1 + Engram: Active={active_m:.2f}M | Engram={engram_m:.2f}M | Total={total_m:.2f}M", flush=True)
    print(f"Vanilla 16L GQA:  Active={b_counts['active_params']/1e6:.2f}M | Engram={b_counts['engram_table_params']/1e6:.2f}M", flush=True)

    assert 210.0 <= active_m <= 235.0, f"Active params {active_m:.2f}M out of ~220M range"
    assert 345.0 <= engram_m <= 355.0, f"Engram params {engram_m:.2f}M out of ~350M range"
    assert 560.0 <= total_m <= 585.0, f"Total params {total_m:.2f}M out of ~570M range"
    assert b_counts["engram_table_params"] == 0
    return {"kda_engram": counts, "baseline": b_counts}


def test_cu_seqlens_isolation(model: KDAEngramLM, device: torch.device) -> dict:
    print("\n=== TEST 2: STRICT CU_SEQLENS DOCUMENT ISOLATION ===", flush=True)
    model.eval()
    T = 1024
    split_pt = 389  # Non-chunk-aligned boundary! Tests both intra-chunk AND cross-chunk resets
    cu = torch.tensor([0, split_pt, T], dtype=torch.long, device=device)
    max_s = max(split_pt, T - split_pt)

    torch.manual_seed(7)
    toks_a = torch.randint(10, model.cfg.vocab_size, (T,), device=device, dtype=torch.long)
    toks_b = toks_a.clone()
    toks_b[:split_pt] = torch.randint(10, model.cfg.vocab_size, (split_pt,), device=device, dtype=torch.long)

    def _run(toks):
        model.zero_grad(set_to_none=True)
        box = {}
        def _hook(mod, inp, out):
            out.retain_grad()
            box["h"] = out
        hnd = model.embed.register_forward_hook(_hook)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model.forward_logits(toks, cu, max_s)
            loss = (logits[split_pt:, :128].float() ** 2).mean()
        loss.backward()
        hnd.remove()
        dh = box["h"].grad.detach().clone()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        return logits.detach(), dh, grads

    # Pass A1, Pass A2 (exact same input -> measures FA2 atomicAdd backward nondet noise floor), Pass B (Doc 1 mutated)
    logits_a1, dh_a1, grads_a1 = _run(toks_a)
    _, _, grads_a2 = _run(toks_a)
    logits_b, dh_b, grads_b = _run(toks_b)

    doc2_logit_diff = (logits_a1[split_pt:].float() - logits_b[split_pt:].float()).abs().max().item()
    doc1_logit_change = (logits_a1[:split_pt].float() - logits_b[:split_pt].float()).abs().max().item()
    doc1_grad_leak = dh_b[:split_pt].abs().max().item()

    same_input_act_nondet = max(
        (grads_a1[n].float() - grads_a2[n].float()).abs().max().item()
        for n in grads_a1
        if not getattr(dict(model.named_parameters())[n], "_is_engram_table", False)
    )
    mut_act_grad_diff = max(
        (grads_a1[n].float() - grads_b[n].float()).abs().max().item()
        for n in grads_a1
        if not getattr(dict(model.named_parameters())[n], "_is_engram_table", False)
    )
    same_input_eng_nondet = max(
        (grads_a1[n].float() - grads_a2[n].float()).abs().max().item()
        for n in grads_a1
        if getattr(dict(model.named_parameters())[n], "_is_engram_table", False)
    )
    mut_eng_grad_diff = max(
        (grads_a1[n].float() - grads_b[n].float()).abs().max().item()
        for n in grads_a1
        if getattr(dict(model.named_parameters())[n], "_is_engram_table", False)
    )

    res = {
        "split_boundary": split_pt,
        "doc1_mutation_change_sanity": round(doc1_logit_change, 5),
        "doc2_logit_max_abs_diff": doc2_logit_diff,
        "doc1_input_grad_leak_from_doc2_loss": doc1_grad_leak,
        "doc2_active_grad_max_abs_diff": mut_act_grad_diff,
        "same_input_active_grad_nondet_floor": same_input_act_nondet,
        "doc2_engram_grad_max_abs_diff": mut_eng_grad_diff,
        "same_input_engram_grad_nondet_floor": same_input_eng_nondet,
    }
    print("Isolation results:", json.dumps(res, indent=2), flush=True)
    assert doc1_logit_change > 1e-2, "Sanity failed: Doc 1 mutation did not affect Doc 1 logits"
    assert doc2_logit_diff == 0.0, f"Cross-doc logit bleed: {doc2_logit_diff}"
    assert doc1_grad_leak == 0.0, f"Cross-doc backward gradient leak into Doc 1: {doc1_grad_leak}"
    assert mut_act_grad_diff <= max(2e-3, 3.0 * same_input_act_nondet), (
        f"Active grad diff {mut_act_grad_diff} exceeds CUDA nondet floor {same_input_act_nondet}"
    )
    assert mut_eng_grad_diff <= max(5e-4, 3.0 * same_input_eng_nondet), (
        f"Engram grad diff {mut_eng_grad_diff} exceeds CUDA nondet floor {same_input_eng_nondet}"
    )
    model.zero_grad(set_to_none=True)
    return res


def test_fwd_bwd_and_engram_optim(model: KDAEngramLM, device: torch.device) -> dict:
    print("\n=== TEST 3 & 4: BF16 FWD+BWD+FUSED ADAMW AT S=2048, 8192, 16384 ===", flush=True)
    opt = build_optimizer(model, backbone_lr=6e-4, engram_lr_mult=5.0, weight_decay=0.1)

    # Verify optimizer param groups strictly!
    g_by_name = {g["name"]: g for g in opt.param_groups}
    assert g_by_name["backbone_decay"]["weight_decay"] == 0.1
    assert g_by_name["backbone_no_decay"]["weight_decay"] == 0.0
    assert g_by_name["engram_tables"]["weight_decay"] == 0.0
    assert math.isclose(g_by_name["engram_tables"]["lr"], 5.0 * g_by_name["backbone_decay"]["lr"], rel_tol=1e-6)
    print(
        f"Optimizer groups verified: backbone_decay(lr={g_by_name['backbone_decay']['lr']}, wd=0.1), "
        f"engram_tables(lr={g_by_name['engram_tables']['lr']}, wd=0.0)",
        flush=True,
    )

    results = {}
    for seq_len in (2048, 8192, 16384):
        model.train()
        use_ckpt = (seq_len >= 8192)
        model.set_grad_checkpointing(ckpt_ffn=use_ckpt, ckpt_attn=use_ckpt)

        # Pack exact 16,384 tokens at S=2048/8192/16384 (8x2K, 2x8K, 1x16K) to test real training VRAM!
        total_toks = 16384
        n_docs = total_toks // seq_len
        cu = torch.arange(0, total_toks + 1, seq_len, dtype=torch.long, device=device)
        inp = torch.randint(10, model.cfg.vocab_size, (total_toks,), device=device, dtype=torch.long)
        tgt = torch.randint(10, model.cfg.vocab_size, (total_toks,), device=device, dtype=torch.long)

        # Grab Layer 2 Engram table snapshot before step; check rows never touched yet (grad==0 AND exp_avg==0)
        eng_param = next(p for p in model.parameters() if getattr(p, "_is_engram_table", False))
        eng_before = eng_param.detach().clone()
        prior_m = opt.state[eng_param].get("exp_avg") if eng_param in opt.state else None
        never_touched_prior = (prior_m.abs().sum(dim=-1) == 0.0) if prior_m is not None else torch.ones(eng_param.shape[0], dtype=torch.bool, device=device)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model.compute_loss(inp, tgt, cu, seq_len)
        loss.backward()

        act_gn = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.grad is not None and not getattr(p, "_is_engram_table", False)],
            1.0,
        ).item()
        eng_gn = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.grad is not None and getattr(p, "_is_engram_table", False)],
            1.0,
        ).item()

        row_grad_abs = eng_param.grad.abs().sum(dim=-1)
        untouched_mask = (row_grad_abs == 0.0) & never_touched_prior
        touched_mask = (row_grad_abs > 0.0)
        n_touched = int(touched_mask.sum().item())
        n_untouched = int(untouched_mask.sum().item())

        opt.step()
        torch.cuda.synchronize()
        dt_ms = (time.time() - t0) * 1000.0
        peak_gib = torch.cuda.max_memory_allocated() / (1024**3)

        eng_delta = (eng_param.detach() - eng_before).abs()
        untouched_max_delta = eng_delta[untouched_mask].max().item() if n_untouched > 0 else 0.0
        touched_max_delta = eng_delta[touched_mask].max().item() if n_touched > 0 else 0.0
        del eng_before, eng_delta, prior_m, never_touched_prior, untouched_mask, touched_mask
        torch.cuda.empty_cache()

        r = {
            "seq_len": seq_len,
            "total_packed_tokens": total_toks,
            "n_packed_docs": n_docs,
            "selective_ckpt": use_ckpt,
            "loss": round(loss.item(), 4),
            "active_grad_norm": round(act_gn, 4),
            "engram_grad_norm": round(eng_gn, 4),
            "engram_touched_rows": n_touched,
            "engram_untouched_rows": n_untouched,
            "engram_untouched_max_delta_wd0_check": untouched_max_delta,
            "engram_touched_max_delta": round(touched_max_delta, 6),
            "step_ms": round(dt_ms, 1),
            "micro_tok_per_sec": round(total_toks / (dt_ms / 1000.0), 1),
            "peak_vram_gib": round(peak_gib, 2),
        }
        print(f"S={seq_len} results:", json.dumps(r, indent=2), flush=True)

        assert math.isfinite(loss.item()), f"Non-finite loss at S={seq_len}"
        assert act_gn > 0.0 and math.isfinite(act_gn), f"Bad active grad norm at S={seq_len}"
        assert eng_gn > 0.0 and math.isfinite(eng_gn), f"Zero or NaN Engram grad norm at S={seq_len}"
        assert n_touched > 0 and touched_max_delta > 0.0, "Engram table failed to update!"
        assert untouched_max_delta == 0.0, f"Engram weight decay leak! untouched delta={untouched_max_delta}"
        assert peak_gib < 36.0, f"Peak VRAM {peak_gib:.2f} GiB too close to 40GB limit!"
        results[f"S{seq_len}"] = r

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda")
    t0 = time.time()
    p_res = test_parameter_counts(device)

    model = KDAEngramLM(ModelConfig()).to(device)
    iso_res = test_cu_seqlens_isolation(model, device)
    fb_res = test_fwd_bwd_and_engram_optim(model, device)

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
        "test1_param_counts": p_res,
        "test2_cu_seqlens_isolation": iso_res,
        "test3_4_fwd_bwd_optim": fb_res,
        "elapsed_sec": round(time.time() - t0, 2),
        "status": "ALL_TESTS_PASSED",
    }
    print("\n=== ALL PHASE 0 A100 ARCHITECTURE TESTS PASSED ===", flush=True)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2))
        print(f"Saved report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
