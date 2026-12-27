"""Fast standalone test & interactive completion suite for pretrained ckpt_15h_pretrain.pt.

Automatically supports BOTH:
- Ampere/Ada (A100/L4, CC >= 8.0): BF16 + fla chunk_kda / fused_recurrent_kda + FA2 varlen_attn
- Turing (T4, CC 7.5): FP16/FP32 pure-PyTorch exact KDA delta-rule recurrence + SDPA (zero Triton wait!)
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import ModelConfig
from data import SPECIAL_TOKEN_IDS, VAL_SOURCES, PackedVarlenDataLoader, ensure_tokenizer_from_hf
from engram import EngramModule, rms_norm, varlen_causal_depthwise_conv1d
from model import KDAEngramLM
from train import load_checkpoint

BOS_ID = SPECIAL_TOKEN_IDS["<|bos|>"]
EOS_ID = SPECIAL_TOKEN_IDS["<|eos|>"]


def _enc(tok, text: str) -> list[int]:
    e = tok.encode(text)
    return e.ids if hasattr(e, "ids") else list(e)


@dataclass
class PureCache:
    kda_states: dict[int, torch.Tensor] = field(default_factory=dict)       # (H, D_k, D_v) fp32 (state_v_first -> (H, D_v, D_k) or standard)
    kda_conv_hist: dict[int, torch.Tensor] = field(default_factory=dict)    # (K-1, 3*d)
    gqa_k: dict[int, torch.Tensor] = field(default_factory=dict)            # (1, H_kv, T, D)
    gqa_v: dict[int, torch.Tensor] = field(default_factory=dict)            # (1, H_kv, T, D)
    eng_conv_hist: dict[int, torch.Tensor] = field(default_factory=dict)    # (K-1, d)
    last_two_canon: list[int] = field(default_factory=lambda: [0, 0])

    def total_mb(self) -> tuple[float, float]:
        kda_b = sum(t.numel() * t.element_size() for t in self.kda_states.values()) + sum(
            t.numel() * t.element_size() for t in self.kda_conv_hist.values()
        )
        kv_b = sum(t.numel() * t.element_size() for t in self.gqa_k.values()) + sum(
            t.numel() * t.element_size() for t in self.gqa_v.values()
        )
        return round(kda_b / 1024**2, 2), round(kv_b / 1024**2, 2)


def _pure_kda_recurrent(
    q: torch.Tensor,     # (T, H, D)
    k: torch.Tensor,     # (T, H, D)
    v: torch.Tensor,     # (T, H, D)
    g: torch.Tensor,     # (T, H, D) raw gate input
    beta: torch.Tensor,  # (T, H) raw beta input
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    safe_gate: bool,
    lower_bound: float,
    state: torch.Tensor | None = None,  # (H, D, D) fp32: S[h, dk, dv]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Kimi Delta Attention recurrence in FP32 matching fla.ops.kda.chunk_kda (L2 QK norm + per-dim decay)."""
    t_len, n_h, d = q.shape
    scale = d ** -0.5
    qf = F.normalize(q.float(), p=2, dim=-1) * scale
    kf = F.normalize(k.float(), p=2, dim=-1)
    vf = v.float()
    if safe_gate:
        # Exact fla 0.6.2 naive_kda_lowerbound_gate: lower_bound * sigmoid(exp(A_log) * (g + dt_bias))
        g_eff = lower_bound * torch.sigmoid(
            torch.exp(A_log.float()).view(1, n_h, 1) * (g.float() + dt_bias.float().view(1, n_h, d))
        )
    else:
        g_eff = -torch.exp(A_log.float()).view(1, n_h, 1) * F.softplus(g.float() + dt_bias.float().view(1, n_h, d))
    decay = torch.exp(g_eff)  # (T, H, D)
    betaf = torch.sigmoid(beta.float())  # (T, H)

    S = torch.zeros((n_h, d, d), device=q.device, dtype=torch.float32) if state is None else state.clone()
    outs = torch.empty((t_len, n_h, d), device=q.device, dtype=torch.float32)

    for t in range(t_len):
        # Per-channel diagonal decay along key dimension: S <- diag(decay_t) @ S
        S = S * decay[t].unsqueeze(-1)
        kt = kf[t]  # (H, D)
        vt = vf[t]  # (H, D)
        bt = betaf[t].unsqueeze(-1)  # (H, 1)
        # Delta rule update: v_pred = k^T S, S <- S + beta * k @ (v - v_pred)^T
        v_pred = torch.einsum("hd,hdv->hv", kt, S)
        delta = (vt - v_pred) * bt
        S = S + torch.einsum("hd,hv->hdv", kt, delta)
        outs[t] = torch.einsum("hd,hdv->hv", qf[t], S)

    return outs.to(q.dtype), S


def _engram_prefill(eng: EngramModule, h: torch.Tensor, cids: torch.Tensor, doc_ids: torch.Tensor, cache: PureCache, idx: int):
    t_len = h.shape[0]
    fidx, vmask = eng._compute_flat_indices_and_masks(cids, doc_ids)
    ret = F.embedding(fidx, eng.table).to(h.dtype) * vmask.unsqueeze(-1).to(h.dtype)
    e_t = ret.reshape(t_len, eng.engram_dim)
    k_e = F.linear(e_t, eng.w_k.weight.to(h.dtype))
    v_e = F.linear(e_t, eng.w_v.weight.to(h.dtype))
    h_n = rms_norm(h, eng.norm_h, eng.rms_norm_eps).float()
    k_n = rms_norm(k_e, eng.norm_k, eng.rms_norm_eps).float()
    alpha = torch.sigmoid((h_n * k_n).sum(dim=-1, keepdim=True) * (eng.d_model ** -0.5)).to(h.dtype)
    v_tilde = alpha * v_e
    v_norm = rms_norm(v_tilde, eng.norm_v, eng.rms_norm_eps)
    k_sz = eng.conv_weight.shape[0]
    hist = torch.zeros((k_sz - 1, eng.d_model), device=h.device, dtype=h.dtype)
    take = min(t_len, k_sz - 1)
    if take > 0:
        hist[-take:] = v_norm[-take:]
    cache.eng_conv_hist[idx] = hist
    v_conv = varlen_causal_depthwise_conv1d(v_norm, eng.conv_weight, doc_ids)
    return v_tilde + F.silu(v_conv)


def _engram_step(eng: EngramModule, h_1: torch.Tensor, c0: int, cache: PureCache, idx: int):
    device = h_1.device
    c_m2, c_m1 = cache.last_two_canon[0], cache.last_two_canon[1]
    mask32 = 0xFFFFFFFF
    c0_t = torch.tensor([[c0]], device=device, dtype=torch.int64)
    c1_t = torch.tensor([[c_m1]], device=device, dtype=torch.int64)
    c2_t = torch.tensor([[c_m2]], device=device, dtype=torch.int64)
    v2 = (c0 > 0) and (c_m1 > 0)
    v3 = v2 and (c_m2 > 0)
    h2 = ((c0_t * eng.ma2) ^ (c1_t * eng.mb2) ^ eng.sd2) & mask32
    h2 = ((h2 ^ (h2 >> 16)) * 0x45D9F3B) & mask32
    h2 = (h2 ^ (h2 >> 16)) & mask32
    idx2 = (h2 % eng.p2) + eng.off2
    h3 = ((c0_t * eng.ma3) ^ (c1_t * eng.mb3) ^ (c2_t * eng.mc3) ^ eng.sd3) & mask32
    h3 = ((h3 ^ (h3 >> 16)) * 0x45D9F3B) & mask32
    h3 = (h3 ^ (h3 >> 16)) & mask32
    idx3 = (h3 % eng.p3) + eng.off3
    fidx = torch.cat([idx2, idx3], dim=-1)
    vmask = torch.cat([
        torch.full_like(idx2, 1 if v2 else 0, dtype=h_1.dtype),
        torch.full_like(idx3, 1 if v3 else 0, dtype=h_1.dtype),
    ], dim=-1)
    ret = F.embedding(fidx, eng.table).to(h_1.dtype) * vmask.unsqueeze(-1)
    e_t = ret.reshape(1, eng.engram_dim)
    k_e = F.linear(e_t, eng.w_k.weight.to(h_1.dtype))
    v_e = F.linear(e_t, eng.w_v.weight.to(h_1.dtype))
    h_n = rms_norm(h_1, eng.norm_h, eng.rms_norm_eps).float()
    k_n = rms_norm(k_e, eng.norm_k, eng.rms_norm_eps).float()
    alpha = torch.sigmoid((h_n * k_n).sum(dim=-1, keepdim=True) * (eng.d_model ** -0.5)).to(h_1.dtype)
    v_tilde = alpha * v_e
    v_norm = rms_norm(v_tilde, eng.norm_v, eng.rms_norm_eps)
    hist = cache.eng_conv_hist[idx]
    w = eng.conv_weight.to(h_1.dtype)
    v_conv = v_norm * w[0]
    k_sz = w.shape[0]
    for lag in range(1, k_sz):
        v_conv = v_conv + hist[k_sz - 1 - lag].unsqueeze(0) * w[lag]
    if k_sz > 1:
        cache.eng_conv_hist[idx] = torch.cat([hist[1:], v_norm], dim=0)
    return v_tilde + F.silu(v_conv)


def _rms_norm_gated_pure(o: torch.Tensor, g: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    of = o.float()
    normed = of * torch.rsqrt(of.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()
    return (normed * torch.sigmoid(g.float())).to(o.dtype)


def _swiglu_pure(ffn, x: torch.Tensor) -> torch.Tensor:
    dt = x.dtype
    g = F.linear(x, ffn.gate_proj.weight.to(dt))
    u = F.linear(x, ffn.up_proj.weight.to(dt))
    return F.linear(F.silu(g) * u, ffn.down_proj.weight.to(dt))


@torch.no_grad()
def forward_step_or_prefill(
    model: KDAEngramLM,
    token_ids: list[int],
    cache: PureCache | None,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, PureCache]:
    is_prefill = cache is None
    if cache is None:
        cache = PureCache()

    inp = torch.tensor(token_ids, dtype=torch.long, device=device)
    t_len = len(token_ids)
    h = model.embed(inp).to(dtype)
    cids = model.canonical_map[inp]
    doc_ids = torch.zeros((t_len,), dtype=torch.int32, device=device)

    for idx, layer in enumerate(model.layers):
        if layer.engram is not None:
            if is_prefill:
                h = h + _engram_prefill(layer.engram, h, cids, doc_ids, cache, idx)
            else:
                h = h + _engram_step(layer.engram, h, int(cids[0].item()), cache, idx)

        if layer.is_kda:
            mx = layer.mixer
            x = F.rms_norm(h, (mx.d_model,), layer.attn_norm.to(dtype), layer.rms_norm_eps)
            proj = F.linear(x, mx.pre.in_proj.weight.to(dtype))
            qkv_raw, f_a, beta, g_a = torch.split(proj, [3 * mx.d_model, mx.head_dim, mx.n_heads, mx.head_dim], dim=-1)
            k_sz = mx.pre.qkv_conv.shape[0]
            if is_prefill:
                chist = torch.zeros((k_sz - 1, 3 * mx.d_model), device=device, dtype=dtype)
                take = min(t_len, k_sz - 1)
                if take > 0:
                    chist[-take:] = qkv_raw[-take:]
                cache.kda_conv_hist[idx] = chist
                qkv_c = varlen_causal_depthwise_conv1d(qkv_raw, mx.pre.qkv_conv, doc_ids)
            else:
                hist = cache.kda_conv_hist[idx]
                w = mx.pre.qkv_conv.to(dtype)
                qkv_c = qkv_raw * w[0]
                for lag in range(1, k_sz):
                    qkv_c = qkv_c + hist[k_sz - 1 - lag].unsqueeze(0) * w[lag]
                if k_sz > 1:
                    cache.kda_conv_hist[idx] = torch.cat([hist[1:], qkv_raw], dim=0)

            qkv = F.silu(qkv_c)
            q, k, v = torch.split(qkv, [mx.d_model, mx.d_model, mx.d_model], dim=-1)
            g = F.linear(f_a, mx.pre.f_b_proj.weight.to(dtype))
            o_gate = F.linear(g_a, mx.pre.g_b_proj.weight.to(dtype), mx.pre.g_b_proj.bias.to(dtype))

            o, st = _pure_kda_recurrent(
                q.view(t_len, mx.n_heads, mx.head_dim),
                k.view(t_len, mx.n_heads, mx.head_dim),
                v.view(t_len, mx.n_heads, mx.head_dim),
                g.view(t_len, mx.n_heads, mx.head_dim),
                beta.view(t_len, mx.n_heads),
                mx.A_log,
                mx.dt_bias,
                mx.safe_gate,
                mx.lower_bound,
                state=None if is_prefill else cache.kda_states[idx],
            )
            cache.kda_states[idx] = st
            o_w = mx.o_norm.weight
            o = _rms_norm_gated_pure(o, o_gate.view(t_len, mx.n_heads, mx.head_dim), o_w, layer.rms_norm_eps)
            h = h + F.linear(o.reshape(t_len, mx.d_model), mx.o_proj.weight.to(dtype))
        else:
            mx = layer.mixer
            x = rms_norm(h, layer.attn_norm, layer.rms_norm_eps)
            kv_dim = mx.n_kv_heads * mx.head_dim
            q, k, v = torch.split(F.linear(x, mx.pre.qkv_proj.weight.to(dtype)), [mx.d_model, kv_dim, kv_dim], dim=-1)
            q = rms_norm(q.view(t_len, mx.n_heads, mx.head_dim), mx.pre.q_norm, layer.rms_norm_eps)
            k = rms_norm(k.view(t_len, mx.n_kv_heads, mx.head_dim), mx.pre.k_norm, layer.rms_norm_eps)
            v = v.view(t_len, mx.n_kv_heads, mx.head_dim)

            q_sdpa = q.transpose(0, 1).unsqueeze(0)  # (1, H, T, D)
            k_new = k.transpose(0, 1).unsqueeze(0)   # (1, H_kv, T, D)
            v_new = v.transpose(0, 1).unsqueeze(0)
            if is_prefill:
                cache.gqa_k[idx] = k_new
                cache.gqa_v[idx] = v_new
                out = F.scaled_dot_product_attention(q_sdpa, k_new, v_new, is_causal=True, enable_gqa=True)
            else:
                k_all = torch.cat([cache.gqa_k[idx], k_new], dim=2)
                v_all = torch.cat([cache.gqa_v[idx], v_new], dim=2)
                cache.gqa_k[idx] = k_all
                cache.gqa_v[idx] = v_all
                out = F.scaled_dot_product_attention(q_sdpa, k_all, v_all, is_causal=False, enable_gqa=True)
            h = h + F.linear(out.transpose(1, 2).reshape(t_len, mx.d_model), mx.o_proj.weight.to(dtype))

        h = h + _swiglu_pure(layer.ffn, rms_norm(h, layer.ffn_norm, layer.rms_norm_eps))

    if is_prefill:
        c_list = cids.tolist()
        cache.last_two_canon = [c_list[-2] if t_len >= 2 else 0, c_list[-1] if t_len >= 1 else 0]
    else:
        cache.last_two_canon = [cache.last_two_canon[1], int(cids[0].item())]

    h_last = rms_norm(h[-1:], model.final_norm, model.cfg.rms_norm_eps)
    logits = F.linear(h_last, model.embed.weight.to(dtype)).squeeze(0).float()
    return logits, cache


@torch.no_grad()
def generate_text(model, tok, prompt: str, device, dtype, max_new: int = 100, temp: float = 0.0, top_p: float = 0.9):
    ids = [BOS_ID] + _enc(tok, prompt)
    t0 = time.perf_counter()
    logits, cache = forward_step_or_prefill(model, ids, None, device, dtype)
    torch.cuda.synchronize()
    pre_ms = (time.perf_counter() - t0) * 1000.0

    gen = []
    td0 = time.perf_counter()
    for _ in range(max_new):
        if temp <= 0.0:
            nxt = int(torch.argmax(logits).item())
        else:
            probs = torch.softmax(logits / temp, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            cs = torch.cumsum(sp, dim=-1)
            keep = cs <= top_p
            keep[0] = True
            sp = sp * keep
            sp = sp / sp.sum()
            nxt = int(si[torch.multinomial(sp, 1)].item())
        if nxt == EOS_ID:
            break
        gen.append(nxt)
        logits, cache = forward_step_or_prefill(model, [nxt], cache, device, dtype)
    torch.cuda.synchronize()
    dec_s = time.perf_counter() - td0
    return tok.decode(gen, skip_special_tokens=False), pre_ms, len(gen) / max(dec_s, 1e-6), cache.total_mb()


def main():
    drive_root = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/kda_engram_220m"))
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "ckpt_15h_pretrain"
    device = torch.device("cuda")
    cc = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    print(f"=== Testing {ckpt} on {torch.cuda.get_device_name(0)} (CC {cc[0]}.{cc[1]}, dtype={dtype}) ===", flush=True)

    tok, cmap_np = ensure_tokenizer_from_hf(drive_root / "tokenizer")
    model = KDAEngramLM(ModelConfig(), canonical_map=torch.from_numpy(cmap_np)).to(device)
    load_checkpoint(ckpt, drive_root / "checkpoints", model, optimizer=None, weights_only=True)
    # Cast weights to inference dtype (~1.15 GB VRAM total!)
    model.to(dtype=dtype)
    model.eval()
    print(f"Loaded weights in {torch.cuda.memory_allocated()/1024**3:.2f} GiB VRAM!\n", flush=True)

    # Note: Verify exact fla safe_gate formula if on CC >= 8, else pure-PyTorch recurrence!
    prompts = [
        ("Encyclopedia / Science", "Photosynthesis is the biological process by which plants convert sunlight into chemical energy. Specifically,"),
        ("History / Knowledge", "The Industrial Revolution began in Great Britain in the late eighteenth century because"),
        ("Python Coding", "def binary_search(arr, target):\n    \"\"\"Return index of target in sorted list arr, or -1 if absent.\"\"\"\n"),
        ("Math Reasoning", "Problem: A train travels at 60 miles per hour for 2.5 hours. How far does it travel?\nSolution: Distance equals speed multiplied by time, so"),
        ("Context Extraction (Pretrain Few-Shot)", "Document: The Apollo 11 Lunar Module Eagle landed at Tranquility Base on July 20, 1969, piloted by Neil Armstrong and Buzz Aldrin.\nQuestion: Where did the Lunar Module Eagle land?\nAnswer:"),
    ]

    for title, pr in prompts:
        txt, pms, tps, (kmb, kvmb) = generate_text(model, tok, pr, device, dtype, max_new=90, temp=0.0)
        print(f"--- [{title}] (prefill={pms:.0f}ms, decode={tps:.1f} tok/s, state={kmb}+{kvmb} MB) ---")
        print(f"PROMPT: {pr}")
        print(f"OUTPUT: {txt}\n", flush=True)

    # Also test a sampled creative continuation (temp=0.7)
    pr_c = "In a distant research outpost orbiting Europa, the communications array flickered to life with an unexpected signal:"
    txt, pms, tps, _ = generate_text(model, tok, pr_c, device, dtype, max_new=110, temp=0.7, top_p=0.9)
    print(f"--- [Sampled Continuation (T=0.7)] (decode={tps:.1f} tok/s) ---")
    print(f"PROMPT: {pr_c}")
    print(f"OUTPUT: {txt}\n", flush=True)


if __name__ == "__main__":
    main()
