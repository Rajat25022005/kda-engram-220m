"""Standalone Cross-Platform Inference & Interactive Chat/RAG CLI for kda-engram-220m.

Runs natively with ZERO CUDA/Triton/FlashAttention dependencies on:
  - Apple Silicon Macs (MPS, FP16 weights + FP32 KDA state — ~1.15 GB unified RAM)
  - NVIDIA CUDA GPUs (BF16/FP16)
  - Any CPU (FP32/BF16)

Implements exact O(1)-state Kimi Delta Attention (fla 0.6.2 safe_gate=-5.0, L2 QK norm,
per-channel diagonal decay, depthwise Conv1d k=4) + 4-layer NoPE Global GQA KV cache
+ DeepSeek Engram conditional N-gram memory at Layers 2 & 9.

Usage:
  # Run full live showcase (Multi-Turn Chat + Grounded Short-CoT RAG + Refusal + 2K NIAH)
  python src/inference.py --ckpt checkpoints/ckpt_3b_sft.pt --demo

  # Interactive multi-turn chat (supports /rag <context>, /clear, /quit)
  python src/inference.py --ckpt checkpoints/ckpt_3b_sft.pt --interactive

  # Also supports safetensors directly:
  python src/inference.py --ckpt export/ckpt_3b_sft.safetensors --demo
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import ModelConfig

SPECIAL_TOKEN_IDS = {
    "<|pad|>": 0,
    "<|bos|>": 1,
    "<|eos|>": 2,
    "<|system|>": 3,
    "<|user|>": 4,
    "<|assistant|>": 5,
    "<|context|>": 6,
    "<|think|>": 7,
    "</|think|>": 8,
    "<|end|>": 9,
}
BOS_ID = SPECIAL_TOKEN_IDS["<|bos|>"]
EOS_ID = SPECIAL_TOKEN_IDS["<|eos|>"]
SYS_ID = SPECIAL_TOKEN_IDS["<|system|>"]
USR_ID = SPECIAL_TOKEN_IDS["<|user|>"]
AST_ID = SPECIAL_TOKEN_IDS["<|assistant|>"]
CTX_ID = SPECIAL_TOKEN_IDS["<|context|>"]
THK_ID = SPECIAL_TOKEN_IDS["<|think|>"]
ETHK_ID = SPECIAL_TOKEN_IDS["</|think|>"]
END_ID = SPECIAL_TOKEN_IDS["<|end|>"]

CHAT_SYSTEM = "You are a helpful, accurate, and concise assistant."
RAG_SYSTEM = (
    "You are a concise, strictly grounded assistant. When context chunks are provided, "
    "verify facts briefly in your scratchpad using only the provided context before answering. "
    "If the context does not contain the answer, refuse clearly."
)

_HASH_MULT_A = (
    0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F,
    0x165667B1, 0xD3A2646C, 0xFD7046C5, 0xB55A4F09,
)
_HASH_MULT_B = (
    0x7FEB352D, 0x846CA68B, 0xA5A3564E, 0x517CC1B7,
    0x94D049BB, 0xBF58476D, 0x4CF5AD43, 0x6C62272E,
)
_HASH_MULT_C = (
    0x2C1B3C6D, 0x297A2D39, 0x9FB21C65, 0x94D049B1,
    0xDE5FB9D2, 0x1B873593, 0xCC9E2D51, 0xE6546B64,
)
_HASH_SEEDS = (
    0x12345679, 0x2345678B, 0x3456789D, 0x456789AF,
    0x56789BC1, 0x6789ACD3, 0x789ABDE5, 0x89ABCEF7,
)


def _enc(tok: Tokenizer, text: str) -> list[int]:
    e = tok.encode(text)
    return e.ids if hasattr(e, "ids") else list(e)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def _rms_norm_gated(o: torch.Tensor, g: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    of = o.float()
    normed = of * torch.rsqrt(of.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()
    return (normed * torch.sigmoid(g.float())).to(o.dtype)


def _causal_depthwise_conv1d_prefill(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Exact single-document causal depthwise Conv1d for prefill (T, D), weight (K, D)."""
    k_sz = weight.shape[0]
    w = weight.to(x.dtype)
    out = x * w[0]
    t_len = x.shape[0]
    for d in range(1, k_sz):
        if d < t_len:
            x_shift = F.pad(x[:-d], (0, 0, d, 0))
            out = out + x_shift * w[d]
    return out


class StandaloneEngram(nn.Module):
    """Exact DeepSeek Engram parameter layout (zero CUDA dependencies)."""

    def __init__(self, d_model: int, primes: tuple[int, ...], n2: int, n3: int, head_dim: int, conv_k: int, eps: float, layer_idx: int):
        super().__init__()
        self.d_model = d_model
        self.n_2gram_heads = n2
        self.n_3gram_heads = n3
        self.n_heads = n2 + n3
        self.head_dim = head_dim
        self.engram_dim = self.n_heads * head_dim
        self.rms_norm_eps = eps

        offsets, acc = [], 0
        for p in primes:
            offsets.append(acc)
            acc += p
        self.total_rows = acc

        self.table = nn.Parameter(torch.empty((acc, head_dim), dtype=torch.float16))
        self.w_k = nn.Linear(self.engram_dim, d_model, bias=False)
        self.w_v = nn.Linear(self.engram_dim, d_model, bias=False)
        self.norm_h = nn.Parameter(torch.ones(d_model))
        self.norm_k = nn.Parameter(torch.ones(d_model))
        self.norm_v = nn.Parameter(torch.ones(d_model))
        self.conv_weight = nn.Parameter(torch.zeros((conv_k, d_model)))

        # Keep hash constants on CPU int64 for guaranteed exact unsigned 32-bit math on MPS/CPU/CUDA
        salt = ((layer_idx + 1) * 0x9E3779B9) & 0xFFFFFFFF
        self.ma2 = np.array(_HASH_MULT_A[:n2], dtype=np.uint64)
        self.mb2 = np.array(_HASH_MULT_B[:n2], dtype=np.uint64)
        self.sd2 = np.array([s ^ salt for s in _HASH_SEEDS[:n2]], dtype=np.uint64)
        self.p2 = np.array(primes[:n2], dtype=np.uint64)
        self.off2 = np.array(offsets[:n2], dtype=np.uint64)

        self.ma3 = np.array(_HASH_MULT_A[n2:n2 + n3], dtype=np.uint64)
        self.mb3 = np.array(_HASH_MULT_B[n2:n2 + n3], dtype=np.uint64)
        self.mc3 = np.array(_HASH_MULT_C[n2:n2 + n3], dtype=np.uint64)
        self.sd3 = np.array([s ^ salt for s in _HASH_SEEDS[n2:n2 + n3]], dtype=np.uint64)
        self.p3 = np.array(primes[n2:n2 + n3], dtype=np.uint64)
        self.off3 = np.array(offsets[n2:n2 + n3], dtype=np.uint64)

    def _hash_indices_np(self, c0: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m32 = np.uint64(0xFFFFFFFF)
        c0u, c1u, c2u = c0[:, None].astype(np.uint64), c1[:, None].astype(np.uint64), c2[:, None].astype(np.uint64)

        h2 = ((c0u * self.ma2) ^ (c1u * self.mb2) ^ self.sd2) & m32
        h2 = ((h2 ^ (h2 >> np.uint64(16))) * np.uint64(0x45D9F3B)) & m32
        h2 = (h2 ^ (h2 >> np.uint64(16))) & m32
        idx2 = (h2 % self.p2) + self.off2

        h3 = ((c0u * self.ma3) ^ (c1u * self.mb3) ^ (c2u * self.mc3) ^ self.sd3) & m32
        h3 = ((h3 ^ (h3 >> np.uint64(16))) * np.uint64(0x45D9F3B)) & m32
        h3 = (h3 ^ (h3 >> np.uint64(16))) & m32
        idx3 = (h3 % self.p3) + self.off3

        flat_idx = np.concatenate([idx2, idx3], axis=-1).astype(np.int64)
        v2 = ((c0 > 0) & (c1 > 0))[:, None]
        v3 = (v2 & (c2 > 0)[:, None])
        mask = np.concatenate([np.broadcast_to(v2, idx2.shape), np.broadcast_to(v3, idx3.shape)], axis=-1).astype(np.float32)
        return flat_idx, mask


class StandaloneSwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, ffn_hidden, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_hidden, bias=False)
        self.down_proj = nn.Linear(ffn_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class StandaloneKDAPre(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, conv_size: int):
        super().__init__()
        self.in_proj = nn.Linear(d_model, 3 * d_model + head_dim + n_heads + head_dim, bias=False)
        self.qkv_conv = nn.Parameter(torch.zeros((conv_size, 3 * d_model)))
        self.f_b_proj = nn.Linear(head_dim, d_model, bias=False)
        self.g_b_proj = nn.Linear(head_dim, d_model, bias=True)


class StandaloneRMSNormWeight(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))


class StandaloneKDALayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, conv_size: int, safe_gate: bool, lower_bound: float):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.safe_gate = safe_gate
        self.lower_bound = lower_bound
        self.pre = StandaloneKDAPre(d_model, n_heads, head_dim, conv_size)
        self.A_log = nn.Parameter(torch.zeros(n_heads))
        self.dt_bias = nn.Parameter(torch.zeros(d_model))
        self.o_norm = StandaloneRMSNormWeight(head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)


class StandaloneGQAPre(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, head_dim: int):
        super().__init__()
        kv_dim = n_kv_heads * head_dim
        self.qkv_proj = nn.Linear(d_model, d_model + 2 * kv_dim, bias=False)
        self.q_norm = nn.Parameter(torch.ones(head_dim))
        self.k_norm = nn.Parameter(torch.ones(head_dim))


class StandaloneGQALayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, head_dim: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.pre = StandaloneGQAPre(d_model, n_heads, n_kv_heads, head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)


class StandaloneBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int, engram_primes: tuple[int, ...] | None):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_kda = cfg.is_kda_layer[layer_idx]
        self.rms_norm_eps = cfg.rms_norm_eps
        self.engram = (
            StandaloneEngram(
                cfg.d_model, engram_primes, cfg.engram_n_2gram_heads, cfg.engram_n_3gram_heads,
                cfg.engram_head_dim, cfg.engram_conv_kernel, cfg.rms_norm_eps, layer_idx,
            )
            if engram_primes is not None
            else None
        )
        self.attn_norm = nn.Parameter(torch.ones(cfg.d_model))
        if self.is_kda:
            self.mixer = StandaloneKDALayer(cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.kda_conv_size, cfg.kda_safe_gate, cfg.kda_lower_bound)
        else:
            self.mixer = StandaloneGQALayer(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim)
        self.ffn_norm = nn.Parameter(torch.ones(cfg.d_model))
        self.ffn = StandaloneSwiGLU(cfg.d_model, cfg.ffn_hidden)


class StandaloneKDAEngramLM(nn.Module):
    """Exact state_dict-compatible standalone inference model for kda-engram-220m."""

    def __init__(self, cfg: ModelConfig, canonical_map: np.ndarray):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.register_buffer("canonical_map", torch.from_numpy(canonical_map.astype(np.int32)), persistent=True)
        engram_map = {li: cfg.engram_layer_primes[i] for i, li in enumerate(cfg.engram_layers)}
        self.layers = nn.ModuleList([StandaloneBlock(cfg, i, engram_map.get(i)) for i in range(cfg.n_layers)])
        self.final_norm = nn.Parameter(torch.ones(cfg.d_model))
        self._cmap_np = canonical_map.astype(np.int64)


@dataclass
class HybridCache:
    kda_states: dict[int, torch.Tensor] = field(default_factory=dict)     # (H, D, D) fp32
    kda_conv_hist: dict[int, torch.Tensor] = field(default_factory=dict)  # (K-1, 3*d)
    gqa_k: dict[int, torch.Tensor] = field(default_factory=dict)          # (1, H_kv, T, D)
    gqa_v: dict[int, torch.Tensor] = field(default_factory=dict)          # (1, H_kv, T, D)
    eng_conv_hist: dict[int, torch.Tensor] = field(default_factory=dict)  # (K-1, d)
    last_two_canon: list[int] = field(default_factory=lambda: [0, 0])

    def memory_mb(self) -> tuple[float, float, float]:
        kda_b = sum(t.numel() * t.element_size() for t in self.kda_states.values()) + sum(
            t.numel() * t.element_size() for t in self.kda_conv_hist.values()
        )
        kv_b = sum(t.numel() * t.element_size() for t in self.gqa_k.values()) + sum(
            t.numel() * t.element_size() for t in self.gqa_v.values()
        )
        eng_b = sum(t.numel() * t.element_size() for t in self.eng_conv_hist.values())
        return round(kda_b / 1024**2, 2), round(kv_b / 1024**2, 2), round((kda_b + kv_b + eng_b) / 1024**2, 2)


def _sync_device(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _kda_recurrent_exact(
    q: torch.Tensor,     # (T, H, D)
    k: torch.Tensor,     # (T, H, D)
    v: torch.Tensor,     # (T, H, D)
    g: torch.Tensor,     # (T, H, D)
    beta: torch.Tensor,  # (T, H)
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    safe_gate: bool,
    lower_bound: float,
    state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    t_len, n_h, d = q.shape
    qf = F.normalize(q.float(), p=2, dim=-1) * (d ** -0.5)
    kf = F.normalize(k.float(), p=2, dim=-1)
    vf = v.float()
    if safe_gate:
        g_eff = lower_bound * torch.sigmoid(torch.exp(A_log.float()).view(1, n_h, 1) * (g.float() + dt_bias.float().view(1, n_h, d)))
    else:
        g_eff = -torch.exp(A_log.float()).view(1, n_h, 1) * F.softplus(g.float() + dt_bias.float().view(1, n_h, d))
    decay = torch.exp(g_eff)
    betaf = torch.sigmoid(beta.float())

    S = torch.zeros((n_h, d, d), device=q.device, dtype=torch.float32) if state is None else state
    if t_len == 1:
        # Fast O(1) 1-token decode path (zero loop / zero allocation overhead)
        S = S * decay[0].unsqueeze(-1)
        kt = kf[0]  # (H, D)
        v_pred = torch.bmm(kt.unsqueeze(1), S).squeeze(1)  # (H, D)
        delta = (vf[0] - v_pred) * betaf[0].unsqueeze(-1)  # (H, D)
        S = S + kt.unsqueeze(2) * delta.unsqueeze(1)       # (H, D, D)
        out = torch.bmm(qf[0].unsqueeze(1), S).squeeze(1)  # (H, D)
        return out.unsqueeze(0).to(q.dtype), S

    S = S.clone()
    outs = torch.empty((t_len, n_h, d), device=q.device, dtype=torch.float32)
    for t in range(t_len):
        S = S * decay[t].unsqueeze(-1)
        kt = kf[t]
        v_pred = torch.bmm(kt.unsqueeze(1), S).squeeze(1)
        delta = (vf[t] - v_pred) * betaf[t].unsqueeze(-1)
        S = S + kt.unsqueeze(2) * delta.unsqueeze(1)
        outs[t] = torch.bmm(qf[t].unsqueeze(1), S).squeeze(1)
    return outs.to(q.dtype), S


@torch.no_grad()
def forward_step_or_prefill(
    model: StandaloneKDAEngramLM,
    token_ids: list[int],
    cache: HybridCache | None,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, HybridCache]:
    is_prefill = cache is None
    if cache is None:
        cache = HybridCache()

    t_len = len(token_ids)
    inp = torch.tensor(token_ids, dtype=torch.long, device=device)
    h = model.embed(inp).to(dtype)

    # Canonical IDs for Engram N-grams computed cleanly in NumPy (bit-exact uint64 -> uint32)
    c0_np = model._cmap_np[np.array(token_ids, dtype=np.int64)]
    if is_prefill:
        c1_np = np.concatenate([np.zeros(1, dtype=np.int64), c0_np[:-1]])
        c2_np = np.concatenate([np.zeros(2, dtype=np.int64), c0_np[:-2]]) if t_len >= 2 else np.zeros(t_len, dtype=np.int64)
    else:
        c1_np = np.array([cache.last_two_canon[1]], dtype=np.int64)
        c2_np = np.array([cache.last_two_canon[0]], dtype=np.int64)

    for idx, layer in enumerate(model.layers):
        if layer.engram is not None:
            eng = layer.engram
            fidx_np, vmask_np = eng._hash_indices_np(c0_np, c1_np, c2_np)
            fidx = torch.from_numpy(fidx_np).to(device)
            vmask = torch.from_numpy(vmask_np).to(device=device, dtype=dtype).unsqueeze(-1)
            ret = F.embedding(fidx, eng.table).to(dtype) * vmask
            e_t = ret.reshape(t_len, eng.engram_dim)
            k_e = eng.w_k(e_t)
            v_e = eng.w_v(e_t)
            h_n = _rms_norm(h, eng.norm_h, eng.rms_norm_eps).float()
            k_n = _rms_norm(k_e, eng.norm_k, eng.rms_norm_eps).float()
            alpha = torch.sigmoid((h_n * k_n).sum(dim=-1, keepdim=True) * (eng.d_model ** -0.5)).to(dtype)
            v_tilde = alpha * v_e
            v_norm = _rms_norm(v_tilde, eng.norm_v, eng.rms_norm_eps)
            k_sz = eng.conv_weight.shape[0]
            if is_prefill:
                hist = torch.zeros((k_sz - 1, eng.d_model), device=device, dtype=dtype)
                take = min(t_len, k_sz - 1)
                if take > 0:
                    hist[-take:] = v_norm[-take:]
                cache.eng_conv_hist[idx] = hist
                v_conv = _causal_depthwise_conv1d_prefill(v_norm, eng.conv_weight)
            else:
                hist = cache.eng_conv_hist[idx]
                w = eng.conv_weight.to(dtype)
                v_conv = v_norm * w[0]
                for lag in range(1, k_sz):
                    v_conv = v_conv + hist[k_sz - 1 - lag].unsqueeze(0) * w[lag]
                if k_sz > 1:
                    cache.eng_conv_hist[idx] = torch.cat([hist[1:], v_norm], dim=0)
            h = h + v_tilde + F.silu(v_conv)

        if layer.is_kda:
            mx = layer.mixer
            x = _rms_norm(h, layer.attn_norm, layer.rms_norm_eps)
            proj = mx.pre.in_proj(x)
            qkv_raw, f_a, beta, g_a = torch.split(proj, [3 * mx.d_model, mx.head_dim, mx.n_heads, mx.head_dim], dim=-1)
            k_sz = mx.pre.qkv_conv.shape[0]
            if is_prefill:
                chist = torch.zeros((k_sz - 1, 3 * mx.d_model), device=device, dtype=dtype)
                take = min(t_len, k_sz - 1)
                if take > 0:
                    chist[-take:] = qkv_raw[-take:]
                cache.kda_conv_hist[idx] = chist
                qkv_c = _causal_depthwise_conv1d_prefill(qkv_raw, mx.pre.qkv_conv)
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
            g = mx.pre.f_b_proj(f_a)
            o_gate = mx.pre.g_b_proj(g_a)

            o, st = _kda_recurrent_exact(
                q.view(t_len, mx.n_heads, mx.head_dim),
                k.view(t_len, mx.n_heads, mx.head_dim),
                v.view(t_len, mx.n_heads, mx.head_dim),
                g.view(t_len, mx.n_heads, mx.head_dim),
                beta.view(t_len, mx.n_heads),
                mx.A_log, mx.dt_bias, mx.safe_gate, mx.lower_bound,
                state=None if is_prefill else cache.kda_states[idx],
            )
            cache.kda_states[idx] = st
            o = _rms_norm_gated(o, o_gate.view(t_len, mx.n_heads, mx.head_dim), mx.o_norm.weight, layer.rms_norm_eps)
            h = h + mx.o_proj(o.reshape(t_len, mx.d_model))
        else:
            mx = layer.mixer
            x = _rms_norm(h, layer.attn_norm, layer.rms_norm_eps)
            kv_dim = mx.n_kv_heads * mx.head_dim
            q, k, v = torch.split(mx.pre.qkv_proj(x), [mx.d_model, kv_dim, kv_dim], dim=-1)
            q = _rms_norm(q.view(t_len, mx.n_heads, mx.head_dim), mx.pre.q_norm, layer.rms_norm_eps)
            k = _rms_norm(k.view(t_len, mx.n_kv_heads, mx.head_dim), mx.pre.k_norm, layer.rms_norm_eps)
            v = v.view(t_len, mx.n_kv_heads, mx.head_dim)

            q_sdpa = q.transpose(0, 1).unsqueeze(0)
            k_new = k.transpose(0, 1).unsqueeze(0)
            v_new = v.transpose(0, 1).unsqueeze(0)
            if is_prefill:
                cache.gqa_k[idx] = k_new
                cache.gqa_v[idx] = v_new
                k_use, v_use = k_new, v_new
                causal = True
            else:
                k_use = torch.cat([cache.gqa_k[idx], k_new], dim=2)
                v_use = torch.cat([cache.gqa_v[idx], v_new], dim=2)
                cache.gqa_k[idx] = k_use
                cache.gqa_v[idx] = v_use
                causal = False
            rep = mx.n_heads // mx.n_kv_heads
            if rep > 1:
                k_use = k_use.repeat_interleave(rep, dim=1)
                v_use = v_use.repeat_interleave(rep, dim=1)
            out = F.scaled_dot_product_attention(q_sdpa, k_use, v_use, is_causal=causal)
            h = h + mx.o_proj(out.transpose(1, 2).reshape(t_len, mx.d_model))

        h = h + layer.ffn(_rms_norm(h, layer.ffn_norm, layer.rms_norm_eps))

    if is_prefill:
        cache.last_two_canon = [int(c0_np[-2]) if t_len >= 2 else 0, int(c0_np[-1]) if t_len >= 1 else 0]
    else:
        cache.last_two_canon = [cache.last_two_canon[1], int(c0_np[0])]

    h_last = _rms_norm(h[-1:], model.final_norm, model.cfg.rms_norm_eps)
    logits = F.linear(h_last, model.embed.weight.to(dtype)).squeeze(0).float()
    return logits, cache


def pick_device(requested: str = "auto") -> tuple[torch.device, torch.dtype]:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps"), torch.float16
        if torch.cuda.is_available():
            return torch.device("cuda"), (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        return torch.device("cpu"), torch.float32
    dev = torch.device(requested)
    if dev.type == "mps":
        return dev, torch.float16
    if dev.type == "cuda":
        return dev, (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    return dev, torch.float32


def load_model_and_tokenizer(
    ckpt_path: str | Path,
    tok_dir: str | Path,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[StandaloneKDAEngramLM, Tokenizer]:
    tok_dir = Path(tok_dir)
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    cmap = np.load(tok_dir / "canonical_map.npy").astype(np.int32)
    cfg = ModelConfig()
    model = StandaloneKDAEngramLM(cfg, cmap)

    ckpt_path = Path(ckpt_path)
    if ckpt_path.suffix == ".safetensors":
        from safetensors.torch import load_file
        sd = load_file(str(ckpt_path), device="cpu")
    else:
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
        sd = {k.replace("._orig_mod.", "."): v for k, v in sd.items()}

    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Ignore any extra training-only keys if present
    real_missing = [k for k in missing if not k.endswith("canonical_map")]
    assert not real_missing, f"Missing keys: {real_missing}"

    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model, tok


@torch.no_grad()
def generate_ids(
    model: StandaloneKDAEngramLM,
    tok: Tokenizer,
    prompt_ids: list[int],
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int = 180,
    temperature: float = 0.0,
    top_p: float = 0.9,
    repetition_penalty: float = 1.12,
    stop_ids: tuple[int, ...] = (END_ID, EOS_ID),
    stream_cb: Callable[[str], None] | None = None,
) -> tuple[list[int], dict]:
    _sync_device(device)
    t0 = time.perf_counter()
    logits, cache = forward_step_or_prefill(model, prompt_ids, None, device, dtype)
    _sync_device(device)
    pre_ms = (time.perf_counter() - t0) * 1000.0

    gen: list[int] = []
    recent = list(prompt_ids[-64:])
    prev_text = ""
    td0 = time.perf_counter()
    for _ in range(max_new_tokens):
        l = logits.clone()
        if repetition_penalty > 1.0 and recent:
            for tid in set(recent[-48:]):
                if l[tid] > 0:
                    l[tid] /= repetition_penalty
                else:
                    l[tid] *= repetition_penalty
        if temperature <= 0.0:
            nxt = int(torch.argmax(l).item())
        else:
            probs = torch.softmax(l / temperature, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            keep = torch.cumsum(sp, dim=-1) <= top_p
            keep[0] = True
            sp = sp * keep
            sp = sp / sp.sum()
            nxt = int(si[torch.multinomial(sp, 1)].item())

        if nxt in stop_ids:
            break
        gen.append(nxt)
        recent.append(nxt)
        if stream_cb is not None:
            cur_text = tok.decode(gen, skip_special_tokens=False)
            delta = cur_text[len(prev_text):]
            if delta:
                stream_cb(delta)
            prev_text = cur_text
        logits, cache = forward_step_or_prefill(model, [nxt], cache, device, dtype)

    _sync_device(device)
    dec_s = time.perf_counter() - td0
    kda_mb, kv_mb, tot_mb = cache.memory_mb()
    return gen, {
        "prompt_tokens": len(prompt_ids),
        "gen_tokens": len(gen),
        "prefill_ms": round(pre_ms, 1),
        "decode_tok_s": round(len(gen) / max(dec_s, 1e-6), 1),
        "kda_mb": kda_mb,
        "kv_mb": kv_mb,
        "total_state_mb": tot_mb,
    }


def run_demo(model: StandaloneKDAEngramLM, tok: Tokenizer, device: torch.device, dtype: torch.dtype, ckpt_name: str):
    print(f"\n{'='*74}")
    print(f" LIVE MAC INFERENCE DEMO | {ckpt_name} | device={device} ({dtype})")
    print(f"{'='*74}\n", flush=True)

    # 1. Grounded Short-CoT RAG (Answerable — 3 chunks)
    chunks = [
        "[Doc 1] The Aurora Observatory in Tromso operates twelve atmospheric lidars monitoring polar stratospheric clouds since 1998.",
        "[Doc 2] Project Helios was approved in March 2024 with a total budget of 42 million euros led by Dr. Elena Vance to deploy compact solid-state solar relays across alpine stations.",
        "[Doc 3] Coastal tide gauges in Bergen recorded a 4.2 cm mean sea-level rise between 2010 and 2022.",
    ]
    q_ans = "Who leads Project Helios and what is its total budget?"
    prompt_rag = [BOS_ID, SYS_ID] + _enc(tok, RAG_SYSTEM) + [END_ID]
    for ch in chunks:
        prompt_rag += [CTX_ID] + _enc(tok, ch) + [END_ID]
    prompt_rag += [USR_ID] + _enc(tok, q_ans) + [END_ID, AST_ID]

    print("[1/4] Grounded Multi-Chunk Short-CoT RAG (Answerable)")
    print(f"  Question: {q_ans}")
    print("  Output:   ", end="", flush=True)
    _, st1 = generate_ids(model, tok, prompt_rag, device, dtype, max_new_tokens=160, temperature=0.0, repetition_penalty=1.05, stream_cb=lambda s: print(s, end="", flush=True))
    print(f"\n  [Stats: prompt={st1['prompt_tokens']} tok | prefill={st1['prefill_ms']}ms | decode={st1['decode_tok_s']} tok/s | state={st1['total_state_mb']} MB]\n")

    # 2. Unanswerable RAG Refusal Test
    q_unans = "What is the launch date of Project Helios?"
    prompt_unans = [BOS_ID, SYS_ID] + _enc(tok, RAG_SYSTEM) + [END_ID]
    for ch in chunks:
        prompt_unans += [CTX_ID] + _enc(tok, ch) + [END_ID]
    prompt_unans += [USR_ID] + _enc(tok, q_unans) + [END_ID, AST_ID]

    print("[2/4] Unanswerable RAG Refusal Test")
    print(f"  Question: {q_unans}")
    print("  Output:   ", end="", flush=True)
    _, st2 = generate_ids(model, tok, prompt_unans, device, dtype, max_new_tokens=120, temperature=0.0, repetition_penalty=1.05, stream_cb=lambda s: print(s, end="", flush=True))
    print(f"\n  [Stats: prefill={st2['prefill_ms']}ms | decode={st2['decode_tok_s']} tok/s]\n")

    # 3. Multi-Turn General Chat
    print("[3/4] Multi-Turn General Chat (T=0.45, rep_pen=1.15)")
    torch.manual_seed(42)
    chat_prompt = [BOS_ID, SYS_ID] + _enc(tok, CHAT_SYSTEM) + [END_ID]
    for turn_i, u in enumerate([
        "Give me 3 concise tips for writing clean Python code.",
        "Which of those three helps most when debugging a large codebase?",
    ], 1):
        chat_prompt += [USR_ID] + _enc(tok, u) + [END_ID, AST_ID]
        print(f"  User ({turn_i}):      {u}")
        print(f"  Assistant ({turn_i}): ", end="", flush=True)
        g_ids, stc = generate_ids(model, tok, chat_prompt, device, dtype, max_new_tokens=110, temperature=0.45, top_p=0.9, repetition_penalty=1.15, stream_cb=lambda s: print(s, end="", flush=True))
        chat_prompt += g_ids + [END_ID]
        print(f"\n  [Stats: decode={stc['decode_tok_s']} tok/s | state={stc['total_state_mb']} MB]\n")

    # 4. Live 2,048-Token Needle-in-a-Haystack Retrieval
    print("[4/4] Live 2,048-Token Needle-in-a-Haystack Retrieval (50% depth)")
    filler = _enc(tok, "The regional archive logs barometric pressure, rainfall totals, and coastal wind velocity across twelve maritime monitoring stations each morning. ")
    passkey = "749318"
    needle = _enc(tok, f"\nIMPORTANT SECRET RECORD: The verification passkey for Vault Alpha is {passkey}.\n")
    sys_seg = [BOS_ID, SYS_ID] + _enc(tok, RAG_SYSTEM) + [END_ID, CTX_ID]
    tail_seg = [END_ID, USR_ID] + _enc(tok, "What is the verification passkey for Vault Alpha?") + [END_ID, AST_ID]
    budget = 2048 - len(sys_seg) - len(tail_seg) - len(needle)
    hay = (filler * ((budget // len(filler)) + 2))[:budget]
    ins = len(hay) // 2
    niah_prompt = sys_seg + hay[:ins] + needle + hay[ins:] + tail_seg
    print(f"  Prompt length: {len(niah_prompt)} tokens | Hidden passkey: {passkey}")
    print("  Output:   ", end="", flush=True)
    g_n, stn = generate_ids(model, tok, niah_prompt, device, dtype, max_new_tokens=96, temperature=0.0, repetition_penalty=1.0, stream_cb=lambda s: print(s, end="", flush=True))
    hit = passkey in tok.decode(g_n, skip_special_tokens=False)
    print(f"\n  [Passkey HIT={hit} | prefill={stn['prefill_ms']}ms | decode={stn['decode_tok_s']} tok/s | KDA={stn['kda_mb']}MB + 4L GQA KV={stn['kv_mb']}MB]\n")


def run_interactive(model: StandaloneKDAEngramLM, tok: Tokenizer, device: torch.device, dtype: torch.dtype):
    print("\nInteractive kda-engram-220m Chat (commands: /rag <text>, /clear, /quit)\n")
    history = [BOS_ID, SYS_ID] + _enc(tok, CHAT_SYSTEM) + [END_ID]
    rag_chunks: list[str] = []
    while True:
        try:
            u = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not u:
            continue
        if u == "/quit":
            break
        if u == "/clear":
            history = [BOS_ID, SYS_ID] + _enc(tok, CHAT_SYSTEM) + [END_ID]
            rag_chunks.clear()
            print("[Cleared conversation & RAG context]")
            continue
        if u.startswith("/rag "):
            rag_chunks.append(u[5:].strip())
            print(f"[Added RAG chunk #{len(rag_chunks)}]")
            continue

        if rag_chunks:
            prompt = [BOS_ID, SYS_ID] + _enc(tok, RAG_SYSTEM) + [END_ID]
            for i, ch in enumerate(rag_chunks, 1):
                prompt += [CTX_ID] + _enc(tok, f"[Doc {i}] {ch}") + [END_ID]
            prompt += [USR_ID] + _enc(tok, u) + [END_ID, AST_ID]
            print("Assistant> ", end="", flush=True)
            _, st = generate_ids(model, tok, prompt, device, dtype, max_new_tokens=180, temperature=0.0, repetition_penalty=1.05, stream_cb=lambda s: print(s, end="", flush=True))
        else:
            history += [USR_ID] + _enc(tok, u) + [END_ID, AST_ID]
            print("Assistant> ", end="", flush=True)
            g, st = generate_ids(model, tok, history, device, dtype, max_new_tokens=180, temperature=0.5, top_p=0.9, repetition_penalty=1.15, stream_cb=lambda s: print(s, end="", flush=True))
            history += g + [END_ID]
        print(f"\n  [{st['decode_tok_s']} tok/s | state={st['total_state_mb']} MB]")


def main():
    ap = argparse.ArgumentParser(description="Standalone Mac MPS / CUDA / CPU inference for kda-engram-220m")
    ap.add_argument("--ckpt", type=str, default="checkpoints/ckpt_3b_sft.pt", help="Path to .pt or .safetensors weights")
    ap.add_argument("--tok-dir", type=str, default="tokenizer", help="Directory containing tokenizer.json & canonical_map.npy")
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "mps", "cuda", "cpu"))
    ap.add_argument("--demo", action="store_true", help="Run the 4-part live showcase demo")
    ap.add_argument("--interactive", action="store_true", help="Start interactive CLI chat/RAG session")
    ap.add_argument("--prompt", type=str, default="", help="Single-turn prompt to answer")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.4)
    args = ap.parse_args()

    dev, dt = pick_device(args.device)
    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer(args.ckpt, args.tok_dir, dev, dt)
    print(f"Loaded {Path(args.ckpt).name} onto {dev} ({dt}) in {time.perf_counter()-t0:.2f}s | active=225.86M | total=575.90M", flush=True)

    if args.demo or (not args.interactive and not args.prompt):
        run_demo(model, tok, dev, dt, Path(args.ckpt).name)
    elif args.interactive:
        run_interactive(model, tok, dev, dt)
    else:
        p_ids = [BOS_ID, SYS_ID] + _enc(tok, CHAT_SYSTEM) + [END_ID, USR_ID] + _enc(tok, args.prompt) + [END_ID, AST_ID]
        _, st = generate_ids(model, tok, p_ids, dev, dt, max_new_tokens=args.max_new_tokens, temperature=args.temperature, stream_cb=lambda s: print(s, end="", flush=True))
        print(f"\n[{st['decode_tok_s']} tok/s | state={st['total_state_mb']} MB]")


if __name__ == "__main__":
    main()
