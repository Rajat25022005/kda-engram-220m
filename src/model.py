"""220M Active / 570M Total KDA (3:1) + DeepSeek Engram Language Model (A100 High-Throughput PyTorch).

Optimizations verified on NVIDIA A100-SXM4-40GB:
- FusedKDALayer: single fused QKV+f_a+b+g_a GEMM + compiled zero-bleed varlen Conv1d(3072)+SiLU +
  official fla.ops.kda.chunk_kda (safe_gate=True M=16 TensorCore, cu_seqlens) + FusedRMSNormGated.
- GlobalGQAAttention: NoPE (or RoPE for baseline), QK-RMSNorm, native PyTorch FA2 varlen_attn (enable_gqa=True).
- DeepSeek Engram at Layer 2 & Layer 9 (compiled SplitMix32 + fused gather + zero-bleed Conv1d).
- LigerSwiGLUMLP (Triton fused SiLU*up -> 25% faster + halves FFN activation VRAM!).
- LigerFusedLinearCrossEntropyLoss (zero [T, 32768] FP32 logit materialization).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from fla.modules import FusedRMSNormGated
from fla.ops.kda import chunk_kda
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss, LigerSwiGLUMLP
from torch.nn.attention.varlen import varlen_attn
from torch.utils.checkpoint import checkpoint

from config import ModelConfig
from engram import EngramModule, rms_norm, varlen_causal_depthwise_conv1d


def _norm_kda_pre_fn(
    h: torch.Tensor,
    norm_w: torch.Tensor,
    w_in: torch.Tensor,
    conv_w: torch.Tensor,
    w_fb: torch.Tensor,
    w_gb: torch.Tensor,
    b_gb: torch.Tensor,
    doc_ids: torch.Tensor,
    d: int,
    hd: int,
    nh: int,
    eps: float,
):
    x = F.rms_norm(h, (d,), norm_w.to(h.dtype), eps)
    proj = F.linear(x, w_in.to(x.dtype))
    qkv_raw, f_a, beta, g_a = torch.split(proj, [3 * d, hd, nh, hd], dim=-1)
    qkv = F.silu(varlen_causal_depthwise_conv1d(qkv_raw, conv_w, doc_ids))
    q, k, v = torch.split(qkv, [d, d, d], dim=-1)
    g = F.linear(f_a, w_fb.to(x.dtype))
    o_gate = F.linear(g_a, w_gb.to(x.dtype), b_gb.to(x.dtype))
    return q, k, v, g, beta, o_gate


_compiled_norm_kda_pre = None


def get_norm_kda_pre_fn(use_compile: bool):
    global _compiled_norm_kda_pre
    if not use_compile:
        return _norm_kda_pre_fn
    if _compiled_norm_kda_pre is None:
        _compiled_norm_kda_pre = torch.compile(_norm_kda_pre_fn)
    return _compiled_norm_kda_pre


def cu_seqlens_to_doc_ids_and_pos(cu_seqlens: torch.Tensor, total_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert 1D cu_seqlens [0, l1, l1+l2, ..., T] into per-token doc_ids (T,) and per-doc positions (T,)."""
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    n_docs = lengths.shape[0]
    doc_ids = torch.repeat_interleave(
        torch.arange(n_docs, device=cu_seqlens.device, dtype=torch.int32),
        lengths,
        output_size=total_tokens,
    )
    starts = torch.repeat_interleave(cu_seqlens[:-1], lengths, output_size=total_tokens)
    positions = torch.arange(total_tokens, device=cu_seqlens.device, dtype=torch.long) - starts
    return doc_ids, positions


def apply_rope_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    theta: float = 500000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """NeoX-style RoPE for 1D packed varlen q, k of shape (T, H, D) — used only by Vanilla GQA baseline."""
    head_dim = q.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32) / head_dim))
    freqs = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
    cos = torch.cos(freqs).unsqueeze(1)
    sin = torch.sin(freqs).unsqueeze(1)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)

    return _rot(q), _rot(k)


class _LigerMLPCfg:
    def __init__(self, d_model: int, ffn_hidden: int):
        self.hidden_size = d_model
        self.intermediate_size = ffn_hidden
        self.hidden_act = "silu"


def make_swiglu_ffn(d_model: int, ffn_hidden: int, n_layers: int) -> nn.Module:
    mlp = LigerSwiGLUMLP(_LigerMLPCfg(d_model, ffn_hidden))
    nn.init.normal_(mlp.gate_proj.weight, std=0.02)
    nn.init.normal_(mlp.up_proj.weight, std=0.02)
    nn.init.normal_(mlp.down_proj.weight, std=0.02 / math.sqrt(2.0 * n_layers))
    return mlp


class FusedKDAPre(nn.Module):
    """Compilable pre-recurrence frontend: fused QKV+f_a+b+g_a GEMM + single fused varlen Conv1d(3072)+SiLU."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int, conv_size: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        # Single fused input projection: Q(d), K(d), V(d), f_a(head_dim), beta(n_heads), g_a(head_dim)
        self.in_proj = nn.Linear(d_model, 3 * d_model + head_dim + n_heads + head_dim, bias=False)
        nn.init.normal_(self.in_proj.weight, std=0.02)

        # Single fused zero-bleed causal depthwise Conv1d over all 3*d_model QKV channels!
        conv_w = torch.zeros((conv_size, 3 * d_model), dtype=torch.float32)
        conv_w[0] = 1.0
        conv_w.add_(torch.randn_like(conv_w) * 0.02)
        self.qkv_conv = nn.Parameter(conv_w)
        self.qkv_conv._no_weight_decay = True

        self.f_b_proj = nn.Linear(head_dim, d_model, bias=False)
        self.g_b_proj = nn.Linear(head_dim, d_model, bias=True)
        nn.init.normal_(self.f_b_proj.weight, std=0.02)
        nn.init.normal_(self.g_b_proj.weight, std=0.02)
        nn.init.zeros_(self.g_b_proj.bias)

    def forward(self, h: torch.Tensor, norm_w: torch.Tensor, doc_ids: torch.Tensor, eps: float):
        fn = get_norm_kda_pre_fn(getattr(self, "_use_compile", False))
        return fn(
            h, norm_w, self.in_proj.weight, self.qkv_conv,
            self.f_b_proj.weight, self.g_b_proj.weight, self.g_b_proj.bias,
            doc_ids, self.d_model, self.head_dim, self.n_heads, eps,
        )


class FusedKDALayer(nn.Module):
    """High-throughput Kimi Delta Attention wrapping fla.ops.kda.chunk_kda + FusedRMSNormGated."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        conv_size: int = 4,
        safe_gate: bool = True,
        lower_bound: float = -5.0,
        rms_norm_eps: float = 1e-6,
        n_layers: int = 16,
    ):
        super().__init__()
        assert n_heads * head_dim == d_model
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.safe_gate = safe_gate
        self.lower_bound = lower_bound

        self.pre = FusedKDAPre(d_model, n_heads, head_dim, conv_size)

        if safe_gate:
            self.A_log = nn.Parameter(torch.zeros(n_heads, dtype=torch.float32))
        else:
            self.A_log = nn.Parameter(torch.log(torch.empty(n_heads, dtype=torch.float32).uniform_(1.0, 16.0)))
        self.A_log._no_weight_decay = True

        dt = torch.exp(
            torch.rand(d_model, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        self.o_norm = FusedRMSNormGated(head_dim, activation="sigmoid", eps=rms_norm_eps)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.o_proj.weight, std=0.02 / math.sqrt(2.0 * n_layers))

    def forward(
        self,
        h: torch.Tensor,
        norm_w: torch.Tensor,
        doc_ids: torch.Tensor,
        cu_seqlens_i64: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        t_len = h.shape[0]
        q, k, v, g, beta, o_gate = self.pre(h, norm_w, doc_ids, eps)

        q = q.view(1, t_len, self.n_heads, self.head_dim)
        k = k.view(1, t_len, self.n_heads, self.head_dim)
        v = v.view(1, t_len, self.n_heads, self.head_dim)
        g = g.view(1, t_len, self.n_heads, self.head_dim)
        beta = beta.view(1, t_len, self.n_heads)

        o, _ = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=self.safe_gate,
            lower_bound=self.lower_bound,
            state_v_first=True,
            cu_seqlens=cu_seqlens_i64,
        )
        o = self.o_norm(o, o_gate.view(1, t_len, self.n_heads, self.head_dim))
        return self.o_proj(o.reshape(t_len, self.d_model))


class GlobalGQAPre(nn.Module):
    """Compilable QKV projection + QK-RMSNorm + optional RoPE frontend for Global GQA."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, use_rope: bool, rope_theta: float, eps: float):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.use_rope = use_rope
        self.rope_theta = rope_theta
        self.eps = eps

        kv_dim = n_kv_heads * head_dim
        self.qkv_proj = nn.Linear(d_model, d_model + 2 * kv_dim, bias=False)
        nn.init.normal_(self.qkv_proj.weight, std=0.02)

        self.q_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.float32))
        self.k_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.float32))
        self.q_norm._no_weight_decay = True
        self.k_norm._no_weight_decay = True

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None):
        t_len = x.shape[0]
        kv_dim = self.n_kv_heads * self.head_dim
        q, k, v = torch.split(self.qkv_proj(x), [self.d_model, kv_dim, kv_dim], dim=-1)
        q = rms_norm(q.view(t_len, self.n_heads, self.head_dim), self.q_norm, self.eps)
        k = rms_norm(k.view(t_len, self.n_kv_heads, self.head_dim), self.k_norm, self.eps)
        v = v.view(t_len, self.n_kv_heads, self.head_dim)
        if self.use_rope:
            assert positions is not None
            q, k = apply_rope_varlen(q, k, positions, theta=self.rope_theta)
        return q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)


class GlobalGQAAttention(nn.Module):
    """Global GQA (NoPE for KDA hybrid; optional RoPE for baseline) with QK-RMSNorm & FA2 varlen_attn."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        use_rope: bool = False,
        rope_theta: float = 500000.0,
        rms_norm_eps: float = 1e-6,
        n_layers: int = 16,
    ):
        super().__init__()
        assert n_heads * head_dim == d_model
        assert n_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim

        self.pre = GlobalGQAPre(d_model, n_heads, n_kv_heads, head_dim, use_rope, rope_theta, rms_norm_eps)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.o_proj.weight, std=0.02 / math.sqrt(2.0 * n_layers))

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens_i32: torch.Tensor,
        max_seqlen: int,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_len = x.shape[0]
        q, k, v = self.pre(x, positions)
        out = varlen_attn(
            q, k, v,
            cu_seqlens_i32, cu_seqlens_i32,
            max_seqlen, max_seqlen,
            window_size=(-1, 0),
            enable_gqa=(self.n_kv_heads != self.n_heads),
        )
        return self.o_proj(out.reshape(t_len, self.d_model))


class HybridBlock(nn.Module):
    """Single decoder layer: optional Engram -> (KDA or Global NoPE GQA) -> LigerSwiGLUMLP."""

    def __init__(self, cfg: ModelConfig, layer_idx: int, engram_primes: tuple[int, ...] | None):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_kda = cfg.is_kda_layer[layer_idx]
        self.rms_norm_eps = cfg.rms_norm_eps
        self.ckpt_ffn = cfg.ckpt_ffn
        self.ckpt_attn = cfg.ckpt_attn

        if engram_primes is not None:
            self.engram = EngramModule(
                d_model=cfg.d_model,
                primes=engram_primes,
                n_2gram_heads=cfg.engram_n_2gram_heads,
                n_3gram_heads=cfg.engram_n_3gram_heads,
                head_dim=cfg.engram_head_dim,
                conv_kernel=cfg.engram_conv_kernel,
                rms_norm_eps=cfg.rms_norm_eps,
                value_init_std=cfg.engram_value_init_std,
                layer_idx=layer_idx,
            )
        else:
            self.engram = None

        self.attn_norm = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
        self.attn_norm._no_weight_decay = True

        if self.is_kda:
            self.mixer = FusedKDALayer(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                head_dim=cfg.head_dim,
                conv_size=cfg.kda_conv_size,
                safe_gate=cfg.kda_safe_gate,
                lower_bound=cfg.kda_lower_bound,
                rms_norm_eps=cfg.rms_norm_eps,
                n_layers=cfg.n_layers,
            )
        else:
            self.mixer = GlobalGQAAttention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                head_dim=cfg.head_dim,
                use_rope=cfg.use_rope_on_global_attn,
                rope_theta=cfg.rope_theta,
                rms_norm_eps=cfg.rms_norm_eps,
                n_layers=cfg.n_layers,
            )

        self.ffn_norm = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
        self.ffn_norm._no_weight_decay = True
        self.ffn = make_swiglu_ffn(cfg.d_model, cfg.ffn_hidden, cfg.n_layers)

    def _run_attn_branch(
        self,
        h: torch.Tensor,
        doc_ids: torch.Tensor,
        cu_seqlens_i64: torch.Tensor,
        cu_seqlens_i32: torch.Tensor,
        max_seqlen: int,
        positions: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.is_kda:
            return self.mixer(h, self.attn_norm, doc_ids, cu_seqlens_i64, self.rms_norm_eps)
        x_norm = rms_norm(h, self.attn_norm, self.rms_norm_eps)
        return self.mixer(x_norm, cu_seqlens_i32, max_seqlen, positions)

    def _run_ffn_branch(self, h: torch.Tensor) -> torch.Tensor:
        return self.ffn(rms_norm(h, self.ffn_norm, self.rms_norm_eps))

    def forward(
        self,
        h: torch.Tensor,
        canonical_ids: torch.Tensor,
        doc_ids: torch.Tensor,
        cu_seqlens_i64: torch.Tensor,
        cu_seqlens_i32: torch.Tensor,
        max_seqlen: int,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.engram is not None:
            h = h + self.engram(h, canonical_ids, doc_ids)

        if self.ckpt_attn and (not self.is_kda) and self.training:
            h = h + checkpoint(
                self._run_attn_branch, h, doc_ids, cu_seqlens_i64, cu_seqlens_i32, max_seqlen, positions,
                use_reentrant=False,
            )
        else:
            h = h + self._run_attn_branch(h, doc_ids, cu_seqlens_i64, cu_seqlens_i32, max_seqlen, positions)

        if self.ckpt_ffn and self.training:
            h = h + checkpoint(self._run_ffn_branch, h, use_reentrant=False)
        else:
            h = h + self._run_ffn_branch(h)

        return h


class KDAEngramLM(nn.Module):
    """220M Active / 570M Total KDA (3:1) + DeepSeek Engram Language Model (and Vanilla GQA baseline)."""

    def __init__(self, cfg: ModelConfig, canonical_map: torch.Tensor | None = None):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

        if canonical_map is None:
            raw = torch.arange(cfg.vocab_size, dtype=torch.int32)
            canonical_map = torch.where(raw < 10, raw, 10 + ((raw - 10) % int(cfg.vocab_size * 0.75)))
        self.register_buffer("canonical_map", canonical_map.to(torch.int32), persistent=True)

        engram_map = {
            layer_idx: cfg.engram_layer_primes[i]
            for i, layer_idx in enumerate(cfg.engram_layers)
        }
        self.layers = nn.ModuleList([
            HybridBlock(cfg, i, engram_map.get(i))
            for i in range(cfg.n_layers)
        ])
        self.final_norm = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
        self.final_norm._no_weight_decay = True

        self.liger_ce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)

    def compile_hot_submodules(self):
        """Enable shared once-compiled Triton kernels for KDA varlen Conv1d+SiLU and Engram gate+Conv1d."""
        for layer in self.layers:
            if layer.engram is not None:
                layer.engram._use_compile = True
            if layer.is_kda:
                layer.mixer.pre._use_compile = True

    def set_grad_checkpointing(self, ckpt_ffn: bool, ckpt_attn: bool):
        for layer in self.layers:
            layer.ckpt_ffn = ckpt_ffn
            layer.ckpt_attn = ckpt_attn

    def freeze_engram_tables_bf16(self):
        """Phase 3 L4 Post-Training Rule: freeze 350M Engram tables in BF16 (~0.70 GB VRAM, 0 opt state)."""
        for p in self.parameters():
            if getattr(p, "_is_engram_table", False):
                p.requires_grad_(False)
                p.data = p.data.to(torch.bfloat16)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        t_len = input_ids.shape[0]
        cu_i64 = cu_seqlens.to(torch.long)
        cu_i32 = cu_seqlens.to(torch.int32)
        doc_ids, positions = cu_seqlens_to_doc_ids_and_pos(cu_i64, t_len)
        pos_arg = positions if self.cfg.use_rope_on_global_attn else None

        h = self.embed(input_ids)
        if torch.is_autocast_enabled("cuda"):
            h = h.to(torch.get_autocast_dtype("cuda"))
        canonical_ids = self.canonical_map[input_ids]

        for layer in self.layers:
            h = layer(h, canonical_ids, doc_ids, cu_i64, cu_i32, max_seqlen, pos_arg)

        return rms_norm(h, self.final_norm, self.cfg.rms_norm_eps)

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        h = self.forward_hidden(input_ids, cu_seqlens, max_seqlen)
        return F.linear(h, self.embed.weight.to(h.dtype))

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        h = self.forward_hidden(input_ids, cu_seqlens, max_seqlen)
        return self.liger_ce(self.embed.weight.to(h.dtype), h, target_ids)


def count_parameters(model: KDAEngramLM) -> dict[str, int]:
    engram_params = 0
    active_params = 0
    for p in model.parameters():
        if getattr(p, "_is_engram_table", False):
            engram_params += p.numel()
        else:
            active_params += p.numel()
    return {
        "active_params": active_params,
        "engram_table_params": engram_params,
        "total_params": active_params + engram_params,
    }


def build_optimizer(
    model: KDAEngramLM,
    backbone_lr: float = 6e-4,
    engram_lr_mult: float = 5.0,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    decay_params, no_decay_params, engram_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if getattr(p, "_is_engram_table", False):
            engram_params.append(p)
        elif (
            p.ndim < 2
            or getattr(p, "_no_weight_decay", False)
            or any(tag in name for tag in ("norm", "bias", "conv", "A_log", "dt_bias"))
        ):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups = [
        {"name": "backbone_decay", "params": decay_params, "lr": backbone_lr, "weight_decay": weight_decay},
        {"name": "backbone_no_decay", "params": no_decay_params, "lr": backbone_lr, "weight_decay": 0.0},
    ]
    if engram_params:
        groups.append({
            "name": "engram_tables",
            "params": engram_params,
            "lr": backbone_lr * engram_lr_mult,
            "weight_decay": 0.0,
        })

    return torch.optim.AdamW(groups, betas=betas, eps=eps, fused=True)
