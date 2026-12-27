"""DeepSeek Engram conditional N-gram hash memory module (PyTorch A100/L4).

Injected at Layer 2 and Layer 9 (0-indexed layers 1 and 8) immediately before Attention.
- Packs all 8 prime-sized tables per layer (4x 2-gram + 4x 3-gram) into ONE contiguous
  nn.Parameter (sum_primes, 64) for one fused CUDA gather.
- Strict doc_ids boundary masking on 2-grams, 3-grams, AND causal depthwise Conv1d (k=4)
  so cross-document bleed is identically 0.0 under cu_seqlens packing.
- Tags self.table._is_engram_table = True for optimizer separation (wd=0.0, lr=5x) and
  1-line BF16 freezing in Phase 3 L4 post-training.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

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


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight.to(x.dtype), eps)


def varlen_causal_depthwise_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    doc_ids: torch.Tensor,
) -> torch.Tensor:
    """Zero-bleed causal depthwise Conv1d for 1D packed varlen sequences.

    Args:
        x: (T, D)
        weight: (K, D) where index 0 is lag 0 (current token), index d is lag d
        doc_ids: (T,) int32/int64 document ID per token (negative for pad)
    """
    k_sz = weight.shape[0]
    w = weight.to(x.dtype)
    valid_self = (doc_ids >= 0).unsqueeze(-1).to(x.dtype)
    out = x * w[0] * valid_self
    for d in range(1, k_sz):
        x_shift = F.pad(x[:-d], (0, 0, d, 0))
        doc_shift = F.pad(doc_ids[:-d], (d, 0), value=-2)
        valid = ((doc_shift == doc_ids) & (doc_ids >= 0)).unsqueeze(-1).to(x.dtype)
        out = out + (x_shift * valid) * w[d]
    return out


def varlen_causal_depthwise_conv1d_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    doc_ids: torch.Tensor,
) -> torch.Tensor:
    return F.silu(varlen_causal_depthwise_conv1d(x, weight, doc_ids))


_compiled_conv_silu = None
_compiled_engram_tail = None


def get_conv_silu_fn(use_compile: bool):
    global _compiled_conv_silu
    if not use_compile:
        return varlen_causal_depthwise_conv1d_silu
    if _compiled_conv_silu is None:
        _compiled_conv_silu = torch.compile(varlen_causal_depthwise_conv1d_silu)
    return _compiled_conv_silu


def _engram_gate_and_conv(
    h: torch.Tensor,
    k_e: torch.Tensor,
    v_e: torch.Tensor,
    norm_h: torch.Tensor,
    norm_k: torch.Tensor,
    norm_v: torch.Tensor,
    conv_weight: torch.Tensor,
    doc_ids: torch.Tensor,
    eps: float,
    inv_sqrt_d: float,
) -> torch.Tensor:
    h_n = rms_norm(h, norm_h, eps).float()
    k_n = rms_norm(k_e, norm_k, eps).float()
    alpha = torch.sigmoid((h_n * k_n).sum(dim=-1, keepdim=True) * inv_sqrt_d).to(h.dtype)
    v_tilde = alpha * v_e
    v_conv = varlen_causal_depthwise_conv1d(rms_norm(v_tilde, norm_v, eps), conv_weight, doc_ids)
    return v_tilde + F.silu(v_conv)


def get_engram_tail_fn(use_compile: bool):
    global _compiled_engram_tail
    if not use_compile:
        return _engram_gate_and_conv
    if _compiled_engram_tail is None:
        _compiled_engram_tail = torch.compile(_engram_gate_and_conv)
    return _compiled_engram_tail


class EngramModule(nn.Module):
    """DeepSeek Engram conditional memory block for 1D packed varlen streams."""

    def __init__(
        self,
        d_model: int,
        primes: tuple[int, ...],
        n_2gram_heads: int = 4,
        n_3gram_heads: int = 4,
        head_dim: int = 64,
        conv_kernel: int = 4,
        rms_norm_eps: float = 1e-6,
        value_init_std: float = 0.01,
        layer_idx: int = 1,
    ):
        super().__init__()
        assert len(primes) == n_2gram_heads + n_3gram_heads
        self.d_model = d_model
        self.n_2gram_heads = n_2gram_heads
        self.n_3gram_heads = n_3gram_heads
        self.n_heads = n_2gram_heads + n_3gram_heads
        self.head_dim = head_dim
        self.engram_dim = self.n_heads * head_dim
        self.rms_norm_eps = rms_norm_eps

        offsets = []
        acc = 0
        for p in primes:
            offsets.append(acc)
            acc += p
        self.total_rows = acc

        # Single contiguous packed prime table (tagged for optimizer separation & Phase 3 freezing)
        table = torch.empty((self.total_rows, head_dim), dtype=torch.float32)
        nn.init.normal_(table, mean=0.0, std=0.02)
        self.table = nn.Parameter(table)
        self.table._is_engram_table = True
        self.table._no_weight_decay = True

        # Active projections, gates, norms, conv (part of standard backbone param group!)
        self.w_k = nn.Linear(self.engram_dim, d_model, bias=False)
        self.w_v = nn.Linear(self.engram_dim, d_model, bias=False)
        nn.init.normal_(self.w_k.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_v.weight, mean=0.0, std=value_init_std)

        self.norm_h = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.norm_k = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.norm_v = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.norm_h._no_weight_decay = True
        self.norm_k._no_weight_decay = True
        self.norm_v._no_weight_decay = True

        # Zero-init depthwise Conv1d (DeepSeek Engram): at step 0, SiLU(Conv1d(RMSNorm(v_tilde))) == 0
        # so residual starts cleanly via v_tilde without RMSNorm amplifying random conv noise.
        conv_w = torch.zeros((conv_kernel, d_model), dtype=torch.float32)
        self.conv_weight = nn.Parameter(conv_w)
        self.conv_weight._no_weight_decay = True

        salt = ((layer_idx + 1) * 0x9E3779B9) & 0xFFFFFFFF
        n2, n3 = n_2gram_heads, n_3gram_heads
        self.register_buffer("ma2", torch.tensor(_HASH_MULT_A[:n2], dtype=torch.int64), persistent=False)
        self.register_buffer("mb2", torch.tensor(_HASH_MULT_B[:n2], dtype=torch.int64), persistent=False)
        self.register_buffer("sd2", torch.tensor([s ^ salt for s in _HASH_SEEDS[:n2]], dtype=torch.int64), persistent=False)
        self.register_buffer("p2", torch.tensor(primes[:n2], dtype=torch.int64), persistent=False)
        self.register_buffer("off2", torch.tensor(offsets[:n2], dtype=torch.int64), persistent=False)

        self.register_buffer("ma3", torch.tensor(_HASH_MULT_A[n2:n2 + n3], dtype=torch.int64), persistent=False)
        self.register_buffer("mb3", torch.tensor(_HASH_MULT_B[n2:n2 + n3], dtype=torch.int64), persistent=False)
        self.register_buffer("mc3", torch.tensor(_HASH_MULT_C[n2:n2 + n3], dtype=torch.int64), persistent=False)
        self.register_buffer("sd3", torch.tensor([s ^ salt for s in _HASH_SEEDS[n2:n2 + n3]], dtype=torch.int64), persistent=False)
        self.register_buffer("p3", torch.tensor(primes[n2:n2 + n3], dtype=torch.int64), persistent=False)
        self.register_buffer("off3", torch.tensor(offsets[n2:n2 + n3], dtype=torch.int64), persistent=False)

    @torch.no_grad()
    def _compute_flat_indices_and_masks(
        self,
        canonical_ids: torch.Tensor,
        doc_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute packed table indices (T, H_e) and validity masks (T, H_e) with zero doc bleed."""
        mask32 = 0xFFFFFFFF
        c0 = canonical_ids.to(torch.int64)
        c1 = F.pad(c0[:-1], (1, 0), value=0)
        c2 = F.pad(c0[:-2], (2, 0), value=0)

        doc_m1 = F.pad(doc_ids[:-1], (1, 0), value=-2)
        doc_m2 = F.pad(doc_ids[:-2], (2, 0), value=-2)

        valid_self = (doc_ids >= 0) & (c0 > 0)
        valid_2g = valid_self & (doc_m1 == doc_ids) & (c1 > 0)
        valid_3g = valid_2g & (doc_m2 == doc_ids) & (c2 > 0)

        c0_e, c1_e, c2_e = c0.unsqueeze(-1), c1.unsqueeze(-1), c2.unsqueeze(-1)

        # 2-gram SplitMix32-style deterministic hash (all arithmetic masked to unsigned 32-bit)
        h2 = ((c0_e * self.ma2) ^ (c1_e * self.mb2) ^ self.sd2) & mask32
        h2 = ((h2 ^ (h2 >> 16)) * 0x45D9F3B) & mask32
        h2 = (h2 ^ (h2 >> 16)) & mask32
        idx2 = (h2 % self.p2) + self.off2

        # 3-gram hash
        h3 = ((c0_e * self.ma3) ^ (c1_e * self.mb3) ^ (c2_e * self.mc3) ^ self.sd3) & mask32
        h3 = ((h3 ^ (h3 >> 16)) * 0x45D9F3B) & mask32
        h3 = (h3 ^ (h3 >> 16)) & mask32
        idx3 = (h3 % self.p3) + self.off3

        flat_idx = torch.cat([idx2, idx3], dim=-1)  # (T, H_e)
        mask2 = valid_2g.unsqueeze(-1).expand_as(idx2)
        mask3 = valid_3g.unsqueeze(-1).expand_as(idx3)
        valid_mask = torch.cat([mask2, mask3], dim=-1)  # (T, H_e)
        return flat_idx, valid_mask

    def forward(
        self,
        h: torch.Tensor,
        canonical_ids: torch.Tensor,
        doc_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Engram residual delta for 1D packed hidden states h (T, d_model)."""
        t_len = h.shape[0]
        flat_idx, valid_mask = self._compute_flat_indices_and_masks(canonical_ids, doc_ids)

        # Single fused CUDA embedding gather -> (T, H_e, head_dim) -> (T, engram_dim)
        retrieved = F.embedding(flat_idx, self.table)  # keeps autograd into self.table cleanly
        retrieved = retrieved.to(h.dtype) * valid_mask.unsqueeze(-1).to(h.dtype)
        e_t = retrieved.reshape(t_len, self.engram_dim)

        # Context-aware scalar gate + zero-bleed causal depthwise Conv1d + SiLU (compiled ONCE across layers)
        k_e = self.w_k(e_t)
        v_e = self.w_v(e_t)
        tail_fn = get_engram_tail_fn(getattr(self, "_use_compile", False))
        return tail_fn(
            h, k_e, v_e,
            self.norm_h, self.norm_k, self.norm_v, self.conv_weight,
            doc_ids, self.rms_norm_eps, self.d_model ** -0.5,
        )
