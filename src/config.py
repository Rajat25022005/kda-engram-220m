"""Locked architecture & training configs for A100 PyTorch 220M Active / 570M Total KDA (3:1) + DeepSeek Engram."""

from __future__ import annotations

from dataclasses import dataclass


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def next_distinct_primes(starts: tuple[int, ...]) -> tuple[int, ...]:
    used: set[int] = set()
    out: list[int] = []
    for s in starts:
        c = max(2, int(s))
        if c % 2 == 0 and c > 2:
            c += 1
        while not _is_prime(c) or c in used:
            c += 2 if c > 2 else 1
        used.add(c)
        out.append(c)
    return tuple(out)


# 16 distinct primes across Layer 2 (4x 2-gram + 4x 3-gram) and Layer 9 (4x 2-gram + 4x 3-gram).
# With engram_head_dim = 64 -> engram_dim = 512:
#   8x 2-gram tables (~270,000 rows each) + 8x 3-gram tables (~413,590 rows each)
#   Total rows = ~5,468,750 * 64 = ~350,000,000 Engram table parameters.
ENGRAM_LAYER2_PRIMES: tuple[int, ...] = next_distinct_primes(
    (269987, 270001, 270029, 270059, 413521, 413543, 413569, 413591)
)
ENGRAM_LAYER9_PRIMES: tuple[int, ...] = next_distinct_primes(
    (270071, 270097, 270121, 270143, 413617, 413639, 413663, 413687)
)


@dataclass(frozen=True)
class ModelConfig:
    arch_type: str = "kda_engram"  # "kda_engram" or "vanilla_gqa"
    vocab_size: int = 32768
    max_seq_len: int = 16384

    # Backbone (~225M active)
    n_layers: int = 16
    d_model: int = 1024
    ffn_hidden: int = 2560
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True

    # Attention / KDA head geometry (16 heads * 64 = 1024; 4:1 GQA on global full-attention layers)
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 64

    # 3:1 Kimi Linear hybrid layout (0-indexed: global GQA at 3, 7, 11, 15 -> 1-indexed 4, 8, 12, 16)
    attn_layers: tuple[int, ...] = (3, 7, 11, 15)

    # KDA settings (fla.layers.kda.KimiDeltaAttention with M=16 TensorCore safe_gate)
    kda_conv_size: int = 4
    kda_safe_gate: bool = True
    kda_lower_bound: float = -5.0

    # Global attention (NoPE on KDA hybrid; RoPE on vanilla baseline)
    use_rope_on_global_attn: bool = False
    rope_theta: float = 500000.0

    # DeepSeek Engram placement (0-indexed: layers 1 and 8 -> 1-indexed Layer 2 and Layer 9)
    engram_layers: tuple[int, ...] = (1, 8)
    engram_n_2gram_heads: int = 4
    engram_n_3gram_heads: int = 4
    engram_head_dim: int = 64
    engram_conv_kernel: int = 4
    engram_value_init_std: float = 0.02  # Standard value proj init paired with zero-init depthwise Conv1d
    engram_layer_primes: tuple[tuple[int, ...], ...] = (
        ENGRAM_LAYER2_PRIMES,
        ENGRAM_LAYER9_PRIMES,
    )

    # Selective activation checkpointing (enabled for 8K & 16K stages)
    ckpt_ffn: bool = False
    ckpt_attn: bool = False

    @property
    def is_kda_layer(self) -> tuple[bool, ...]:
        if self.arch_type == "vanilla_gqa":
            return tuple(False for _ in range(self.n_layers))
        attn_set = set(self.attn_layers)
        return tuple(i not in attn_set for i in range(self.n_layers))


def make_baseline_config(**overrides) -> ModelConfig:
    """Matched vanilla 16-layer GQA (RoPE, FlashAttention-2 varlen) ~220M active baseline."""
    defaults = dict(
        arch_type="vanilla_gqa",
        n_layers=16,
        d_model=1024,
        ffn_hidden=2560,
        n_heads=16,
        n_kv_heads=16,  # Matches ~226M active params closely against KDA-3:1 active params
        head_dim=64,
        attn_layers=tuple(range(16)),
        use_rope_on_global_attn=True,
        engram_layers=(),
        engram_layer_primes=(),
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)
