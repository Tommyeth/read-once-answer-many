"""Cross-checkpoint KV handoff utilities (plan: docs/KV_ADVANTAGE_EXPERIMENT.md, stage H0).

A model A fills its context window; its KV cache is exported and handed to a
model B with the same attention geometry (layers, KV heads, head_dim) but
possibly different weights and RoPE base.  This module covers the parts that
are exact: shape checks, export/import of a DynamicCache, and re-rotating
cached keys from A's RoPE frequencies to B's.  It does not correct for the
weight difference between A and B (that is K2/K3 in the plan).

Cached keys in Qwen3-style attention are stored after QK-norm and RoPE, so for
a token at position p the per-frequency 2D rotation by p * inv_freq_A can be
replaced exactly by p * inv_freq_B (rotations compose): we rotate by
p * (inv_freq_B - inv_freq_A).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class KVGeometry:
    num_layers: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    rope_type: str
    max_position_embeddings: int


def _rope_parameters(config) -> dict:
    params = getattr(config, "rope_parameters", None)
    if params is None:
        params = getattr(config, "rope_scaling", None) or {}
        params = dict(params)
        if getattr(config, "rope_theta", None) is not None:
            params.setdefault("rope_theta", config.rope_theta)
    params = dict(params)
    params.setdefault("rope_type", params.get("type", "default"))
    if params.get("rope_theta") is None:
        raise ValueError("config has no rope_theta")
    return params


def geometry(config) -> KVGeometry:
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    rope = _rope_parameters(config)
    return KVGeometry(
        num_layers=int(config.num_hidden_layers),
        num_kv_heads=int(config.num_key_value_heads),
        head_dim=int(head_dim),
        rope_theta=float(rope["rope_theta"]),
        rope_type=str(rope["rope_type"]),
        max_position_embeddings=int(config.max_position_embeddings),
    )


def check_compatible(src_config, dst_config) -> tuple[KVGeometry, KVGeometry]:
    """Raise if a KV cache from src cannot be placed into dst without a learned map."""
    src, dst = geometry(src_config), geometry(dst_config)
    for field in ("num_layers", "num_kv_heads", "head_dim"):
        if getattr(src, field) != getattr(dst, field):
            raise ValueError(f"KV geometry mismatch on {field}: {getattr(src, field)} vs {getattr(dst, field)}")
    for g, name in ((src, "source"), (dst, "destination")):
        if g.rope_type != "default":
            raise NotImplementedError(f"{name} rope_type={g.rope_type!r}; only default RoPE is handled")
    return src, dst


def inv_freq(rope_theta: float, head_dim: int, device=None) -> torch.Tensor:
    """Default RoPE inverse frequencies, matching transformers' compute_default_rope_parameters."""
    exponent = torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).to(torch.float64) / head_dim
    return 1.0 / (float(rope_theta) ** exponent)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def rerotate_keys(
    keys: torch.Tensor,
    src_theta: float,
    dst_theta: float,
    position_offset: int = 0,
) -> torch.Tensor:
    """Re-rotate cached keys [batch, kv_heads, seq, head_dim] from src RoPE base to dst RoPE base.

    Positions are assumed contiguous, starting at position_offset. The rotation is
    computed in float64 and the result cast back to the input dtype.
    """
    if keys.dim() != 4:
        raise ValueError(f"expected [batch, kv_heads, seq, head_dim], got {tuple(keys.shape)}")
    if src_theta == dst_theta:
        return keys.clone()
    head_dim, seq = keys.shape[-1], keys.shape[-2]
    device = keys.device
    work_dtype = torch.float32 if device.type == "mps" else torch.float64
    positions = torch.arange(position_offset, position_offset + seq, device=device, dtype=torch.float64)
    delta = inv_freq(dst_theta, head_dim, device) - inv_freq(src_theta, head_dim, device)
    angles = torch.outer(positions, delta)  # [seq, head_dim/2]
    angles = torch.cat((angles, angles), dim=-1)
    cos = angles.cos().to(work_dtype)[None, None]
    sin = angles.sin().to(work_dtype)[None, None]
    k = keys.to(work_dtype)
    return (k * cos + _rotate_half(k) * sin).to(keys.dtype)


def rotate_keys(keys: torch.Tensor, theta: float, sign: int = 1, position_offset: int = 0) -> torch.Tensor:
    """Apply (sign=+1) or remove (sign=-1) default RoPE with base `theta` on [batch, heads, seq, head_dim] keys."""
    head_dim, seq = keys.shape[-1], keys.shape[-2]
    device = keys.device
    work_dtype = torch.float32 if device.type == "mps" else torch.float64
    positions = torch.arange(position_offset, position_offset + seq, device=device, dtype=torch.float64)
    angles = torch.outer(positions, inv_freq(theta, head_dim, device)) * sign
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos().to(work_dtype)[None, None], angles.sin().to(work_dtype)[None, None]
    k = keys.to(work_dtype)
    return (k * cos + _rotate_half(k) * sin).to(keys.dtype)


def export_cache(cache, device="cpu") -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Copy a DynamicCache into a plain list of (keys, values) per layer."""
    layers = getattr(cache, "layers", None)
    if layers is None:
        raise TypeError("expected a transformers DynamicCache with .layers")
    out = []
    for layer in layers:
        if layer.keys is None:
            raise ValueError("cache layer is not initialized")
        out.append((layer.keys.detach().to(device).clone(), layer.values.detach().to(device).clone()))
    return out


def import_cache(layers: list[tuple[torch.Tensor, torch.Tensor]], device=None, dtype=None):
    """Build a DynamicCache from per-layer (keys, values)."""
    from transformers import DynamicCache

    data = []
    for k, v in layers:
        data.append((k.to(device=device or k.device, dtype=dtype or k.dtype),
                     v.to(device=device or v.device, dtype=dtype or v.dtype)))
    return DynamicCache(ddp_cache_data=data)


def handoff(layers, src_config, dst_config, rerotate: bool = True, position_offset: int = 0):
    """K0 (rerotate=False) or K1 (rerotate=True) handoff of exported layers from src to dst."""
    src, dst = check_compatible(src_config, dst_config)
    if len(layers) != dst.num_layers:
        raise ValueError(f"cache has {len(layers)} layers, destination expects {dst.num_layers}")
    if not rerotate:
        return [(k.clone(), v.clone()) for k, v in layers]
    return [(rerotate_keys(k, src.rope_theta, dst.rope_theta, position_offset), v.clone()) for k, v in layers]


def cache_nbytes(layers) -> int:
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in layers)
