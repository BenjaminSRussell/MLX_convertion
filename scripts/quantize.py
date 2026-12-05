#!/usr/bin/env python3
"""In-memory MLX quantization hook used by ``convert.py``.

The file-level tooling (group-wise affine int4/int8 quantization of weight archives, optimize,
artifact metadata, quality gates, run registry, publish/upload) now lives in the Rust crate
``mlxconv`` (see README):

    mlxconv quantize IN.npz OUT.npz --bits 8 [--group-size 64] [--min-cosine 0.99]

What remains here must call ``mlx.nn.quantize`` on a live MLX module, which needs the MLX runtime.
"""
from __future__ import annotations

from typing import Any, Mapping

SUPPORTED_BITS = (4, 8)


def _bits_from(config: Any) -> int:
    bits = config.get("bits", 8) if isinstance(config, Mapping) else config
    bits = int(bits)
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"unsupported bits={bits}; expected one of {SUPPORTED_BITS}")
    return bits


def quantize_model(model, bits):
    """Quantize an in-memory model.

    MLX ``nn.Module``: delegates to ``mlx.nn.quantize`` (in place).
    Anything else (e.g. a torch model before MLX conversion) is returned unchanged; quantize the
    converted .npz weights with ``mlxconv quantize``.
    """
    nbits = _bits_from(bits)
    try:
        import mlx.nn as nn  # type: ignore
    except ImportError:
        nn = None
    if nn is not None and isinstance(model, nn.Module):
        nn.quantize(model, bits=nbits)
        return model
    print(f"[quantize] model type {type(model).__name__} is not an MLX module; "
          f"apply {nbits}-bit quantization to converted weights via `mlxconv quantize`")
    return model
