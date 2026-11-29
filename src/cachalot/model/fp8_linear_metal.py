from __future__ import annotations

import os
from dataclasses import dataclass

import mlx.core as mx

from cachalot.model.fp8_act_mlx import (
    quantize_activation_fp8_mlx,
)
from cachalot.model.fp8_fused_metal import (
    fp8_gemv_decoded,
    quantize_activation_fp8_fused,
)
from cachalot.model.fp8_gemv_metal import (
    fp8_gemv_quantized,
)

FUSED_FP8 = os.environ.get("CACHALOT_FUSED_FP8", "1") != "0"

# CACHALOT_FP8_GEMV_F16ACT=1 (default off; lever F1, docs/RESEARCH-SWEEP-2026-11-29.md, HANDOFF 18.287) runs the one-row decode
# FP8 GEMV through `fp8_gemv_rows_metal` at R = 1: the same thread mapping and per-row arithmetic as the shipped
# `fp8_gemv_decoded`, with the decoded activation passed as fp16 (exact for every E4M3 value) and each weight decoded once.
# Bit-identical (tests/test_fp8_gemv_rows_metal.py, and on the 1017 model: ids and logits identical over 13 passes). CLOSED in
# 0.89.0: not faster on a real token (on - off +0.5 to +5.3 ms); streamed synthetic weights give only -1 to -9 % a launch. A
# module global so a benchmark can flip it between passes; the compiled MoE block keys its trace on it (moe_layer_metal).
F16ACT = os.environ.get("CACHALOT_FP8_GEMV_F16ACT", "0") == "1"


@dataclass(frozen=True)
class QuantizedActivation:
    values: mx.array
    scales: mx.array
    in_features: int
    decoded: mx.array | None = None  # fp32 E4M3 values for the vectorized GEMV


def quantize_fp8_activation(
    x: mx.array,
) -> QuantizedActivation:
    if x.ndim != 1:
        raise ValueError(
            f"Decode FP8 activation must be 1D, "
            f"got {x.shape}"
        )

    if FUSED_FP8:
        # One kernel instead of the ~8-op MLX chain; bit-identical bytes.
        values, scales, decoded = quantize_activation_fp8_fused(x)
    else:
        values, scales = (
            quantize_activation_fp8_mlx(x)
        )
        decoded = None

    return QuantizedActivation(
        values=values,
        scales=scales,
        in_features=x.size,
        decoded=decoded,
    )


def fp8_linear_quantized(
    x: QuantizedActivation,
    weight: mx.array,
    weight_scales: mx.array,
) -> mx.array:
    if weight.ndim != 2:
        raise ValueError(
            f"weight must be 2D, got {weight.shape}"
        )

    out_features, in_features = weight.shape

    if in_features != x.in_features:
        raise ValueError(
            f"weight expects {in_features} inputs, "
            f"quantized activation has {x.in_features}"
        )

    if x.decoded is not None and FUSED_FP8 and F16ACT:
        from cachalot.model.fp8_gemv_rows_metal import fp8_gemv_decoded_rows

        return fp8_gemv_decoded_rows(
            x.decoded.reshape(1, -1),
            x.scales.reshape(1, -1),
            weight,
            weight_scales,
        )[0].astype(mx.bfloat16)

    if x.decoded is not None and FUSED_FP8:
        return fp8_gemv_decoded(
            x.decoded,
            x.scales,
            weight,
            weight_scales,
        ).astype(mx.bfloat16)

    return fp8_gemv_quantized(
        x.values,
        x.scales,
        weight,
        weight_scales,
        out_features=out_features,
        in_features=in_features,
    ).astype(mx.bfloat16)


def fp8_linear(
    x: mx.array,
    weight: mx.array,
    weight_scales: mx.array,
) -> mx.array:
    """
    Convenience path when the activation is used by only one
    FP8 projection.
    """
    qx = quantize_fp8_activation(x)

    return fp8_linear_quantized(
        qx,
        weight,
        weight_scales,
    )
