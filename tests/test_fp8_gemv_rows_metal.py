"""
S1b (docs/D2-BUDGET0-RECORD.md): every row of the R-row FP8 GEMV must be bit-identical to the shipped one-row kernel, at the
decode shapes of DeepSeek-V4.1-Flash's FP8 trunk (random E4M3 weights and E8M0 scales, random activations).
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from cachalot.model.fp8_fused_metal import fp8_gemv_decoded
from cachalot.model.fp8_gemv_rows_metal import fp8_linear_rows
from cachalot.model.fp8_linear_metal import fp8_linear

# (out, in): fused wq_a + wkv, wq_b, wo_b, indexer wq_b, shared-expert-like w13 / w2
SHAPES = [(1792, 5120), (32768, 1280), (5120, 8192), (4096, 1280), (4608, 5120), (5120, 2304)]


def _weights(n: int, k: int, seed: int):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
    raw[(raw & 0x7F) == 0x7F] = 0x38  # no NaN codes, as in the checkpoint
    scales = rng.integers(118, 128, size=((n + 31) // 32, k // 32), dtype=np.uint8)
    return mx.array(raw), mx.array(scales)


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("rows", [1, 2, 5, 8])
@pytest.mark.parametrize("half", [True, False])
def test_rows_bit_identical(n: int, k: int, rows: int, half: bool, monkeypatch) -> None:
    import cachalot.model.fp8_gemv_rows_metal as m
    import cachalot.model.fp8_linear_metal as lin

    w, s = _weights(n, k, n + k)
    mx.random.seed(rows)
    x = (mx.random.normal((rows, k)) * 3).astype(mx.bfloat16)
    monkeypatch.setattr(m, "GEMV_HALF_DECODE", half)
    import cachalot.model.fp8_fused_metal as f

    monkeypatch.setattr(f, "GEMV_HALF_DECODE", half)
    assert lin.FUSED_FP8
    out = fp8_linear_rows(x, w, s)
    refs = [fp8_linear(x[r], w, s) for r in range(rows)]
    mx.eval(out, *refs)
    for r in range(rows):
        assert np.array_equal(np.array(out[r].view(mx.uint16)), np.array(refs[r].view(mx.uint16))), f"row {r}"


def test_fp32_outputs_identical_before_the_bf16_cast() -> None:
    from cachalot.model.fp8_fused_metal import quantize_activation_fp8_fused
    from cachalot.model.fp8_gemv_rows_metal import fp8_gemv_decoded_rows

    n, k, rows = 5120, 8192, 5
    w, s = _weights(n, k, 3)
    x = (mx.random.normal((rows, k)) * 3).astype(mx.bfloat16)
    _, sc, dec = quantize_activation_fp8_fused(x.reshape(-1))
    out = fp8_gemv_decoded_rows(dec.reshape(rows, k), sc.reshape(rows, k // 32), w, s)
    for r in range(rows):
        _, sr, dr = quantize_activation_fp8_fused(x[r])
        ref = fp8_gemv_decoded(dr, sr, w, s)
        mx.eval(out, ref)
        assert np.array_equal(np.array(out[r].view(mx.uint32)), np.array(ref.view(mx.uint32)))
