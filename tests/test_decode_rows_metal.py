"""
S1b (docs/D2-BUDGET0-RECORD.md): the multi-row head GEMV and hyper-connection mixes must give every row the shipped one-row
kernel's bits.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from cachalot.model.bf16_gemv_metal import bf16_gemv_f32
from cachalot.model.decode_fused_metal import hc_mixes_1d
from cachalot.model.decode_rows_metal import bf16_gemv_f32_rows, hc_mixes_rows


def _u32(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32).view(mx.uint32))


@pytest.mark.parametrize("rows", [1, 2, 5, 8])
def test_head_gemv_rows_bit_identical(rows: int) -> None:
    mx.random.seed(rows)
    w = mx.random.normal((8192, 5120)).astype(mx.bfloat16)   # a slice of the 129,280-row head
    x = mx.random.normal((rows, 5120)).astype(mx.bfloat16)
    out = bf16_gemv_f32_rows(x, w)
    for r in range(rows):
        ref = bf16_gemv_f32(x[r].astype(mx.float32), w)
        mx.eval(out, ref)
        assert np.array_equal(_u32(out[r]), _u32(ref)), f"row {r}"


@pytest.mark.parametrize("rows", [1, 2, 5, 8])
def test_hc_mixes_rows_bit_identical(rows: int) -> None:
    hc, hidden = 4, 5120
    mx.random.seed(10 + rows)
    x = mx.random.normal((rows, hc, hidden)).astype(mx.bfloat16)
    fn = (mx.random.normal(((2 + hc) * hc, hc * hidden)) * 0.01).astype(mx.float32)
    scale = mx.random.uniform(shape=(3,)).astype(mx.float32)
    base = mx.random.normal(((2 + hc) * hc,)).astype(mx.float32)
    kw = dict(norm_eps=1e-6, hc_mult=hc, sinkhorn_iters=20, hc_eps=1e-6)
    pre, post, comb = hc_mixes_rows(x, fn, scale, base, **kw)
    for r in range(rows):
        p1, q1, c1 = hc_mixes_1d(x[r], fn, scale, base, **kw)
        mx.eval(pre, post, comb, p1, q1, c1)
        assert np.array_equal(_u32(pre[r]), _u32(p1))
        assert np.array_equal(_u32(post[r]), _u32(q1))
        assert np.array_equal(_u32(comb[r]), _u32(c1))
