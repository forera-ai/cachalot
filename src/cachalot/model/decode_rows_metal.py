"""
Multi-row (R = 1-8) variants of two one-row decode kernels for a speculative verify (S1b of `docs/D2-BUDGET0-RECORD.md`), each
meant to be bit-identical row by row to the shipped kernel. Not wired into any decode path.

* `bf16_gemv_f32_rows`: the BF16 head GEMV (`bf16_gemv_metal.bf16_gemv_f32`, 129,280 x 5,120, 1.32 GB a token). Same
  simdgroup-per-output-row mapping and the same `acc += w0 * x[k] + w1 * x[k + 1]` per row, with R accumulators: the 1.32 GB is
  read once for all rows.
* `hc_mixes_rows`: the hyper-connection mixes (`decode_fused_metal.hc_mixes_1d`: norm, 24 dot products over 20,480 values,
  Sinkhorn), one threadgroup per row in one launch. The body is the one-row kernel's with the row's input, outputs and nothing
  else offset; its cost is latency (one threadgroup), so R rows in one launch cost about one row.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from cachalot.model.decode_fused_metal import HEADER
from cachalot.model.kernel_consts import f32, u32

MAX_ROWS = 8


@cache
def _bf16_gemv_rows_kernel(in_features: int, n_rows: int):
    if in_features % 64 != 0:
        raise ValueError("in_features must be a multiple of 64")
    source = f"""
        constexpr uint R = {n_rows};
        uint global_tid = thread_position_in_grid.x;
        uint row = global_tid >> 5;
        uint lane = thread_index_in_simdgroup;
        uint n_out = n_rows[0];
        if (row >= n_out) return;

        const device ushort* w = weight + row * {in_features};
        float acc[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) acc[r] = 0.0f;
        for (uint k = lane * 2; k < {in_features}; k += 64) {{
            float w0 = as_type<float>(uint(w[k]) << 16);
            float w1 = as_type<float>(uint(w[k + 1]) << 16);
            #pragma unroll
            for (uint r = 0; r < R; ++r) {{
                const device float* xr = x + r * {in_features};
                acc[r] += w0 * xr[k] + w1 * xr[k + 1];
            }}
        }}
        #pragma unroll
        for (uint r = 0; r < R; ++r) {{
            float a = simd_sum(acc[r]);
            if (lane == 0) {{
                out[r * n_out + row] = a;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"bf16_gemv_rows_k{in_features}_r{n_rows}",
        input_names=["x", "weight", "n_rows"],
        output_names=["out"],
        source=source,
        header="#include <metal_stdlib>\nusing namespace metal;\n",
    )


def bf16_gemv_f32_rows(x: mx.array, weight_bf16: mx.array) -> mx.array:
    """x [R, K] any float dtype, weight_bf16 [N, K] -> fp32 [R, N]; row r equals bf16_gemv_f32(x[r], weight_bf16)."""
    if weight_bf16.dtype != mx.bfloat16 or weight_bf16.ndim != 2:
        raise ValueError("weight must be 2D bfloat16")
    rows, k = x.shape
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"1 <= rows <= {MAX_ROWS} required, got {rows}")
    n, kw = weight_bf16.shape
    if kw != k:
        raise ValueError(f"x has {k} features, weight {kw}")
    return _bf16_gemv_rows_kernel(k, rows)(
        inputs=[x.astype(mx.float32), weight_bf16.view(mx.uint16), u32(n)],
        template=[],
        grid=(n * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows * n,)],
        output_dtypes=[mx.float32],
    )[0].reshape(rows, n)


@cache
def _hc_mixes_rows_kernel(hc_mult: int, sinkhorn_iters: int):
    mix_hc = (2 + hc_mult) * hc_mult
    # decode_fused_metal._hc_mixes_kernel's source with x, pre, post and comb offset by the row (the threadgroup's y position);
    # every other statement is the same.
    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint row_i = threadgroup_position_in_grid.y;
        uint n = dims[0];                       // hc_mult * hidden
        threadgroup float red[256 * {mix_hc + 1}];
        float acc[{mix_hc}];
        for (uint j = 0; j < {mix_hc}; ++j) acc[j] = 0.0f;
        float sq = 0.0f;
        for (uint i = tid; i < n; i += 256) {{
            float xv = float(x[row_i * n + i]);
            sq += xv * xv;
            for (uint j = 0; j < {mix_hc}; ++j) {{
                acc[j] += xv * float(hc_fn[j * n + i]);
            }}
        }}
        for (uint j = 0; j < {mix_hc}; ++j) red[j * 256 + tid] = acc[j];
        red[{mix_hc} * 256 + tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128; s > 0; s >>= 1) {{
            if (tid < s) {{
                for (uint j = 0; j <= {mix_hc}; ++j) red[j * 256 + tid] += red[j * 256 + tid + s];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        if (tid == 0) {{
            float rs = metal::rsqrt(red[{mix_hc} * 256] / float(n) + norm_eps[0]);
            float mixes[{mix_hc}];
            for (uint j = 0; j < {mix_hc}; ++j) mixes[j] = red[j * 256] * rs;
            float eps = hc_eps[0];
            for (uint j = 0; j < {hc_mult}; ++j) {{
                float z = mixes[j] * hc_scale[0] + hc_base[j];
                pre[row_i * {hc_mult} + j] = 1.0f / (1.0f + metal::exp(-z)) + eps;
                uint idx = {hc_mult} + j;
                float z2 = mixes[idx] * hc_scale[1] + hc_base[idx];
                post[row_i * {hc_mult} + j] = 2.0f / (1.0f + metal::exp(-z2));
            }}
            float c[{hc_mult * hc_mult}];
            for (uint j = 0; j < {hc_mult * hc_mult}; ++j) {{
                uint idx = 2 * {hc_mult} + j;
                c[j] = mixes[idx] * hc_scale[2] + hc_base[idx];
            }}
            for (uint r = 0; r < {hc_mult}; ++r) {{
                float rm = -INFINITY;
                for (uint k = 0; k < {hc_mult}; ++k) rm = metal::max(rm, c[r * {hc_mult} + k]);
                float sum = 0.0f;
                for (uint k = 0; k < {hc_mult}; ++k) {{ float v = metal::exp(c[r * {hc_mult} + k] - rm); c[r * {hc_mult} + k] = v; sum += v; }}
                for (uint k = 0; k < {hc_mult}; ++k) c[r * {hc_mult} + k] = c[r * {hc_mult} + k] / sum + eps;
            }}
            for (uint k = 0; k < {hc_mult}; ++k) {{
                float cs = 0.0f;
                for (uint r = 0; r < {hc_mult}; ++r) cs += c[r * {hc_mult} + k];
                for (uint r = 0; r < {hc_mult}; ++r) c[r * {hc_mult} + k] = c[r * {hc_mult} + k] / (cs + eps);
            }}
            for (uint it = 1; it < {sinkhorn_iters}; ++it) {{
                for (uint r = 0; r < {hc_mult}; ++r) {{
                    float rsum = 0.0f;
                    for (uint k = 0; k < {hc_mult}; ++k) rsum += c[r * {hc_mult} + k];
                    for (uint k = 0; k < {hc_mult}; ++k) c[r * {hc_mult} + k] = c[r * {hc_mult} + k] / (rsum + eps);
                }}
                for (uint k = 0; k < {hc_mult}; ++k) {{
                    float cs = 0.0f;
                    for (uint r = 0; r < {hc_mult}; ++r) cs += c[r * {hc_mult} + k];
                    for (uint r = 0; r < {hc_mult}; ++r) c[r * {hc_mult} + k] = c[r * {hc_mult} + k] / (cs + eps);
                }}
            }}
            for (uint j = 0; j < {hc_mult * hc_mult}; ++j) comb[row_i * {hc_mult * hc_mult} + j] = c[j];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"hc_mixes_rows_h{hc_mult}_i{sinkhorn_iters}",
        input_names=["x", "hc_fn", "hc_scale", "hc_base", "dims", "norm_eps", "hc_eps"],
        output_names=["pre", "post", "comb"],
        source=source,
        header=HEADER,
    )


def hc_mixes_rows(x: mx.array, hc_fn: mx.array, hc_scale: mx.array, hc_base: mx.array, *, norm_eps: float,
                  hc_mult: int, sinkhorn_iters: int, hc_eps: float):
    """x [R, hc, hidden] -> pre [R, hc], post [R, hc], comb [R, hc, hc]; row r equals hc_mixes_1d(x[r], ...)."""
    rows = x.shape[0]
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"1 <= rows <= {MAX_ROWS} required, got {rows}")
    n = x[0].size
    pre, post, comb = _hc_mixes_rows_kernel(hc_mult, sinkhorn_iters)(
        inputs=[x.reshape(-1), hc_fn, hc_scale.astype(mx.float32), hc_base.astype(mx.float32),
                u32(n), f32(norm_eps), f32(hc_eps)],
        template=[],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows * hc_mult,), (rows * hc_mult,), (rows * hc_mult * hc_mult,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return pre.reshape(rows, hc_mult), post.reshape(rows, hc_mult), comb.reshape(rows, hc_mult, hc_mult)
