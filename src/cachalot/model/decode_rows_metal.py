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


# ---------------------------------------------------------------------------
# Glue: hc_pre + rms_norm, rms_norm, hc_post (decode_fused_metal), router (router_fused_metal), for R rows in one launch.
# Each body is the one-row kernel's with the row's input and output arrays offset; nothing else changes.
# ---------------------------------------------------------------------------
@cache
def _hc_pre_norm_rows_kernel(hc_mult: int, has_pre: bool):
    combine = (
        "\n".join(f"            v += pr[{h}] * float(xr[{h} * n + d]);" for h in range(hc_mult))
        if has_pre else "            v = float(xr[d]);"
    )
    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint row_i = threadgroup_position_in_grid.y;
        uint n = dims[0];
        float eps = eps_in[0];
        auto xr = x + row_i * {hc_mult if has_pre else 1} * n;
        {"auto pr = pre + row_i * " + str(hc_mult) + ";" if has_pre else ""}
        threadgroup float partial[256];
        float acc = 0.0f;
        for (uint d = tid; d < n; d += 256) {{
            float v = 0.0f;
{combine}
            v = float(T(v));   // hc_pre returns x.dtype before the norm
            acc += v * v;
        }}
        partial[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128; stride > 0; stride >>= 1) {{
            if (tid < stride) partial[tid] += partial[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        float rs = metal::rsqrt(partial[0] / float(n) + eps);
        for (uint d = tid; d < n; d += 256) {{
            float v = 0.0f;
{combine}
            v = float(T(v));
            out[row_i * n + d] = T(float(weight[d]) * (v * rs));
        }}
    """
    return mx.fast.metal_kernel(
        name=f"hc_pre_norm_rows_h{hc_mult}_{int(has_pre)}",
        input_names=["x", "pre", "weight", "dims", "eps_in"] if has_pre else ["x", "weight", "dims", "eps_in"],
        output_names=["out"],
        source=source,
        header=HEADER,
    )


def hc_pre_norm_rows(x: mx.array, pre_mix: mx.array, weight: mx.array, *, eps: float) -> mx.array:
    """x [R, hc, n], pre_mix [R, hc] -> [R, n]; row r equals hc_pre_norm_1d(x[r], pre_mix[r], weight)."""
    rows, hc, n = x.shape
    return _hc_pre_norm_rows_kernel(hc, True)(
        inputs=[x.reshape(-1), pre_mix.astype(mx.float32).reshape(-1), weight, u32(n), f32(eps)],
        template=[("T", x.dtype)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows * n,)],
        output_dtypes=[x.dtype],
    )[0].reshape(rows, n)


def rms_norm_rows(x: mx.array, weight: mx.array, *, eps: float) -> mx.array:
    """x [R, n] -> [R, n]; row r equals rms_norm_1d(x[r], weight)."""
    rows, n = x.shape
    return _hc_pre_norm_rows_kernel(1, False)(
        inputs=[x.reshape(-1), weight, u32(n), f32(eps)],
        template=[("T", x.dtype)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows * n,)],
        output_dtypes=[x.dtype],
    )[0].reshape(rows, n)


@cache
def _hc_post_rows_kernel(hc_mult: int):
    lines = []
    for h in range(hc_mult):
        terms = " + ".join(f"cr[{j} * {hc_mult} + {h}] * float(rr[{j} * n + d])" for j in range(hc_mult))
        lines.append(f"        out[row_i * {hc_mult} * n + {h} * n + d] = T(pr[{h}] * yv + ({terms}));")
    source = f"""
        uint d = thread_position_in_grid.x;
        uint row_i = thread_position_in_grid.y;
        uint n = dims[0];
        if (d >= n) return;
        auto rr = residual + row_i * {hc_mult} * n;
        auto pr = post + row_i * {hc_mult};
        auto cr = comb + row_i * {hc_mult * hc_mult};
        float yv = float(y[row_i * n + d]);
{chr(10).join(lines)}
    """
    return mx.fast.metal_kernel(
        name=f"hc_post_rows_h{hc_mult}",
        input_names=["y", "residual", "post", "comb", "dims"],
        output_names=["out"],
        source=source,
        header=HEADER,
    )


def hc_post_rows(y: mx.array, residual: mx.array, post: mx.array, comb: mx.array) -> mx.array:
    """y [R, n], residual [R, hc, n], post [R, hc], comb [R, hc, hc] -> [R, hc, n]; row r equals hc_post_1d(...)."""
    rows, hc, n = residual.shape
    return _hc_post_rows_kernel(hc)(
        inputs=[y.reshape(-1), residual.reshape(-1), post.astype(mx.float32).reshape(-1),
                comb.astype(mx.float32).reshape(-1), u32(n)],
        template=[("T", residual.dtype)],
        grid=(n, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows * hc * n,)],
        output_dtypes=[residual.dtype],
    )[0].reshape(rows, hc, n)


@cache
def _router_scores_rows_kernel(hidden: int, n_rows: int):
    source = f"""
        constexpr uint R = {n_rows};
        uint global_tid = thread_position_in_grid.x;
        uint lane = thread_index_in_simdgroup;
        uint row = global_tid >> 5;
        uint n_e = n_experts[0];
        if (row >= n_e) return;
        const device T* wrow = weight + row * {hidden};
        float acc[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) acc[r] = 0.0f;
        for (uint k = lane; k < {hidden}; k += 32) {{
            float wv = float(wrow[k]);
            #pragma unroll
            for (uint r = 0; r < R; ++r) acc[r] += float(x[r * {hidden} + k]) * wv;
        }}
        #pragma unroll
        for (uint r = 0; r < R; ++r) {{
            float a = simd_sum(acc[r]);
            if (lane == 0) {{
                float s = a / gate_temp[0];
                float sp = metal::max(s, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(s)));
                scores[r * n_e + row] = metal::sqrt(sp);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"router_scores_rows_k{hidden}_r{n_rows}",
        input_names=["x", "weight", "n_experts", "gate_temp"],
        output_names=["scores"],
        source=source,
        header=HEADER,
    )


@cache
def _router_topk_rows_kernel(n_threads: int, topk: int):
    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint row_i = threadgroup_position_in_grid.y;
        uint n = n_experts[0];
        auto sr = scores + row_i * n;
        threadgroup float best_v[{n_threads}];
        threadgroup uint best_i[{n_threads}];
        float sel = (tid < n) ? sr[tid] + bias[tid] : -INFINITY;
        bool taken = false;
        for (uint r = 0; r < {topk}; ++r) {{
            best_v[tid] = taken ? -INFINITY : sel;
            best_i[tid] = tid;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = {n_threads // 2}; s > 0; s >>= 1) {{
                if (tid < s) {{
                    float ov = best_v[tid + s];
                    uint oi = best_i[tid + s];
                    if (ov > best_v[tid] || (ov == best_v[tid] && oi > best_i[tid])) {{
                        best_v[tid] = ov;
                        best_i[tid] = oi;
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            uint winner = best_i[0];
            if (tid == winner) taken = true;
            if (tid == 0) {{
                indices[row_i * {topk} + {topk} - 1 - r] = int(winner);
                weights[row_i * {topk} + {topk} - 1 - r] = sr[winner];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        if (tid == 0) {{
            float total = 0.0f;
            for (uint j = 0; j < {topk}; ++j) total += weights[row_i * {topk} + j];
            float denom = total + 1e-20f;
            for (uint j = 0; j < {topk}; ++j) weights[row_i * {topk} + j] = weights[row_i * {topk} + j] / denom * route_scale[0];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"router_topk_rows_t{n_threads}_k{topk}",
        input_names=["scores", "bias", "n_experts", "route_scale"],
        output_names=["indices", "weights"],
        source=source,
        header=HEADER,
    )


def route_topk_rows(x: mx.array, weight: mx.array, bias: mx.array, *, topk: int = 6, gate_temp: float = 1.0,
                    route_scale: float = 1.5) -> tuple[mx.array, mx.array, mx.array]:
    """x [R, hidden] -> (indices int32 [R, topk], weights [R, topk], scores [R, n_experts]); row r equals
    router_fused_metal.route_topk_fused(x[r], ...)."""
    rows, hidden = x.shape
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"1 <= rows <= {MAX_ROWS} required, got {rows}")
    n_experts = weight.shape[0]
    scores = _router_scores_rows_kernel(hidden, rows)(
        inputs=[x.reshape(-1), weight, u32(n_experts), f32(float(gate_temp))],
        template=[("T", weight.dtype)],
        grid=(n_experts * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows * n_experts,)],
        output_dtypes=[mx.float32],
    )[0]
    n_threads = 1
    while n_threads < n_experts:
        n_threads *= 2
    n_threads = max(n_threads, 32)
    indices, weights = _router_topk_rows_kernel(n_threads, topk)(
        inputs=[scores, bias.astype(mx.float32), u32(n_experts), f32(float(route_scale))],
        template=[],
        grid=(n_threads, rows, 1),
        threadgroup=(n_threads, 1, 1),
        output_shapes=[(rows * topk,), (rows * topk,)],
        output_dtypes=[mx.int32, mx.float32],
    )
    return indices.reshape(rows, topk), weights.reshape(rows, topk), scores.reshape(rows, n_experts)


@cache
def _rope_rows_kernel(inverse: bool):
    # decode_fused_metal._rope_kernel with the position's cos/sin row chosen per row: same arithmetic per pair.
    sign = "-" if inverse else ""
    source = f"""
        uint i = thread_position_in_grid.x;
        if (i >= dims[2]) return;
        uint rope_pairs = dims[0];
        uint row = i / dims[1];                       // dims[1] = pairs per row
        uint p = i % rope_pairs;
        float re = float(x[2 * i]);
        float im = float(x[2 * i + 1]);
        float c = cos_rows[row * rope_pairs + p];
        float s_ = {sign}sin_rows[row * rope_pairs + p];
        out[2 * i] = T(re * c - im * s_);
        out[2 * i + 1] = T(re * s_ + im * c);
    """
    return mx.fast.metal_kernel(
        name=f"rope_rows_{'inv' if inverse else 'fwd'}",
        input_names=["x", "cos_rows", "sin_rows", "dims"],
        output_names=["out"],
        source=source,
        header=HEADER,
    )


def rope_apply_rows(x: mx.array, cos_rows: mx.array, sin_rows: mx.array, *, inverse: bool = False) -> mx.array:
    """x [R, ..., D] (D even), cos_rows/sin_rows [R, D/2] (row r's position); row r equals
    decode_fused_metal.rope_apply_1d(x[r], cos_rows[r], sin_rows[r])."""
    rows, d = x.shape[0], x.shape[-1]
    n_pairs = x.size // 2
    per_row = n_pairs // rows
    out = _rope_rows_kernel(inverse)(
        inputs=[x.reshape(-1), cos_rows.astype(mx.float32).reshape(-1), sin_rows.astype(mx.float32).reshape(-1),
                mx.array([d // 2, per_row, n_pairs], dtype=mx.uint32)],
        template=[("T", x.dtype)],
        grid=(n_pairs, 1, 1),
        threadgroup=(min(256, n_pairs), 1, 1),
        output_shapes=[(x.size,)],
        output_dtypes=[x.dtype],
    )[0]
    return out.reshape(x.shape)
