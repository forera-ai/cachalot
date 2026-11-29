"""
E4M3 GEMV for R rows (R = 1-8) that reads each weight once and is meant to be bit-identical, row by row, to the shipped one-row
kernel (`fp8_fused_metal.fp8_gemv_decoded`). Part of S1b in `docs/D2-BUDGET0-RECORD.md`; not wired into any decode path.

The one-row kernel (`_gemv_v2_kernel`): `lanes_per_row` lanes of a simdgroup share one output row; each lane walks its
32-element blocks in order, decodes the eight uint32 weight words of a block, accumulates `block_acc += a * w` over the 32
values in a fixed order, then `acc += block_acc * act_scale * weight_scale`, and the lanes reduce with `simd_shuffle_xor`.

This kernel keeps the same thread-to-(row, block) mapping and the same statements, with R accumulators instead of one: the
weight words and their decoded values are loaded once and used for every row, each row's `block_acc` and `acc` run through the
same sequence of operations as in the one-row kernel, and each row is reduced by the same shuffles. Activations of the R rows
are quantized by the shipped `quantize_activation_fp8_fused` on the flattened [R * K] vector: blocks are 32 values and K is a
multiple of 32, so no block straddles two rows and every row's bytes and scales are the one-row ones. The decoded activations
are passed as fp16, which holds every E4M3 value exactly (3 mantissa bits, exponents 2^-9..2^8), so the kernel multiplies the
same floats while reading half the activation bytes; the weight values are decoded once per block and reused for every row.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from cachalot.model.fp8_fused_metal import (
    E4M3_HALF_DECODE_HEADER,
    E4M3_TABLE_HEADER,
    GEMV_HALF_DECODE,
    HALF_DECODE_THREADGROUP,
    _lanes_per_row,
    quantize_activation_fp8_fused,
)
from cachalot.model.fp8_gemv_metal import BLOCK_SIZE
from cachalot.model.kernel_consts import u32

MAX_ROWS = 8


@cache
def _gemv_rows_kernel(in_features: int, lanes_per_row: int, n_rows: int, half_decode: bool):
    scale_k = in_features // BLOCK_SIZE
    rows_per_sg = 32 // lanes_per_row
    if half_decode:
        dec = ["e4m3_half_decode(word & 0xFFu)", "e4m3_half_decode((word >> 8) & 0xFFu)",
               "e4m3_half_decode((word >> 16) & 0xFFu)", "e4m3_half_decode((word >> 24) & 0xFFu)"]
    else:
        dec = ["e4m3_table[word & 0xFFu]", "e4m3_table[(word >> 8) & 0xFFu]",
               "e4m3_table[(word >> 16) & 0xFFu]", "e4m3_table[(word >> 24) & 0xFFu]"]
    source = f"""
        constexpr uint R = {n_rows};
        uint global_tid = thread_position_in_grid.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = global_tid >> 5;
        uint sub = lane / {lanes_per_row};
        uint l = lane % {lanes_per_row};
        uint row = sg * {rows_per_sg} + sub;
        uint n_out = n_rows[0];
        bool valid = row < n_out;
        uint safe_row = valid ? row : 0;
        const device uint4* wrow = reinterpret_cast<const device uint4*>(weight + safe_row * {in_features});
        uint weight_scale_base = (safe_row >> 5) * {scale_k};
        float acc[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) acc[r] = 0.0f;
        for (uint block = l; block < {scale_k}; block += {lanes_per_row}) {{
            float weight_scale = metal::exp2(float(int(weight_scales[weight_scale_base + block]) - 127));
            uint4 w0 = wrow[2 * block];
            uint4 w1 = wrow[2 * block + 1];
            uint words[8] = {{w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w}};
            float block_acc[R];
            #pragma unroll
            for (uint r = 0; r < R; ++r) block_acc[r] = 0.0f;
            for (uint wi = 0; wi < 8; ++wi) {{
                uint word = words[wi];
                float d0 = {dec[0]};
                float d1 = {dec[1]};
                float d2 = {dec[2]};
                float d3 = {dec[3]};
                #pragma unroll
                for (uint r = 0; r < R; ++r) {{
                    float4 a4 = float4(reinterpret_cast<const device half4*>(act + r * {in_features} + block * 32)[wi]);
                    block_acc[r] += a4.x * d0;
                    block_acc[r] += a4.y * d1;
                    block_acc[r] += a4.z * d2;
                    block_acc[r] += a4.w * d3;
                }}
            }}
            #pragma unroll
            for (uint r = 0; r < R; ++r) {{
                float act_scale = act_scales[r * {scale_k} + block];
                acc[r] += block_acc[r] * act_scale * weight_scale;
            }}
        }}
        #pragma unroll
        for (uint r = 0; r < R; ++r) {{
            float a = acc[r];
            for (uint off = {lanes_per_row // 2}; off > 0; off >>= 1) {{
                a += simd_shuffle_xor(a, off);
            }}
            if (valid && l == 0) {{
                out[r * n_out + row] = a;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"fp8_gemv_rows_k{in_features}_l{lanes_per_row}_r{n_rows}" + ("_half" if half_decode else ""),
        input_names=["act", "act_scales", "weight", "weight_scales", "n_rows"],
        output_names=["out"],
        source=source,
        header=E4M3_HALF_DECODE_HEADER if half_decode else E4M3_TABLE_HEADER,
    )


def fp8_gemv_decoded_rows(
    act: mx.array,
    act_scales: mx.array,
    weight: mx.array,
    weight_scales: mx.array,
    half_decode: bool | None = None,
) -> mx.array:
    """act [R, K] decoded E4M3 values (fp32 or fp16: every E4M3 value is exact in fp16, so the kernel sees the same floats;
    fp32 input is converted), act_scales fp32 [R, K/32], weight uint8 [N, K], weight_scales uint8 [ceil(N/32), K/32]
    -> fp32 [R, N]."""
    if half_decode is None:
        half_decode = GEMV_HALF_DECODE
    n_rows_in, k = act.shape
    n, kw = weight.shape
    if kw != k or k % BLOCK_SIZE or act_scales.shape != (n_rows_in, k // BLOCK_SIZE):
        raise ValueError(f"bad shapes: act {act.shape}, scales {act_scales.shape}, weight {weight.shape}")
    if not 1 <= n_rows_in <= MAX_ROWS:
        raise ValueError(f"1 <= rows <= {MAX_ROWS} required, got {n_rows_in}")
    lanes = _lanes_per_row(k // BLOCK_SIZE)
    rows_per_sg = 32 // lanes
    n_sg = (n + rows_per_sg - 1) // rows_per_sg
    tg = HALF_DECODE_THREADGROUP.get(k, 256) if half_decode else 256
    act = act.astype(mx.float16)  # exact for E4M3 values; halves the activation reads per weight byte
    return _gemv_rows_kernel(k, lanes, n_rows_in, half_decode)(
        inputs=[act, act_scales, weight, weight_scales, u32(n)],
        template=[],
        grid=(n_sg * 32, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n_rows_in * n,)],
        output_dtypes=[mx.float32],
    )[0].reshape(n_rows_in, n)


def fp8_linear_rows(x: mx.array, weight: mx.array, weight_scales: mx.array) -> mx.array:
    """x [R, K] -> bf16 [R, N]; each row equals `fp8_linear_metal.fp8_linear(x[r], ...)` (fused path)."""
    n_rows_in, k = x.shape
    _, scales, decoded = quantize_activation_fp8_fused(x.reshape(-1))
    return fp8_gemv_decoded_rows(
        decoded.reshape(n_rows_in, k), scales.reshape(n_rows_in, k // BLOCK_SIZE), weight, weight_scales
    ).astype(mx.bfloat16)
