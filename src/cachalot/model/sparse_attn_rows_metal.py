"""
Sparse attention for R consecutive decode positions (R = 1-8) in one launch, reading the KV in place.

This is S1a of `docs/D2-BUDGET0-RECORD.md`: the attention kernel a decode-shaped speculative verify needs. It is not wired
into any decode path yet.

The shipped one-row path (`decode_fused_metal.sparse_attention_decode_1d`) attends over a buffer the caller builds every
token, `attention_kv = concatenate([window ring after this token's write, compressed KV[:compress_len]])`, with an index
row that addresses it (`idx < window` a ring slot, `idx >= window` compressed row `idx - window`, `-1` masked). This kernel
takes the three sources separately and resolves each index itself:

* `ring`  [W, D]  the window ring after all R rows of the chunk were written (row i at slot (p0 + i) % W);
* `snap`  [R, D]  the content of those R slots *before* the chunk's write (`window_snapshot`), because row r must see the
  key that a later row i > r overwrote (position p0 + i - W, still inside row r's window), exactly as its own one-row decode
  step would have seen it;
* `comp`  [N, D]  the compressed KV, read through the index without copying.

For row r an index `idx < W` reads `snap[i]` when the slot was written by a later row of the chunk (i = (idx - p0) mod W,
r < i < R) and `ring[idx]` otherwise; `idx >= W` reads `comp[idx - W]`. Every other line of the kernel body is the one-row
kernel's, statement for statement, with one threadgroup per (head, row): the same simdgroup-per-key dot products, the same
key-to-thread mapping, the same reduction trees and the same bf16 rounding points. Index rows shorter than the widest row are
padded with -1 at the end, which leaves every real key on the thread it has in the one-row kernel and adds only exact zeros
(score -inf, weight exp(-inf) = 0, skipped in the value sum). So each output row is meant to be bit-identical to the one-row
kernel run at that position over the concatenated buffer; `tests/test_sparse_attn_rows_metal.py` checks it.

The in-place read also drops the two per-token concatenations, 0.7-1.2 ms a token at 25k (LEDGER DS-KV-CONCAT).
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from cachalot.model.decode_fused_metal import ATTN_THREADS, HEADER
from cachalot.model.kernel_consts import f32

MAX_ROWS = 8


@cache
def _rows_kernel(head_dim: int, max_keys: int, n_threads: int = 256):
    d_blocks = head_dim // 8
    n_sg = n_threads // 32
    n_slices = n_threads // d_blocks
    # KEY_PTR resolves an index to its source row: the only difference from the one-row kernel.
    source = f"""
        uint head = threadgroup_position_in_grid.x;
        uint row = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint n_keys = dims[0];
        uint window = dims[1];
        uint n_rows = dims[2];
        uint base_slot = dims[3];
        uint n_heads = dims[4];
        float scale = scale_in[0];
        auto row_idxs = idxs + row * n_keys;  // auto: a small index input may sit in constant memory

        #define KEY_PTR(IDX) ( (uint(IDX) < window) \\
            ? ( ((uint(IDX) + window - base_slot) % window > row && (uint(IDX) + window - base_slot) % window < n_rows) \\
                ? (snap + ((uint(IDX) + window - base_slot) % window) * {head_dim}) \\
                : (ring + uint(IDX) * {head_dim}) ) \\
            : (comp + (uint(IDX) - window) * {head_dim}) )

        threadgroup float scores[{max_keys}];
        threadgroup float red[{n_threads}];
        threadgroup float part_acc[{n_slices} * {head_dim}];

        // phase 1: one simdgroup per key, lanes split head_dim (coalesced row reads)
        uint sg = tid >> 5;
        uint lane = tid & 31;
        constexpr uint LANE_BLOCKS = {d_blocks // 32};
        const device uint4* qv = reinterpret_cast<const device uint4*>(q + (row * n_heads + head) * {head_dim});
        float qf[LANE_BLOCKS * 8];
        for (uint b = 0; b < LANE_BLOCKS; ++b) {{
            uint4 w4 = qv[lane + 32 * b];
            uint ws[4] = {{w4.x, w4.y, w4.z, w4.w}};
            for (uint j = 0; j < 4; ++j) {{
                qf[b * 8 + 2 * j] = as_type<float>(ws[j] << 16);
                qf[b * 8 + 2 * j + 1] = as_type<float>(ws[j] & 0xFFFF0000u);
            }}
        }}
        for (uint k = sg; k < n_keys; k += {n_sg}) {{
            int idx = row_idxs[k];
            float acc = 0.0f;
            if (idx >= 0) {{
                const device uint4* kr = reinterpret_cast<const device uint4*>(KEY_PTR(idx));
                for (uint b = 0; b < LANE_BLOCKS; ++b) {{
                    uint4 w4 = kr[lane + 32 * b];
                    uint ws[4] = {{w4.x, w4.y, w4.z, w4.w}};
                    for (uint j = 0; j < 4; ++j) {{
                        acc += qf[b * 8 + 2 * j] * as_type<float>(ws[j] << 16);
                        acc += qf[b * 8 + 2 * j + 1] * as_type<float>(ws[j] & 0xFFFF0000u);
                    }}
                }}
            }}
            acc = simd_sum(acc);
            if (lane == 0) scores[k] = (idx < 0) ? -INFINITY : acc * scale;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // phase 2: max
        float m = -INFINITY;
        for (uint k = tid; k < n_keys; k += {n_threads}) m = metal::max(m, scores[k]);
        red[tid] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = {n_threads // 2}; s > 0; s >>= 1) {{
            if (tid < s) red[tid] = metal::max(red[tid], red[tid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        float sink = sink_in[head];
        float max_score = metal::max(red[0], sink);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // phase 3: bf16-rounded weights, fp32 denominator
        float part = 0.0f;
        for (uint k = tid; k < n_keys; k += {n_threads}) {{
            float w = metal::exp(scores[k] - max_score);
            part += w;
            scores[k] = float(bfloat16_t(w));
        }}
        red[tid] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = {n_threads // 2}; s > 0; s >>= 1) {{
            if (tid < s) red[tid] += red[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        float denom = red[0] + metal::exp(sink - max_score);

        // phase 4: value sum, {n_slices} key slices x {d_blocks} blocks of 8 dims
        uint slice = tid / {d_blocks};
        uint blk = tid % {d_blocks};
        if (slice < {n_slices}) {{
            float acc[8];
            for (uint j = 0; j < 8; ++j) acc[j] = 0.0f;
            for (uint k = slice; k < n_keys; k += {n_slices}) {{
                int idx = row_idxs[k];
                if (idx < 0) continue;
                float w = scores[k];
                uint4 w4 = reinterpret_cast<const device uint4*>(KEY_PTR(idx))[blk];
                uint ws[4] = {{w4.x, w4.y, w4.z, w4.w}};
                for (uint j = 0; j < 4; ++j) {{
                    acc[2 * j] += w * as_type<float>(ws[j] << 16);
                    acc[2 * j + 1] += w * as_type<float>(ws[j] & 0xFFFF0000u);
                }}
            }}
            for (uint j = 0; j < 8; ++j) part_acc[slice * {head_dim} + blk * 8 + j] = acc[j];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = tid; d < {head_dim}; d += {n_threads}) {{
            float total = 0.0f;
            for (uint sl = 0; sl < {n_slices}; ++sl) total += part_acc[sl * {head_dim} + d];
            float vs = float(bfloat16_t(total));
            out[(row * n_heads + head) * {head_dim} + d] = T(vs / denom);
        }}
        #undef KEY_PTR
    """
    return mx.fast.metal_kernel(
        name=f"sparse_attn_rows_d{head_dim}_k{max_keys}_t{n_threads}",
        input_names=["q", "ring", "snap", "comp", "idxs", "sink_in", "dims", "scale_in"],
        output_names=["out"],
        source=source,
        header=HEADER,
    )


def window_snapshot(ring: mx.array, start_pos: int, n_rows: int) -> mx.array:
    """The R ring rows a chunk starting at `start_pos` will overwrite, taken before the write: [R, D]."""
    window = ring.shape[0]
    slots = mx.array([(start_pos + i) % window for i in range(n_rows)], dtype=mx.int32)
    return ring[slots]


def pad_index_rows(rows: list[mx.array]) -> mx.array:
    """Stack 1-D int32 index rows into [R, K], padding each with -1 at the end (exact: see the module docstring)."""
    width = max(int(r.shape[-1]) for r in rows)
    out = []
    for r in rows:
        r = r.reshape(-1).astype(mx.int32)
        if r.shape[0] < width:
            r = mx.concatenate([r, mx.full((width - r.shape[0],), -1, dtype=mx.int32)])
        out.append(r)
    return mx.stack(out)


def sparse_attention_decode_rows(
    q: mx.array,
    ring: mx.array,
    snap: mx.array,
    comp: mx.array,
    attn_sink: mx.array,
    idxs: mx.array,
    softmax_scale: float,
    *,
    start_pos: int,
    n_threads: int | None = None,
) -> mx.array:
    """
    q [R, H, D] bf16 for positions start_pos .. start_pos + R - 1; ring [W, D] after the chunk's R writes; snap [R, D]
    from `window_snapshot` before them; comp [N, D] (N may be 0); idxs int32 [R, K] in the one-row kernel's addressing,
    -1 masked. Returns [R, H, D] bf16.
    """
    n_rows, n_heads, head_dim = q.shape
    window = int(ring.shape[0])
    if not 1 <= n_rows <= MAX_ROWS:
        raise ValueError(f"1 <= rows <= {MAX_ROWS} required, got {n_rows}")
    if n_rows > window:
        raise ValueError(f"rows ({n_rows}) must not exceed the window ({window})")
    if head_dim % 256:
        raise ValueError(f"head_dim must be a multiple of 256, got {head_dim}")
    if snap.shape != (n_rows, head_dim):
        raise ValueError(f"snap must be [{n_rows}, {head_dim}], got {snap.shape}")
    if idxs.ndim != 2 or idxs.shape[0] != n_rows:
        raise ValueError(f"idxs must be [{n_rows}, K], got {idxs.shape}")
    if comp.size == 0:
        comp = mx.zeros((1, head_dim), dtype=ring.dtype)
    n_keys = int(idxs.shape[1])
    max_keys = 1024 if n_keys <= 1024 else ((n_keys + 255) // 256) * 256
    n_threads = ATTN_THREADS if n_threads is None else n_threads
    dims = mx.array([n_keys, window, n_rows, start_pos % window, n_heads], dtype=mx.uint32)
    return _rows_kernel(head_dim, max_keys, n_threads)(
        inputs=[q, ring, snap, comp, idxs.astype(mx.int32), attn_sink.astype(mx.float32), dims, f32(float(softmax_scale))],
        template=[("T", q.dtype)],
        grid=(n_heads * n_threads, n_rows, 1),
        threadgroup=(n_threads, 1, 1),
        output_shapes=[(n_rows * n_heads * head_dim,)],
        output_dtypes=[q.dtype],
    )[0].reshape(n_rows, n_heads, head_dim)
