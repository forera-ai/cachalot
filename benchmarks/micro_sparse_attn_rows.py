"""
S1a timing (docs/D2-BUDGET0-RECORD.md, prediction P2): GPU time of the multi-row in-place sparse-attention kernel
(`sparse_attn_rows_metal.sparse_attention_decode_rows`) by row count, against the shipped path run once per row
(per-token concatenation of ring and compressed KV, then the one-row kernel).

Synthetic tensors at DeepSeek's shapes (64 heads, head_dim 512, window 128, compress ratio 2, 512 compressed keys a row):
no model load, under 1 GiB. Median of five chains of 40 launches (one lazy graph), as `profile_attention_reuse.py` measures.

Usage:
    cd /Users/hamedprooshani/Projects/deepseek-v41-mac
    PYTHONPATH=src ~/venvs/deepseek-v41/bin/python benchmarks/micro_sparse_attn_rows.py [--contexts 2048,25000,65536]
"""

from __future__ import annotations

import argparse
import random
from time import perf_counter

import mlx.core as mx

from cachalot.model.decode_fused_metal import sparse_attention_decode_1d
from cachalot.model.sparse_attn_mlx import get_window_topk_idxs
from cachalot.model.sparse_attn_rows_metal import pad_index_rows, sparse_attention_decode_rows, window_snapshot

H, D, W, RATIO, TOPK = 64, 512, 128, 2, 512


def chained(fn, n: int = 40, reps: int = 5) -> float:
    runs = []
    for _ in range(reps):
        mx.eval(fn())
        mx.synchronize()
        t0 = perf_counter()
        outs = [fn() for _ in range(n)]
        mx.eval(*outs)
        mx.synchronize()
        runs.append((perf_counter() - t0) / n * 1e3)
    runs.sort()
    return runs[len(runs) // 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", default="2048,25000,65536")
    ap.add_argument("--rows", default="1,2,3,4,5,8")
    args = ap.parse_args()
    mx.random.seed(0)
    sink = mx.random.normal((H,)).astype(mx.float32)
    ring = mx.random.normal((W, D)).astype(mx.bfloat16)
    scale = D ** -0.5
    # GPU clock warm-up: without it the first context's R1 cell reads ~0.075 ms instead of ~0.049 (0.86.0 runs).
    warm = mx.random.normal((4096, D)).astype(mx.bfloat16)
    for _ in range(3):
        chained(lambda: mx.matmul(warm, warm.T))
    for ctx in (int(c) for c in args.contexts.split(",")):
        n = ctx // RATIO + 8
        comp = mx.random.normal((n, D)).astype(mx.bfloat16)
        q8 = mx.random.normal((8, H, D)).astype(mx.bfloat16)
        rng = random.Random(ctx)
        idx_rows = []
        for r in range(8):
            clen = (ctx + r + 1) // RATIO
            c = mx.array(sorted(rng.sample(range(clen), TOPK)), dtype=mx.int32) + W
            idx_rows.append(mx.concatenate([get_window_topk_idxs(W, seqlen=1, start_pos=ctx + r)[0], c]))
        mx.eval(comp, q8, *idx_rows)
        base = None
        line = []
        for rows in (int(x) for x in args.rows.split(",")):
            q = q8[:rows]
            idx = pad_index_rows(idx_rows[:rows])
            snap = window_snapshot(ring, ctx, rows)
            mx.eval(idx, snap)
            t_rows = chained(lambda: sparse_attention_decode_rows(q, ring, snap, comp, sink, idx, scale, start_pos=ctx))

            def shipped():
                return [sparse_attention_decode_1d(q[r], mx.concatenate([ring, comp[: (ctx + r + 1) // RATIO]], axis=0),
                                                   sink, idx_rows[r], scale) for r in range(rows)]

            t_ship = chained(shipped)
            base = t_rows if rows == 1 else base
            extra = (t_rows - base) / (rows - 1) if rows > 1 else 0.0
            line.append(f"R{rows}: rows kernel {t_rows:.4f} (+{extra:.4f}/row) vs shipped x R {t_ship:.4f}")
        print(f"ctx {ctx:6d}: " + " | ".join(line), flush=True)


if __name__ == "__main__":
    main()
