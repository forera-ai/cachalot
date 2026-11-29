"""
`micro_trunk_rows.py` with distinct weight buffers per launch: 40 copies of each matrix (one per "layer"), so every launch
streams its weights from DRAM as a decode token does, instead of re-reading one buffer that partly stays in the 96 MB system
cache. 0.88.0's one-row speed-up of the fp16-activation FP8 GEMV (-2.5 ms a token) came from the cached version and did not
appear on a real token (HANDOFF 18.287); this is the honest synthetic price. ~6 GiB of buffers, no model load.

Usage:
    cd /Users/hamedprooshani/Projects/deepseek-v41-mac
    PYTHONPATH=src ~/venvs/deepseek-v41/bin/python benchmarks/micro_trunk_rows_stream.py [--rows 1,2,3,5,8] [--layers 40]
"""

from __future__ import annotations

import argparse
from time import perf_counter

import mlx.core as mx
import numpy as np

from cachalot.model.fp8_gemv_rows_metal import fp8_linear_rows
from cachalot.model.fp8_linear_metal import fp8_linear

FP8 = {"wq_a+wkv": (1792, 5120), "wq_b": (32768, 1280), "wo_b": (5120, 8192), "shared w13": (4608, 5120),
       "shared w2": (5120, 2304)}


def chained(fn, n: int, reps: int = 5) -> float:
    """Median ms per launch over `reps` chains of launches fn(0) .. fn(n - 1) in one lazy graph."""
    runs = []
    for _ in range(reps):
        mx.eval(fn(0))
        mx.synchronize()
        t0 = perf_counter()
        outs = [fn(i) for i in range(n)]
        mx.eval(*outs)
        mx.synchronize()
        runs.append((perf_counter() - t0) / n * 1e3)
    runs.sort()
    return runs[len(runs) // 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,2,3,5,8")
    ap.add_argument("--layers", type=int, default=40)
    args = ap.parse_args()
    rows_list = [int(r) for r in args.rows.split(",")]
    L = args.layers
    rng = np.random.default_rng(0)
    warm = mx.random.normal((4096, 4096)).astype(mx.bfloat16)
    for _ in range(3):
        chained(lambda i: mx.matmul(warm, warm.T), 8)
    attn = {r: [0.0, 0.0] for r in rows_list}
    for name, (n, k) in FP8.items():
        raw = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
        raw[(raw & 0x7F) == 0x7F] = 0x38
        sc = rng.integers(118, 128, size=((n + 31) // 32, k // 32), dtype=np.uint8)
        ws = [mx.array(raw) for _ in range(L)]
        ss = [mx.array(sc) for _ in range(L)]
        x8 = mx.random.normal((8, k)).astype(mx.bfloat16)
        mx.eval(*ws, *ss, x8)
        ship = chained(lambda i: fp8_linear(x8[0], ws[i], ss[i]), L)
        cells = []
        for r in rows_list:
            xr = x8[:r]
            t = chained(lambda i: fp8_linear_rows(xr, ws[i], ss[i]), L)
            if name in ("wq_a+wkv", "wq_b", "wo_b"):
                attn[r][0] += t
                attn[r][1] += ship * r
            cells.append(f"R{r} {t:.4f}")
        print(f"{name:10s} [{n}x{k}] shipped one row {ship:.4f} ms | rows kernel " + " | ".join(cells), flush=True)
        del ws, ss
    wo = mx.random.normal((8, 1024, 4096)).astype(mx.bfloat16)
    wos = [mx.array(wo) for _ in range(L)]
    o8 = mx.random.normal((8, 8, 4096)).astype(mx.bfloat16)
    mx.eval(*wos, o8)
    one = chained(lambda i: mx.matmul(wos[i], o8[0][..., None])[..., 0], L)
    cells = []
    for r in rows_list:
        orr = mx.transpose(o8[:r], (1, 2, 0))
        mx.eval(orr)
        t = chained(lambda i: mx.matmul(wos[i], orr), L)
        attn[r][0] += t
        attn[r][1] += one * r
        cells.append(f"R{r} {t:.4f}")
    print(f"wo_a bf16 [8x1024x4096] one row {one:.4f} ms | mx.matmul " + " | ".join(cells), flush=True)
    base = attn[rows_list[0]][0]
    print("attention projections of one layer (wq_a+wkv, wq_b, wo_b with the rows kernel; wo_a with mx.matmul):")
    for r in rows_list:
        extra = (attn[r][0] - base) / max(r - rows_list[0], 1)
        print(f"  R{r}: {attn[r][0]:.3f} ms against {attn[r][1]:.3f} ms for the one-row path R times; "
              f"+{43 * extra:.2f} ms a verified row over 43 layers")


if __name__ == "__main__":
    main()
