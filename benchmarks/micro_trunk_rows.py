"""
S1b timing (docs/D2-BUDGET0-RECORD.md): what the weight-streaming trunk projections of one DeepSeek decode layer cost for R rows
against one row, on synthetic weights at the real shapes (no model load, ~0.3 GiB).

* FP8 projections through the row-exact R-row GEMV (`fp8_gemv_rows_metal.fp8_linear_rows`) against the shipped one-row
  `fp8_linear`, once and R times: fused wq_a+wkv [1792 x 5120], wq_b [32768 x 1280], wo_b [5120 x 8192].
* The grouped BF16 wo_a [8 x 1024 x 4096] through `mx.matmul` with R columns against one (MLX's own kernels, so R > 1 is not
  row-exact; timed for the price only).

Each cell is the median of five chains of 40 launches in one lazy graph; distinct weight copies per launch are not used, so the
40 launches re-read the same weights (all fit in DRAM; the 96 MB system cache holds at most a fraction of the larger ones).

Usage:
    cd /Users/hamedprooshani/Projects/deepseek-v41-mac
    PYTHONPATH=src ~/venvs/deepseek-v41/bin/python benchmarks/micro_trunk_rows.py [--rows 1,2,3,4,5,8]
"""

from __future__ import annotations

import argparse
from time import perf_counter

import mlx.core as mx
import numpy as np

from cachalot.model.fp8_gemv_rows_metal import fp8_linear_rows
from cachalot.model.fp8_linear_metal import fp8_linear

FP8 = {"wq_a+wkv": (1792, 5120), "wq_b": (32768, 1280), "wo_b": (5120, 8192)}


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
    ap.add_argument("--rows", default="1,2,3,4,5,8")
    args = ap.parse_args()
    rows_list = [int(r) for r in args.rows.split(",")]
    rng = np.random.default_rng(0)
    warm = mx.random.normal((4096, 4096)).astype(mx.bfloat16)
    for _ in range(3):
        chained(lambda: mx.matmul(warm, warm.T))
    totals = {r: [0.0, 0.0] for r in rows_list}
    for name, (n, k) in FP8.items():
        raw = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
        raw[(raw & 0x7F) == 0x7F] = 0x38
        w = mx.array(raw)
        s = mx.array(rng.integers(118, 128, size=((n + 31) // 32, k // 32), dtype=np.uint8))
        x8 = mx.random.normal((8, k)).astype(mx.bfloat16)
        mx.eval(w, s, x8)
        one = chained(lambda: fp8_linear(x8[0], w, s))
        cells = []
        for r in rows_list:
            xr = x8[:r]
            t_rows = chained(lambda: fp8_linear_rows(xr, w, s))
            totals[r][0] += t_rows
            totals[r][1] += one * r
            cells.append(f"R{r} {t_rows:.3f} (+{(t_rows - one) / max(r - 1, 1):.3f}/row)")
        print(f"{name:9s} [{n}x{k}] one row {one:.3f} ms | " + " | ".join(cells), flush=True)
    wo_a = mx.random.normal((8, 1024, 4096)).astype(mx.bfloat16)
    o8 = mx.random.normal((8, 8, 4096)).astype(mx.bfloat16)  # [rows, groups, group_in]
    mx.eval(wo_a, o8)
    one = chained(lambda: mx.matmul(wo_a, o8[0][..., None])[..., 0])
    cells = []
    for r in rows_list:
        orr = mx.transpose(o8[:r], (1, 2, 0))  # [groups, group_in, rows]
        mx.eval(orr)
        t_rows = chained(lambda: mx.matmul(wo_a, orr))
        totals[r][0] += t_rows
        totals[r][1] += one * r
        cells.append(f"R{r} {t_rows:.3f} (+{(t_rows - one) / max(r - 1, 1):.3f}/row)")
    print(f"wo_a bf16 [8x1024x4096] one row {one:.3f} ms | " + " | ".join(cells), flush=True)
    print("attention projections of one layer, R-row kernels against the one-row path run R times:")
    for r in rows_list:
        print(f"  R{r}: {totals[r][0]:.3f} ms against {totals[r][1]:.3f} ms; x 43 layers: +{43 * (totals[r][0] - totals[1][0]) / max(r - 1, 1):.2f} ms a verified row")
    one_row_family(rng)


# Every FP8 GEMV of a decode token: (name, out, in, launches a token). The shared expert's w1/w3 are fused into one [4608 x 5120].
FAMILY = [("wq_a+wkv", 1792, 5120, 43), ("wq_b", 32768, 1280, 43), ("wo_b", 5120, 8192, 43),
          ("shared w13", 4608, 5120, 43), ("shared w2", 5120, 2304, 43), ("indexer wq_b", 4096, 1280, 8)]


def one_row_family(rng) -> None:
    """The R = 1 kernel (fp16 activations, bit-identical) against the shipped one-row GEMV at every decode FP8 shape."""
    print("one-row FP8 GEMV family: shipped against the fp16-activation kernel at R = 1 (best of two chains each):")
    ship_total = new_total = 0.0
    for name, n, k, launches in FAMILY:
        raw = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
        raw[(raw & 0x7F) == 0x7F] = 0x38
        w = mx.array(raw)
        s = mx.array(rng.integers(118, 128, size=((n + 31) // 32, k // 32), dtype=np.uint8))
        x = mx.random.normal((1, k)).astype(mx.bfloat16)
        mx.eval(w, s, x)
        ship = min(chained(lambda: fp8_linear(x[0], w, s)) for _ in range(2))
        new = min(chained(lambda: fp8_linear_rows(x, w, s)) for _ in range(2))
        ship_total += ship * launches
        new_total += new * launches
        print(f"  {name:13s} [{n}x{k}] x{launches}: shipped {ship:.4f}, fp16-act {new:.4f} ms ({100 * (new - ship) / ship:+.0f} %)")
    print(f"  a token: shipped {ship_total:.2f} ms, fp16-act {new_total:.2f} ms ({new_total - ship_total:+.2f} ms)")


if __name__ == "__main__":
    main()
