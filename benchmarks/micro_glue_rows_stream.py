"""
S1b streamed prices (docs/D2-BUDGET0-RECORD.md) for the parts of a verified row not covered by micro_trunk_rows_stream.py:
the BF16 head, the hyper-connection and norm glue, the router, and the routed experts. Synthetic tensors at DeepSeek's shapes,
distinct buffers per simulated layer (40) so launches stream from DRAM; no model load, ~3 GiB.

* head: `bf16_gemv_f32` once per row against `decode_rows_metal.bf16_gemv_f32_rows` (one 1.32 GB read for all rows).
* hc mixes: `hc_mixes_1d` R times against `hc_mixes_rows` (one launch), 86 a token (two a layer).
* per-row glue run R times (no rows variant yet): `hc_pre_norm_1d` and `hc_post_1d` (86 each a token), `rms_norm_1d` on
  5120 (43), `route_topk_fused` (43).
* routed experts, row-exact pattern: one expert's three one-row `quantized_matmul`s (2-bit, g128) on a distinct streamed
  expert, and the same calls repeated at once on the same expert (a second row that routes to it; its 9.5 MB is then likely
  still in the system cache). Per extra verified row: 40 layers x (6 (1 - f) x streamed + 6 f x repeated), f being the share
  of a row's six experts that an earlier row of the block already uses; f is not known without a routing trace.

Usage:
    cd /Users/hamedprooshani/Projects/deepseek-v41-mac
    PYTHONPATH=src ~/venvs/deepseek-v41/bin/python benchmarks/micro_glue_rows_stream.py [--rows 1,3,5]
"""

from __future__ import annotations

import argparse
from time import perf_counter

import mlx.core as mx

from cachalot.model.bf16_gemv_metal import bf16_gemv_f32
from cachalot.model.decode_fused_metal import hc_mixes_1d, hc_post_1d, hc_pre_norm_1d, rms_norm_1d
from cachalot.model.decode_rows_metal import (
    bf16_gemv_f32_rows,
    hc_mixes_rows,
    hc_post_rows,
    hc_pre_norm_rows,
    rms_norm_rows,
    route_topk_rows,
)
from cachalot.model.router_fused_metal import route_topk_fused

L, HC, H = 40, 4, 5120


def chained(fn, n: int, reps: int = 5) -> float:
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


def flat(out):
    return out if isinstance(out, mx.array) else [a for a in (out if isinstance(out, (tuple, list)) else out.__dict__.values()) if isinstance(a, mx.array)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,3,5")
    args = ap.parse_args()
    rows_list = [int(r) for r in args.rows.split(",")]
    warm = mx.random.normal((4096, 4096)).astype(mx.bfloat16)
    for _ in range(3):
        chained(lambda i: mx.matmul(warm, warm.T), 8)

    head = mx.random.normal((129280, H)).astype(mx.bfloat16)
    x8 = mx.random.normal((8, H)).astype(mx.bfloat16)
    mx.eval(head, x8)
    one = chained(lambda i: bf16_gemv_f32(x8[0].astype(mx.float32), head), 4)
    cells = [f"R{r} {chained(lambda i: bf16_gemv_f32_rows(x8[:r], head), 4):.3f}" for r in rows_list]
    print(f"head [129280x5120] one row {one:.3f} ms | rows kernel " + " | ".join(cells), flush=True)
    del head

    fns = [(mx.random.normal(((2 + HC) * HC, HC * H)) * 0.01).astype(mx.float32) for _ in range(L)]
    xs = mx.random.normal((8, HC, H)).astype(mx.bfloat16)
    sc = mx.random.uniform(shape=(3,)).astype(mx.float32)
    base = mx.random.normal(((2 + HC) * HC,)).astype(mx.float32)
    mx.eval(*fns, xs, sc, base)
    kw = dict(norm_eps=1e-6, hc_mult=HC, sinkhorn_iters=20, hc_eps=1e-6)
    one = chained(lambda i: list(hc_mixes_1d(xs[0], fns[i], sc, base, **kw)), L)
    cells = [f"R{r} {chained(lambda i: list(hc_mixes_rows(xs[:r], fns[i], sc, base, **kw)), L):.4f}" for r in rows_list]
    print(f"hc mixes one row {one:.4f} ms | rows kernel " + " | ".join(cells) + f"  (x86 a token: one row {86 * one:.2f} ms)", flush=True)

    pre = mx.random.uniform(shape=(HC,)).astype(mx.float32)
    post = mx.random.uniform(shape=(HC,)).astype(mx.float32)
    comb = mx.random.uniform(shape=(HC, HC)).astype(mx.float32)
    nw = mx.random.normal((H,)).astype(mx.bfloat16)
    y = mx.random.normal((H,)).astype(mx.bfloat16)
    gates = [mx.random.normal((384, H)).astype(mx.bfloat16) for _ in range(L)]
    bias = mx.random.normal((384,)).astype(mx.float32)
    mx.eval(pre, post, comb, nw, y, *gates, bias)
    t_pre = chained(lambda i: hc_pre_norm_1d(xs[0], pre, nw, eps=1e-6), L)
    t_post = chained(lambda i: hc_post_1d(y, xs[0], post, comb), L)
    t_norm = chained(lambda i: rms_norm_1d(y, nw, eps=1e-6), L)
    t_router = chained(lambda i: flat(route_topk_fused(y, gates[i], bias)), L)
    glue = 86 * t_pre + 86 * t_post + 43 * t_norm + 43 * t_router
    print(f"per-row glue: hc_pre_norm {t_pre:.4f}, hc_post {t_post:.4f}, rms_norm {t_norm:.4f}, router {t_router:.4f} ms; "
          f"a token {glue:.2f} ms (= the cost of each extra verified row while these run once per row)", flush=True)
    pre8 = mx.random.uniform(shape=(8, HC)).astype(mx.float32)
    post8 = mx.random.uniform(shape=(8, HC)).astype(mx.float32)
    comb8 = mx.random.uniform(shape=(8, HC, HC)).astype(mx.float32)
    y8 = mx.random.normal((8, H)).astype(mx.bfloat16)
    mx.eval(pre8, post8, comb8, y8)
    glue_rows = {}
    for r in rows_list:
        a = chained(lambda i: hc_pre_norm_rows(xs[:r], pre8[:r], nw, eps=1e-6), L)
        b = chained(lambda i: hc_post_rows(y8[:r], xs[:r], post8[:r], comb8[:r]), L)
        c = chained(lambda i: rms_norm_rows(y8[:r], nw, eps=1e-6), L)
        d = chained(lambda i: list(route_topk_rows(y8[:r], gates[i], bias)), L)
        glue_rows[r] = 86 * a + 86 * b + 43 * c + 43 * d
        print(f"  rows kernels R{r}: hc_pre_norm {a:.4f}, hc_post {b:.4f}, rms_norm {c:.4f}, router {d:.4f} ms; a token {glue_rows[r]:.2f} ms",
              flush=True)
    r0 = rows_list[0]
    for r in rows_list[1:]:
        print(f"  glue with rows kernels: +{(glue_rows[r] - glue_rows[r0]) / (r - r0):.2f} ms a verified row (R{r})")

    n_exp = 120
    q = []
    for _ in range(n_exp):
        e = []
        for shape in ((2304, H), (H, 2304), (2304, H)):
            w = mx.random.normal(shape).astype(mx.bfloat16)
            wq, s, b = mx.quantize(w, group_size=128, bits=2)
            e.append((wq, s.astype(mx.bfloat16), b.astype(mx.bfloat16)))
        q.append(e)
        mx.eval(*[a for t in e for a in t])
    kwq = dict(transpose=True, group_size=128, bits=2)
    xe = mx.random.normal((H,)).astype(mx.bfloat16)
    he = mx.random.normal((2304,)).astype(mx.bfloat16)
    mx.eval(xe, he)

    def expert(i):
        e = q[i % n_exp]
        return [mx.quantized_matmul(xe, *e[0], **kwq), mx.quantized_matmul(xe, *e[2], **kwq), mx.quantized_matmul(he, *e[1], **kwq)]

    def expert_twice(i):
        return expert(i) + expert(i)

    xm = mx.random.normal((8, H)).astype(mx.bfloat16)
    hm = mx.random.normal((8, 2304)).astype(mx.bfloat16)
    mx.eval(xm, hm)

    def expert_m(m):
        def fn(i):
            e = q[i % n_exp]
            return [mx.quantized_matmul(xm[:m], *e[0], **kwq), mx.quantized_matmul(xm[:m], *e[2], **kwq),
                    mx.quantized_matmul(hm[:m], *e[1], **kwq)]
        return fn

    multi = {m: chained(expert_m(m), n_exp) for m in (1, 2, 3, 4)}
    print("routed expert through MLX multi-row qmm, streamed: " + ", ".join(f"M={m} {t:.4f} ms" for m, t in multi.items()), flush=True)
    for f in (0.0, 0.25, 0.5):
        # an extra row brings 6 (1 - f) new experts (one row each) and adds a row to 6 f experts already in the block
        per_row = 40 * (6 * (1 - f) * multi[1] + 6 * f * (multi[2] - multi[1]))
        print(f"  overlap f = {f:.2f}: +{per_row:.2f} ms a verified row (MLX multi-row)")
    streamed = chained(expert, n_exp)
    twice = chained(expert_twice, n_exp)
    repeat = twice - streamed
    print(f"routed expert, one row: streamed {streamed:.4f} ms, repeated at once {repeat:.4f} ms", flush=True)
    for f in (0.0, 0.25, 0.5):
        per_row = 40 * (6 * (1 - f) * streamed + 6 * f * repeat)
        print(f"  overlap f = {f:.2f}: +{per_row:.2f} ms a verified row (row-exact, one-row calls)")


if __name__ == "__main__":
    main()
