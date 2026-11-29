"""
Verify forward version 2 priced on synthetic layers (docs/D2-BUDGET0-RECORD.md): the wall time of one DeepSeek layer for R
rows, version 1 (R one-row block calls, one host sync each) against version 2 (the `verify_rows_blocks` block, one sync for
all rows; default MLX multi-row and `row_exact`). `--kind reuse` (30 layers), `source` (2, 8, 14: compressor, indexer and
compressed-cache write per row inside), `index_source` (24-36: candidate-consumer indexer per row inside) or
`sliding` (0, 1).

Synthetic weights at the real shapes (random E4M3 trunk, BF16 wo_a, 2-bit g128 affine experts), `--layers` distinct copies
chained in one pass so the trunk streams from DRAM (one copy would sit in the system cache), every expert resident (a fake
store, miss budget None: no drops), position 1000, compress ratio 2. Host graph building is included: it is part of the wall.
~0.45 GB a layer copy; no model load.

Usage:
    cd /Users/hamedprooshani/Projects/deepseek-v41-mac
    PYTHONPATH=src:tests ~/venvs/deepseek-v41/bin/python benchmarks/micro_verify_rows_v2.py [--kind reuse|source|index_source|sliding] [--rows 1,2,3,4,5] [--layers 6]
"""

from __future__ import annotations

import argparse
import types
from time import perf_counter

import mlx.core as mx

import test_verify_rows_blocks as t
from cachalot.model.block_compressed_index_source import compressed_index_source_block_decode
from cachalot.model.block_compressed_reuse import compressed_reuse_block_decode
from cachalot.model.block_compressed_source import compressed_source_block_decode
from cachalot.model.block_sliding_window import sliding_window_block_decode
from cachalot.model.shared_attention import SharedAttentionRuntime
from cachalot.model.verify_rows_blocks import (
    compressed_index_source_block_rows,
    compressed_reuse_block_rows,
    compressed_source_block_rows,
    sliding_window_block_rows,
)

COUNT = {"reuse": 30, "source": 3, "index_source": 4, "sliding": 2}


def layer_copy(i: int) -> dict:
    w = dict(t.weights._get_wrapped_function()())
    if i:  # distinct buffers (same values): no two copies share memory
        w = {k: (v + 0 if isinstance(v, mx.array) else v) for k, v in w.items()}
        mx.eval(*[v for v in w.values() if isinstance(v, mx.array)])
    layer = t.LAYER + i
    w["expert_index"] = {(layer, e): types.SimpleNamespace(layer=layer, expert=e) for e in range(t.N_EXPERTS)}
    store = t.FakeStore(None, set())
    for e in range(t.LIVE_EXPERTS):
        store.expert(layer, e)
    w["expert_store"] = store
    return w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,2,3,4,5")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--kind", default="reuse", choices=sorted(COUNT))
    args = ap.parse_args()
    rows_list = [int(r) for r in args.rows.split(",")]
    kind = args.kind
    ratio = 1 if kind == "index_source" else 2
    start, max_rows = 1000, max(rows_list)
    layers = [layer_copy(i) for i in range(args.layers)]
    x, pre, ring, ckvs, topks = t._inputs(start, max_rows, ratio, seed=1)
    sw = t.source_weights._get_wrapped_function()()
    index_k = mx.random.normal((t.MAX_POS, t.IDX_D)).astype(mx.bfloat16)
    cands = mx.random.uniform(shape=(t.MAX_POS,)) > 0.3
    iw = {k: sw[k] for k in ("indexer_weights_proj_weight", "indexer_wq_b_weight", "indexer_wq_b_scales")}
    # source layers: their own compressed cache, compressor and indexer state per layer copy (state only moves in place)
    states = [t._source_state(start, ratio, seed=i) for i in range(args.layers)] if kind == "source" else None

    def v1(rows: int):
        outs = []
        for i, w in enumerate(layers):
            rg = ring
            for r in range(rows):
                sa = SharedAttentionRuntime()
                sa.compress_kv, sa.index_k, sa.topk_idxs, sa.candidates = ckvs[r], index_k, topks[r], cands
                kw = dict(start_pos=start + r, pre_mix=pre[r], compress_ratio=ratio, window_cache=rg, shared_attn=sa)
                if kind == "sliding":
                    y, _, rg, _ = sliding_window_block_decode(t.LAYER + i, x[r], start_pos=start + r, pre_mix=pre[r],
                                                              window_cache=rg, **w)
                elif kind == "reuse":
                    y, _, rg, _ = compressed_reuse_block_decode(t.LAYER + i, x[r], **kw, **w)
                elif kind == "index_source":
                    y, _, rg, _, _ = compressed_index_source_block_decode(t.LAYER + i, x[r], **kw, index_topk=512, **w, **iw)
                else:
                    cache, ind, comp, _ = states[i]
                    y, _, rg, _, _, _ = compressed_source_block_decode(
                        t.LAYER + i, x[r], **kw, compressed_cache=cache, compressor_state=comp, indexer_state=ind,
                        index_topk=512, **w, **sw)
                outs.append(y)
        return outs

    def v2(rows: int, exact: bool):
        outs = []
        for i, w in enumerate(layers):
            kw = dict(start_pos=start, pre_mix=pre[:rows], compress_ratio=ratio, window_cache=ring, row_exact=exact)
            shared = [(ckvs[r], index_k, topks[r], cands) for r in range(rows)]
            if kind == "sliding":
                y = sliding_window_block_rows(t.LAYER + i, x[:rows], start_pos=start, pre_mix=pre[:rows], window_cache=ring,
                                              row_exact=exact, **w)[0]
            elif kind == "reuse":
                y = compressed_reuse_block_rows(t.LAYER + i, x[:rows], compress_kvs=ckvs[:rows], topks=topks[:rows],
                                                **kw, **w)[0]
            elif kind == "index_source":
                y = compressed_index_source_block_rows(t.LAYER + i, x[:rows], shared=shared, index_topk=512, **kw, **w,
                                                       **iw)[0]
            else:
                cache, ind, comp, _ = states[i]
                y = compressed_source_block_rows(t.LAYER + i, x[:rows], compressed_cache=cache, compressor_state=comp,
                                                 indexer_state=ind, shared=shared, index_topk=512, **kw, **w, **sw)[0]
            outs.append(y)
        return outs

    def timed(fn) -> float:
        runs = []
        for _ in range(args.reps):
            mx.eval(fn())
            mx.synchronize()
            t0 = perf_counter()
            mx.eval(fn())
            mx.synchronize()
            runs.append((perf_counter() - t0) / args.layers * 1e3)
        runs.sort()
        return runs[len(runs) // 2]

    res = {}
    for rows in rows_list:
        res[rows] = (timed(lambda: v1(rows)), timed(lambda: v2(rows, False)), timed(lambda: v2(rows, True)))
        a, b, c = res[rows]
        print(f"R{rows}: a layer v1 {a:.3f} ms | v2 MLX multi-row {b:.3f} ms | v2 row_exact {c:.3f} ms", flush=True)
    r0 = rows_list[0]
    n = COUNT[kind]
    for rows in rows_list[1:]:
        per = [(res[rows][j] - res[r0][j]) / (rows - r0) for j in range(3)]
        print(f"  per extra row (R{r0}->R{rows}), a layer: v1 {per[0]:.3f} | v2 {per[1]:.3f} | v2 row_exact {per[2]:.3f} ms;"
              f" x{n} {kind} layers: v1 {n * per[0]:.2f} | v2 {n * per[1]:.2f} | row_exact {n * per[2]:.2f} ms")


if __name__ == "__main__":
    main()
