"""
What the per-token KV concatenations in DeepSeek's reuse-attention decode cost, against the context length.

`compressed_attention_decode_reuse` (30 layers: `profile_decode_gpu.py`'s "compressed reuse attention" row) rebuilds two buffers every decode token:

    updated_window_cache = concatenate([ring[:slot], new_row, ring[slot + 1:]])          # 128 x 512 bf16
    attention_kv         = concatenate([updated_window_cache, compressed_kv[:pos // 2]])  # grows with the context

and then runs the fused one-row sparse kernel over `attention_kv`. A kernel that reads the ring and the compressed rows in
place would compute the same values from the same bytes (bit-identical) and skip both copies. This prices that on
synthetic tensors at the real shapes (64 heads, head_dim 512, window 128, compress ratio 2, top-k 512): no model load,
under 1 GiB of memory. GPU time per launch is the median of five chained runs of 40 launches (as `profile_attention_reuse.py`
measures), so a ~0.15 ms eval floor does not hide it.

Usage:
    cd /Users/hamedprooshani/Projects/deepseek-v41-mac
    PYTHONPATH=src ~/venvs/deepseek-v41/bin/python benchmarks/micro_attn_kv_concat.py [--contexts 2048,8192,25000,65536]

Recorded in docs/RESEARCH-SWEEP-2026-11-29.md section 2 (0.85.7).
"""

from __future__ import annotations

import argparse
import random
from time import perf_counter

import mlx.core as mx

from cachalot.model import decode_fused_metal as dfm
from cachalot.model.sparse_attn_mlx import get_window_topk_idxs

N_HEADS, HEAD_DIM, WINDOW, RATIO, TOPK, REUSE_LAYERS = 64, 512, 128, 2, 512, 30


def chained(fn, n: int = 40, reps: int = 5) -> float:
    """Median GPU ms per launch over `reps` chains of `n` launches in one lazy graph."""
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
    ap.add_argument("--contexts", default="2048,8192,25000,65536")
    args = ap.parse_args()
    mx.random.seed(0)
    q = mx.random.normal((N_HEADS, HEAD_DIM)).astype(mx.bfloat16)
    sink = mx.random.normal((N_HEADS,)).astype(mx.float32)
    ring = mx.random.normal((WINDOW, HEAD_DIM)).astype(mx.bfloat16)
    row = mx.random.normal((HEAD_DIM,)).astype(mx.bfloat16)
    scale = HEAD_DIM ** -0.5
    for ctx in (int(c) for c in args.contexts.split(",")):
        n = ctx // RATIO
        comp = mx.random.normal((n, HEAD_DIM)).astype(mx.bfloat16)
        top = mx.array(sorted(random.Random(1).sample(range(n), min(TOPK, n))), dtype=mx.int32)
        idx = mx.concatenate([get_window_topk_idxs(WINDOW, seqlen=1, start_pos=ctx), (top + WINDOW)[None]], axis=1)
        mx.eval(comp, idx)
        slot = chained(lambda: mx.concatenate([ring[:5], row[None], ring[6:]], axis=0))
        kv_cat = chained(lambda: mx.concatenate([ring, comp], axis=0))
        akv = mx.concatenate([ring, comp], axis=0)
        mx.eval(akv)
        kernel = chained(lambda: dfm.sparse_attention_decode(q[None], akv, sink, idx, scale))
        both = chained(lambda: dfm.sparse_attention_decode(q[None], mx.concatenate([ring, comp], axis=0), sink, idx, scale))
        print(f"ctx {ctx:6d} ({n:6d} compressed rows): ring slot concat {slot:.4f}, attention_kv concat {kv_cat:.4f}, "
              f"sparse kernel {kernel:.4f}, concat + kernel {both:.4f} ms a layer; "
              f"{REUSE_LAYERS} layers: concatenations {REUSE_LAYERS * (slot + kv_cat):.2f} ms a token", flush=True)


if __name__ == "__main__":
    main()
