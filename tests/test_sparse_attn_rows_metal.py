"""
S1a (docs/D2-BUDGET0-RECORD.md, prediction P1): every row of the multi-row in-place sparse-attention kernel must be
bit-identical to the shipped one-row kernel run at that row's position over the buffer the decode path concatenates.

The reference for row r is built the way `compressed_attention_decode_reuse` builds it one token at a time: the ring with the
chunk's rows 0..r written, the compressed KV cut to that row's length, and the index row `window idxs | compressed top-k + W`.
"""

from __future__ import annotations

import random

import mlx.core as mx
import numpy as np
import pytest

from cachalot.model.decode_fused_metal import sparse_attention_decode_1d
from cachalot.model.sparse_attn_mlx import get_window_topk_idxs
from cachalot.model.sparse_attn_rows_metal import (
    pad_index_rows,
    sparse_attention_decode_rows,
    window_snapshot,
)

H, D, W, RATIO = 64, 512, 128, 2


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.view(mx.uint16))


def _case(start: int, rows: int, topk: int, seed: int, ratio: int = RATIO):
    rng = random.Random(seed)
    mx.random.seed(seed)
    ring0 = mx.random.normal((W, D)).astype(mx.bfloat16)
    new_rows = mx.random.normal((rows, D)).astype(mx.bfloat16)
    q = mx.random.normal((rows, H, D)).astype(mx.bfloat16)
    sink = mx.random.normal((H,)).astype(mx.float32)
    last = start + rows - 1
    n_comp = (last + 1) // ratio
    comp = mx.random.normal((max(n_comp, 1), D)).astype(mx.bfloat16)

    # ring after each row's write, and after the whole chunk
    states = []
    ring = ring0
    for i in range(rows):
        slot = (start + i) % W
        ring = mx.concatenate([ring[:slot], new_rows[i][None], ring[slot + 1:]], axis=0)
        states.append(ring)
    ring_after = states[-1]

    idx_rows, refs = [], []
    for r in range(rows):
        pos = start + r
        clen = (pos + 1) // ratio
        widx = get_window_topk_idxs(W, seqlen=1, start_pos=pos)[0]
        if clen > 0 and topk > 0:
            chosen = sorted(rng.sample(range(clen), min(topk, clen)))
            cidx = mx.array(chosen, dtype=mx.int32) + W
            row_idx = mx.concatenate([widx, cidx])
            kv = mx.concatenate([states[r], comp[:clen]], axis=0)
        else:
            row_idx = widx
            kv = states[r]
        idx_rows.append(row_idx)
        refs.append(sparse_attention_decode_1d(q[r], kv, sink, row_idx, D ** -0.5))
    snap = window_snapshot(ring0, start, rows)
    out = sparse_attention_decode_rows(
        q, ring_after, snap, comp if n_comp > 0 else comp[:0], sink, pad_index_rows(idx_rows), D ** -0.5,
        start_pos=start,
    )
    mx.eval(out, *refs)
    return out, refs


@pytest.mark.parametrize("rows", [1, 2, 5, 8])
@pytest.mark.parametrize("start", [1, 5, 120, 125, 300, 1001])
def test_rows_bit_identical_to_one_row_kernel(rows: int, start: int) -> None:
    out, refs = _case(start, rows, topk=512, seed=start * 10 + rows)
    for r in range(rows):
        assert np.array_equal(_bits(out[r]), _bits(refs[r])), f"row {r} of {rows} at start {start} differs"


def test_chunk_from_position_zero() -> None:
    out, refs = _case(0, 4, topk=512, seed=7)
    for r in range(4):
        assert np.array_equal(_bits(out[r]), _bits(refs[r]))


def test_without_compressed_rows() -> None:
    out, refs = _case(200, 5, topk=0, seed=11)
    for r in range(5):
        assert np.array_equal(_bits(out[r]), _bits(refs[r]))


def test_ragged_topk_and_more_than_1024_keys() -> None:
    # later rows see one more compressed row; 128 + 1000 keys exercises the max_keys > 1024 template
    out, refs = _case(4097, 6, topk=1000, seed=13)
    for r in range(6):
        assert np.array_equal(_bits(out[r]), _bits(refs[r]))


def test_more_than_eight_rows_is_refused() -> None:
    with pytest.raises(ValueError):
        sparse_attention_decode_rows(
            mx.zeros((9, H, D), dtype=mx.bfloat16), mx.zeros((W, D), dtype=mx.bfloat16),
            mx.zeros((9, D), dtype=mx.bfloat16), mx.zeros((1, D), dtype=mx.bfloat16), mx.zeros((H,)),
            mx.zeros((9, 4), dtype=mx.int32), 1.0, start_pos=0,
        )


def test_snapshot_matters() -> None:
    # Without the snapshot (ring after the write passed as snap), early rows read keys of later positions and differ.
    start, rows = 300, 8
    mx.random.seed(3)
    ring0 = mx.random.normal((W, D)).astype(mx.bfloat16)
    new_rows = mx.random.normal((rows, D)).astype(mx.bfloat16)
    q = mx.random.normal((rows, H, D)).astype(mx.bfloat16)
    sink = mx.random.normal((H,)).astype(mx.float32)
    ring = ring0
    for i in range(rows):
        slot = (start + i) % W
        ring = mx.concatenate([ring[:slot], new_rows[i][None], ring[slot + 1:]], axis=0)
    idx = pad_index_rows([get_window_topk_idxs(W, seqlen=1, start_pos=start + r)[0] for r in range(rows)])
    good = sparse_attention_decode_rows(q, ring, window_snapshot(ring0, start, rows), mx.zeros((0, D), dtype=mx.bfloat16),
                                        sink, idx, D ** -0.5, start_pos=start)
    bad = sparse_attention_decode_rows(q, ring, window_snapshot(ring, start, rows), mx.zeros((0, D), dtype=mx.bfloat16),
                                       sink, idx, D ** -0.5, start_pos=start)
    mx.eval(good, bad)
    assert not np.array_equal(_bits(good[0]), _bits(bad[0]))
    assert np.array_equal(_bits(good[rows - 1]), _bits(bad[rows - 1]))  # the last row needs no old key
