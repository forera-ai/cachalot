"""
S1c (docs/D2-BUDGET0-RECORD.md, prediction P9): after a verify of K rows with a rejection at index j, `spec_rollback.rollback`
must leave the decode state such that continuing from position p0 + j gives bit-identical outputs to plain sequential decode.

The stand-in runtime carries the same state containers as `TextDecodeRuntime` (real `CompressorState`, `IndexerState`,
`SharedAttentionRuntime`, and the real `compressor_forward` for the ratio-2 and ratio-1 compressors) and a decode step that
changes them by the same rules as the real blocks:

* every layer's 128-row window ring: functional write at slot pos % 128, read through `get_window_topk_idxs(pos)`;
* a ratio-2 source layer: compressor slot written in place, pooled at odd positions, the latent written functionally into
  the compressed cache and in place into the indexer K cache at (pos + 1) // 2 - 1, both read as `[:compress_len]`;
* a ratio-1 source layer (as layer 20): a compressed row and an index-K row every position;
* published shared state (compress_kv, index_k, top-k, candidates) read by a consumer layer;
* the Engram n-gram history (one append a token, the last three read).

Each output reads every one of these, so a stale slot, a wrong pooled group or a leftover history entry changes its bits.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from cachalot.model.compressor_mlx import CompressorState, compressor_forward
from cachalot.model.indexer_mlx import IndexerState
from cachalot.model.shared_attention import SharedAttentionRuntime
from cachalot.model.sparse_attn_mlx import get_window_topk_idxs
from cachalot.model.spec_rollback import rollback, record_row, take_checkpoint

W, DIM, D, IDX_D, VOCAB, MAX_LEN = 128, 64, 32, 128, 97, 1024
RING_LAYERS = (0, 2, 3, 20)


class _History:
    def __init__(self) -> None:
        self.history: list[int] = []

    def push(self, token: int) -> None:
        self.history.append(int(token) * 7 % 31)


class StandIn:
    def __init__(self, seed: int = 0) -> None:
        mx.random.seed(seed)
        r = mx.random
        self.emb = r.normal((VOCAB, DIM)).astype(mx.bfloat16)
        self.w_ring = {k: (r.normal((D, DIM)) * 0.2).astype(mx.bfloat16) for k in RING_LAYERS}
        self.c2 = dict(norm_weight=mx.ones((D,), dtype=mx.bfloat16), wkv_weight=r.normal((D, DIM)).astype(mx.bfloat16),
                       wgate_weight=r.normal((D, DIM)).astype(mx.bfloat16))
        self.c1 = dict(norm_weight=mx.ones((D,), dtype=mx.bfloat16), wkv_weight=r.normal((D, DIM)).astype(mx.bfloat16))
        self.w_k = r.normal((IDX_D, D)).astype(mx.bfloat16)
        self.w_q = r.normal((IDX_D, DIM)).astype(mx.bfloat16)
        self.w_attn_q = r.normal((D, DIM)).astype(mx.bfloat16)
        mx.eval(self.emb, *self.w_ring.values(), *self.c2.values(), *self.c1.values(), self.w_k, self.w_q, self.w_attn_q)
        self._deferred = None
        self.position = 0
        self.tokens: list[int] = []
        self.engram_hash = _History()
        self.shared_attn = SharedAttentionRuntime()
        self.windows = {k: mx.zeros((W, D), dtype=mx.bfloat16) for k in RING_LAYERS}
        self.compressed_caches = {2: mx.zeros((MAX_LEN // 2, D), dtype=mx.bfloat16),
                                  20: mx.zeros((MAX_LEN, D), dtype=mx.bfloat16)}
        self.compressor_states = {2: CompressorState.create(max_batch_size=1, compress_ratio=2, head_dim=D)}
        self.indexer_states = {2: IndexerState.create(max_seq_len=MAX_LEN, compress_ratio=2),
                               20: IndexerState.create(max_seq_len=MAX_LEN, compress_ratio=1)}

    # ------------------------------------------------------------------
    def _ring_read(self, layer: int, row: mx.array, q: mx.array, pos: int) -> mx.array:
        ring = self.windows[layer]
        slot = pos % W
        ring = mx.concatenate([ring[:slot], row[None], ring[slot + 1:]], axis=0)  # functional, as the blocks
        self.windows[layer] = ring
        idx = get_window_topk_idxs(W, seqlen=1, start_pos=pos)[0]
        valid = idx >= 0
        keys = ring[mx.maximum(idx, 0)].astype(mx.float32)
        scores = mx.where(valid, keys @ q, -mx.inf)
        return mx.softmax(scores) @ keys

    def _source(self, layer: int, ratio: int, x: mx.array, pos: int) -> tuple[mx.array, mx.array]:
        if ratio == 2:
            latent = compressor_forward(x[None, None], start_pos=pos, compress_ratio=2,
                                        state=self.compressor_states[layer], **self.c2)
        else:
            latent = compressor_forward(x[None, None], start_pos=pos, compress_ratio=1, **self.c1)
        cache = self.compressed_caches[layer]
        kst = self.indexer_states[layer]
        if latent is not None:
            row = (pos + 1) // ratio - 1
            lat = latent.reshape(-1).astype(mx.bfloat16)
            cache = mx.concatenate([cache[:row], lat[None], cache[row + 1:]], axis=0)  # functional
            kst.k_cache[row] = (self.w_k @ lat).astype(mx.bfloat16)                       # in place
        self.compressed_caches[layer] = cache
        clen = (pos + 1) // ratio
        if clen == 0:
            topk = mx.zeros((0,), dtype=mx.int32)
            comp_read = mx.zeros((D,), dtype=mx.float32)
        else:
            iq = (self.w_q @ x).astype(mx.float32)
            iscore = kst.k_cache[:clen].astype(mx.float32) @ iq
            topk = mx.argsort(-iscore)[: min(4, clen)].astype(mx.int32)
            comp_read = cache[:clen][topk].astype(mx.float32).sum(axis=0) + iscore.max()
        sa = self.shared_attn
        sa.compress_kv, sa.index_k, sa.topk_idxs = cache, kst.k_cache, topk
        if ratio == 1:
            sa.candidates = (mx.arange(MAX_LEN) < clen)
        return comp_read, topk

    def decode(self, token: int) -> mx.array:
        pos = self.position
        self.engram_hash.push(token)
        x = self.emb[token]
        q = (self.w_attn_q @ x).astype(mx.float32)
        outs = [self._ring_read(0, (self.w_ring[0] @ x).astype(mx.bfloat16), q, pos)]
        c2, _ = self._source(2, 2, x, pos)
        outs += [c2, self._ring_read(2, (self.w_ring[2] @ x).astype(mx.bfloat16), q, pos)]
        sa = self.shared_attn
        clen2 = (pos + 1) // 2
        consumer = (sa.compress_kv[:clen2][sa.topk_idxs].astype(mx.float32).sum(axis=0) if clen2 else
                    mx.zeros((D,), dtype=mx.float32))
        outs += [consumer, self._ring_read(3, (self.w_ring[3] @ x).astype(mx.bfloat16), q, pos)]
        c20, _ = self._source(20, 1, x, pos)
        cand = sa.candidates[: pos + 1].astype(mx.float32).sum()
        outs += [c20 + cand, self._ring_read(20, (self.w_ring[20] @ x).astype(mx.bfloat16), q, pos)]
        h = self.engram_hash.history[-3:]
        outs.append(mx.array([float(sum((i + 1) * v for i, v in enumerate(h)))] * D, dtype=mx.float32))
        self.position += 1
        self.tokens.append(int(token))
        out = mx.concatenate(outs)
        mx.eval(out, *self.windows.values(), *self.compressed_caches.values(),
                *(s.k_cache for s in self.indexer_states.values()),
                *(a for c in self.compressor_states.values() for a in (c.kv_state, c.score_state)))
        return out


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.view(mx.uint32))


def _plain(tokens: list[int]) -> list[np.ndarray]:
    rt = StandIn()
    return [_bits(rt.decode(t)) for t in tokens]


TOKENS = [int(t) for t in np.random.default_rng(5).integers(0, VOCAB, 400)]
PLAIN = _plain(TOKENS)


def _speculate(start: int, k: int, reject_at: int, *, skip: str | None = None) -> tuple[int, int]:
    """Decode plainly to `start`, verify k draft rows (wrong token at `reject_at`, k = all right), roll back, continue.
    Returns (first continuation position, number of continuation positions compared)."""
    rt = StandIn()
    for t in TOKENS[:start]:
        rt.decode(t)
    ckpt = take_checkpoint(rt, k)
    for i in range(k):
        tok = TOKENS[start + i] if i != reject_at else (TOKENS[start + i] + 1) % VOCAB
        rt.decode(tok)
        record_row(rt, ckpt)
    accepted = min(reject_at, k)
    if skip == "ring":
        import cachalot.model.spec_rollback as sr
        real = sr.restore_ring
        sr.restore_ring = lambda ring, snap, sp, acc: ring
        try:
            rollback(rt, ckpt, accepted)
        finally:
            sr.restore_ring = real
    elif skip == "compressor":
        kept = {kk: (mx.array(s.kv_state), mx.array(s.score_state)) for kk, s in rt.compressor_states.items()}
        rollback(rt, ckpt, accepted)
        for kk, (kv, sc) in kept.items():
            rt.compressor_states[kk].kv_state, rt.compressor_states[kk].score_state = kv, sc
    else:
        rollback(rt, ckpt, accepted)
    assert rt.position == start + accepted and len(rt.tokens) == start + accepted
    first = start + accepted
    end = min(first + 140, len(TOKENS))   # past a full ring turn, so every restored slot is read again
    for p in range(first, end):
        if not np.array_equal(_bits(rt.decode(TOKENS[p])), PLAIN[p]):
            return first, -1
    return first, end - first


@pytest.mark.parametrize("start", [130, 131, 200, 255])
@pytest.mark.parametrize("k", [1, 2, 4, 5, 8])
def test_rejection_at_every_index_matches_plain_decode(start: int, k: int) -> None:
    for j in range(k + 1):   # j == k: every row accepted (the wrong token is never injected)
        first, n = _speculate(start, k, j)
        assert n > 0, f"start {start}, k {k}, reject at {j}: continuation from {first} differs from plain decode"


def test_verify_before_window_fills() -> None:
    for j in range(5):
        assert _speculate(40, 5, j)[1] > 0


def test_two_rounds_from_one_sequence() -> None:
    rt = StandIn()
    for t in TOKENS[:150]:
        rt.decode(t)
    pos = 150
    for k, j in ((4, 1), (5, 3)):
        ckpt = take_checkpoint(rt, k)
        for i in range(k):
            rt.decode(TOKENS[pos + i] if i != j else (TOKENS[pos + i] + 3) % VOCAB)
            record_row(rt, ckpt)
        rollback(rt, ckpt, j)
        pos += j
    for p in range(pos, pos + 130):
        assert np.array_equal(_bits(rt.decode(TOKENS[p])), PLAIN[p])


@pytest.mark.parametrize("skip", ["ring", "compressor"])
def test_controls_detect_a_missing_restore(skip: str) -> None:
    # Without the ring restore, or with the rejected rows' compressor slots left in place, some rejection index must
    # break the continuation: otherwise the test above could not see the defect it guards against.
    broken = any(_speculate(start, 4, j, skip=skip)[1] < 0 for start in (130, 131) for j in range(4))
    assert broken, f"skipping the {skip} restore went unnoticed"
