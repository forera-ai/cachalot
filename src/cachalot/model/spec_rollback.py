"""
Rollback of DeepSeek's decode state after a speculative verify (S1c of `docs/D2-BUDGET0-RECORD.md`).

A verify runs K draft positions p0 .. p0 + K - 1 through the target; the first `accepted` of them are kept and the rest must
leave no trace, so that the next decode step sees exactly the state plain sequential decode of the accepted tokens would
have left. Not wired into any decode path yet.

What a decode step changes (`TextDecodeRuntime._decode_token_impl` and the per-layer blocks), and how each part is
rolled back here:

| state | how decode changes it | rollback |
|---|---|---|
| `windows[layer]` (128-row ring) | replaced functionally, row at slot pos % 128 | the K slots are saved before the verify (`window_snapshot`); the rejected rows' slots are written back. A rejected row can overwrite a slot that still holds a key inside the next query's window (Rapid-MLX PR 4987 found exactly this), so this is required. |
| `compressor_states[2/8/14]` kv/score | mutated **in place** at slot pos % 2; pooled when (pos + 1) % 2 == 0 | restored from a copy taken after the last accepted row: a rejected even position overwrites slot 0 that the next odd accepted position pools with. Required. |
| `compressed_caches[layer]` | replaced functionally at row (pos + 1) // ratio - 1 | references after the last accepted row. Every reader is bounded by compress_len = (pos + 1) // ratio, so a rejected row's write sits beyond every bound until the same row is written again; keeping the newest arrays would also be exact. |
| `indexer_states[layer].k_cache` | mutated **in place** at row (pos + 1) // ratio - 1 | none needed, by the same bound (every read is `k_cache[:compress_len]` or an `index_k` checked against it); a copy would cost MBs a round at long contexts. |
| `shared_attn` (compress_kv, index_k, topk_idxs, candidates) | republished by source layers before consumers read them in each token | references after the last accepted row (exact state, although the next token republishes them first). |
| `engram_hash.history`, `tokens`, `position` | one append / +1 a token | truncated to the accepted count. |

Not rolled back, by design: the expert store (residency, predictions, LRU order). On the exact path residency never
changes outputs; under budget 0 it decides which experts are dropped, which is prediction P7's question, not exactness.

The contract is proved on a stand-in runtime in `tests/test_spec_rollback.py` (prediction P9): K steps, a rejection at every
index, rollback, then the continuation must equal plain decode bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx

from cachalot.model.sparse_attn_rows_metal import window_snapshot


@dataclass
class RowState:
    """The small or functional state after one verified row (or before the verify)."""

    compressor_kv: dict[int, mx.array]
    compressor_score: dict[int, mx.array]
    compressed_caches: dict[int, mx.array]
    shared: tuple[mx.array | None, mx.array | None, mx.array | None, mx.array | None]


@dataclass
class VerifyCheckpoint:
    start_pos: int
    n_rows: int
    n_tokens: int
    n_history: int
    ring_snaps: dict[int, mx.array]
    before: RowState
    rows: list[RowState] = field(default_factory=list)


def capture_row(rt) -> RowState:
    """Copy the in-place compressor buffers and hold references to the functional state."""
    sa = rt.shared_attn
    return RowState(
        compressor_kv={k: mx.array(s.kv_state) for k, s in rt.compressor_states.items()},
        compressor_score={k: mx.array(s.score_state) for k, s in rt.compressor_states.items()},
        compressed_caches=dict(rt.compressed_caches),
        shared=(sa.compress_kv, sa.index_k, sa.topk_idxs, sa.candidates),
    )


def take_checkpoint(rt, n_rows: int) -> VerifyCheckpoint:
    """Call before a verify of `n_rows` positions starting at `rt.position`."""
    if getattr(rt, "_deferred", None) is not None:
        raise RuntimeError("finish_decoder() must run before a verify checkpoint")
    window = next(iter(rt.windows.values())).shape[0]
    if not 1 <= n_rows <= window:
        raise ValueError(f"1 <= rows <= {window} required, got {n_rows}")
    ckpt = VerifyCheckpoint(
        start_pos=rt.position,
        n_rows=n_rows,
        n_tokens=len(rt.tokens),
        n_history=len(rt.engram_hash.history),
        ring_snaps={k: window_snapshot(v, rt.position, n_rows) for k, v in rt.windows.items()},
        before=capture_row(rt),
    )
    mx.eval(*ckpt.ring_snaps.values(), *ckpt.before.compressor_kv.values(), *ckpt.before.compressor_score.values())
    return ckpt


def record_row(rt, ckpt: VerifyCheckpoint) -> None:
    """Call after each verified row has updated the state (a batched verify records its rows in order)."""
    if len(ckpt.rows) >= ckpt.n_rows:
        raise RuntimeError("more rows recorded than the checkpoint was taken for")
    ckpt.rows.append(capture_row(rt))


def restore_ring(ring: mx.array, snap: mx.array, start_pos: int, accepted: int) -> mx.array:
    """The ring with the slots of rows accepted .. R - 1 put back to their pre-verify content."""
    window = ring.shape[0]
    n_rows = snap.shape[0]
    if accepted >= n_rows:
        return ring
    slots = mx.array([(start_pos + i) % window for i in range(accepted, n_rows)], dtype=mx.int32)
    out = mx.array(ring)
    out[slots] = snap[accepted:]
    return out


def rollback(rt, ckpt: VerifyCheckpoint, accepted: int) -> None:
    """Leave `rt` as plain decode of the first `accepted` verified tokens would have."""
    if not 0 <= accepted <= ckpt.n_rows:
        raise ValueError(f"accepted must be in 0..{ckpt.n_rows}, got {accepted}")
    if accepted and len(ckpt.rows) < accepted:
        raise RuntimeError(f"{len(ckpt.rows)} rows recorded, {accepted} accepted")
    state = ckpt.rows[accepted - 1] if accepted else ckpt.before

    rt.windows = {k: restore_ring(v, ckpt.ring_snaps[k], ckpt.start_pos, accepted) for k, v in rt.windows.items()}
    for k, s in rt.compressor_states.items():
        # fresh copies: a later in-place slot write must not reach the checkpoint (a second rollback from it stays exact)
        s.kv_state = mx.array(state.compressor_kv[k])
        s.score_state = mx.array(state.compressor_score[k])
    rt.compressed_caches = dict(state.compressed_caches)
    sa = rt.shared_attn
    sa.compress_kv, sa.index_k, sa.topk_idxs, sa.candidates = state.shared
    del rt.tokens[ckpt.n_tokens + accepted:]
    del rt.engram_hash.history[ckpt.n_history + accepted:]
    rt.position = ckpt.start_pos + accepted
