"""
A decode-shaped speculative verify for DeepSeek: K consecutive positions through the target in one layer-major pass
(`docs/D2-BUDGET0-RECORD.md`, the verify forward). Not wired into the server.

Version 1, the reference: every row runs through the shipped one-row layer helpers (`_decode_layer0`, `_decode_sliding`,
`_decode_source`, `_decode_index_source`, `_decode_reuse`, `_apply_engram`, `final_logits_decode`), layer by layer for all K
rows, so each row computes exactly what `_decode_token_impl` would compute for it in sequence. It reads every weight once per
row and therefore buys no speed; it fixes the orchestration that version 2 keeps while it swaps the per-row calls for the
multi-row kernels (`sparse_attn_rows_metal`, `fp8_gemv_rows_metal`, `decode_rows_metal`, MLX multi-row experts and wo_a).

What a layer-major order has to get right, and how:

* **Per-layer state** (window rings, compressor buffers, compressed caches, indexer K caches) evolves in row order inside each
  layer, exactly as sequential decode would leave it for the next row: nothing to do.
* **Cross-layer published state** (`shared_attn`: compressed KV, index K, top-k, candidates) is written by source layers and
  read by the layers after them, per token. In layer-major order the last row's publication would leak into earlier rows'
  consumer layers, so each row keeps its own copy, installed before and saved after each of its layer calls.
* **Engram prefetch** is held for one token (`_engram_decode_prefetch[layer]`); each row's reads are issued with the shipped
  `_start_decode_engram_prefetch` and that row's dict is installed before its Engram layers.
* **Rollback** (`spec_rollback`): the compressor buffers and compressed caches after row r exist only between row r and row
  r + 1 of a layer, so they are copied there into row r's `RowState`; the shared state is row r's at the end.
* The expert store (residency, predictions) sees the rows in layer-major order. On the exact path that cannot change outputs;
  under budget 0 it can change which experts are dropped (prediction P7 of the record).
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

from cachalot.model import text_decode_runtime as tdr
from cachalot.model.spec_rollback import RowState, VerifyCheckpoint, take_checkpoint


@dataclass
class VerifyResult:
    start_pos: int
    logits: list[mx.array]            # row r: logits after token r, predicting position start_pos + r + 1
    hidden: list[mx.array]
    main_hidden: list[mx.array | None]  # the DSpark target layers' hidden state per row (capture_main_hidden)
    checkpoint: VerifyCheckpoint | None


def _shared(rt):
    sa = rt.shared_attn
    return (sa.compress_kv, sa.index_k, sa.topk_idxs, sa.candidates)


def _install(rt, shared) -> None:
    sa = rt.shared_attn
    sa.compress_kv, sa.index_k, sa.topk_idxs, sa.candidates = shared


def verify_rows(rt, token_ids: list[int], *, checkpoint: bool = True) -> VerifyResult:
    """`verify_rows_impl` under the same guards as `TextDecodeRuntime.decode_token` (hotlist, GPU lock, wired fit)."""
    if getattr(rt, "_deferred", None) is not None:
        raise RuntimeError("finish_decoder() must run before a verify")
    rt._await_hotlist()
    with rt._gpu_lock:
        rt._gpu_busy = True
        try:
            rt._wired_fit()
            return verify_rows_impl(rt, token_ids, checkpoint=checkpoint)
        finally:
            from time import perf_counter

            rt._gpu_idle_since = perf_counter()
            rt._gpu_busy = False


def verify_rows_impl(rt, token_ids: list[int], *, checkpoint: bool = True) -> VerifyResult:
    """
    Feed `token_ids` at positions rt.position .. rt.position + K - 1 (token_ids[0] is the last emitted token, the rest the
    draft) and return each row's logits. Afterwards the runtime stands at position + K, as K `decode_token` calls would leave
    it; with `checkpoint`, `spec_rollback.rollback(rt, result.checkpoint, accepted)` keeps the first `accepted` rows only.
    """
    if getattr(rt, "_deferred", None) is not None:
        raise RuntimeError("finish_decoder() must run before a verify")
    k_rows = len(token_ids)
    if k_rows < 1:
        raise ValueError("at least one row")
    start_pos = rt.position
    if start_pos + k_rows > rt.max_seq_len:
        raise IndexError(f"verify of {k_rows} rows at {start_pos} exceeds max_seq_len={rt.max_seq_len}")

    ckpt = take_checkpoint(rt, k_rows) if checkpoint else None
    row_states = [RowState({}, {}, {}, (None, None, None, None)) for _ in range(k_rows)]

    # Per-token prologue, in token order (Engram's n-gram history must see the tokens in order).
    hash_rows, prefetch, xs, mixes = [], [], [], []
    for token_id in token_ids:
        h = rt.engram_hash.push(token_id)
        hash_rows.append(h)
        rt._start_decode_engram_prefetch(h)
        prefetch.append(dict(rt._engram_decode_prefetch))
        xs.append(tdr.embed_token_decode(token_id, rt._global("embed.weight"), hc_mult=tdr.HC_MULT))
        mixes.append(tdr.make_identity_pre_mix_decode(hc_mult=tdr.HC_MULT))
    rt._engram_decode_prefetch = {}

    shared = [_shared(rt) for _ in range(k_rows)]
    main_hiddens = [[] if rt.capture_main_hidden else None for _ in range(k_rows)]

    def run(r: int, layer_id: int) -> None:
        pos = start_pos + r
        x, pre_mix = xs[r], mixes[r]
        _install(rt, shared[r])
        if main_hiddens[r] is not None and layer_id in tdr.MTP_TARGET_LAYERS:
            main_hiddens[r].append(mx.mean(x, axis=0))
        if layer_id in tdr.ENGRAM_LAYER_IDS:
            rt._engram_decode_prefetch = {layer_id: prefetch[r][layer_id]} if layer_id in prefetch[r] else {}
            x = rt._apply_engram(x, layer_id, hash_rows[r])
        if layer_id == 0:
            x, pre_mix, rt.windows[0], route = rt._decode_layer0(x, pre_mix, pos)
        elif layer_id == 1:
            x, pre_mix, rt.windows[1], route = rt._decode_sliding(1, x, pre_mix, pos)
        elif layer_id in tdr.SOURCE_LAYERS:
            x, pre_mix, rt.windows[layer_id], rt.compressed_caches[layer_id], route, _ = rt._decode_source(
                layer_id, x, pre_mix, pos)
        elif layer_id in tdr.INDEX_ONLY_SOURCE_LAYERS:
            x, pre_mix, rt.windows[layer_id], route, _ = rt._decode_index_source(layer_id, x, pre_mix, pos)
        else:
            x, pre_mix, rt.windows[layer_id], route = rt._decode_reuse(layer_id, x, pre_mix, pos)
        rt._trace_decode_route(layer_id, pos, route)
        xs[r], mixes[r] = x, pre_mix
        shared[r] = _shared(rt)
        if checkpoint:
            st = row_states[r]
            if layer_id in rt.compressor_states:
                c = rt.compressor_states[layer_id]
                st.compressor_kv[layer_id] = mx.array(c.kv_state)
                st.compressor_score[layer_id] = mx.array(c.score_state)
            if layer_id in rt.compressed_caches:
                st.compressed_caches[layer_id] = rt.compressed_caches[layer_id]

    # Layer 0 and layer 1 (Engram before its block, inside `run`), then 2 .. N_LAYERS - 1 (Engram at 14, inside `run`).
    for layer_id in range(tdr.N_LAYERS):
        for r in range(k_rows):
            run(r, layer_id)

    logits, hiddens, mains = [], [], []
    for r in range(k_rows):
        hidden, lg = tdr.final_logits_decode(
            xs[r], mixes[r], rt._global("norm.weight"), rt._global("head.weight"),
            norm_eps=tdr.NORM_EPS, head_chunk_size=rt.head_chunk_size,
        )
        logits.append(lg)
        hiddens.append(hidden)
        mains.append(mx.concatenate(main_hiddens[r], axis=-1) if main_hiddens[r] else None)
    mx.eval(*logits, *hiddens, *(m for m in mains if m is not None))

    _install(rt, shared[-1])
    rt.position = start_pos + k_rows
    rt.tokens.extend(int(t) for t in token_ids)

    if checkpoint:
        for r in range(k_rows):
            st = row_states[r]
            # layers without a compressor or a compressed cache keep the checkpoint's (unchanged) state
            for k in rt.compressor_states:
                st.compressor_kv.setdefault(k, ckpt.before.compressor_kv[k])
                st.compressor_score.setdefault(k, ckpt.before.compressor_score[k])
            for k in rt.compressed_caches:
                st.compressed_caches.setdefault(k, ckpt.before.compressed_caches[k])
            st.shared = shared[r]
            ckpt.rows.append(st)
    return VerifyResult(start_pos=start_pos, logits=logits, hidden=hiddens, main_hidden=mains, checkpoint=ckpt)
