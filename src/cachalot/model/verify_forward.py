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
  under budget 0 it can change which experts are dropped (prediction P7 of the record). The store's
  `same_layer_same_walk` is set for the verify, so a layer requested once per row does not start a new walk (which would
  expire every row's finished predictions for the next layer but the last row's). With every layer multi-row (version 2) a
  layer is requested once for all rows; the flag matters for version 1 and the per-row miss-budget path, where an earlier
  row's request for a layer still expires a later row's finished prediction aimed at that layer.

Version 2 (`multi_row=True`, the default): every layer runs all rows in one call (`verify_rows_blocks`: the
multi-row kernels, one router launch and one host sync for all rows, one expert-store request a layer under budget 0 or None,
each distinct expert once on its rows): the 30 reuse layers through `rt._decode_reuse_rows`, the four sources (2, 8, 14,
20) through `rt._decode_source_rows` (compressor, indexer and compressed-cache write still row by row inside, in row order),
the four index-only sources (24, 28, 32, 36) through `rt._decode_index_source_rows` (the candidate-consumer indexer row by
row), layers 0 and 1 (window attention only) through `rt._decode_sliding_rows`. Each row gets its own shared state in and
out; Engram (layers 1 and 14) is applied per row before the rows are stacked; the rows stay stacked between layers. The
final norm runs per row and the BF16 head once for all rows (`rt._final_logits_rows`). Two steps go through MLX with R rows (wo_a, an expert that two
rows chose), so a row can differ from sequential decode in its last bits there; `row_exact=True` runs those one row at a time
and is bit-identical. Version 1 is `multi_row=False`.

A layer kind whose `_decode_*_rows` the runtime lacks runs row by row; a verify of more than `MAX_ROWS` rows or
`CACHALOT_FUSED_DECODE=0` runs version 1 throughout.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

from cachalot.model import text_decode_runtime as tdr
from cachalot.model.sparse_attn_rows_metal import MAX_ROWS
from cachalot.model.spec_rollback import RowState, VerifyCheckpoint, take_checkpoint
from cachalot.model.verify_rows_blocks import reuse_rows_supported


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


def _is_reuse_layer(layer_id: int) -> bool:
    return layer_id > 1 and layer_id not in tdr.SOURCE_LAYERS and layer_id not in tdr.INDEX_ONLY_SOURCE_LAYERS


def verify_rows(rt, token_ids: list[int], *, checkpoint: bool = True, multi_row: bool = True,
                row_exact: bool = False) -> VerifyResult:
    """`verify_rows_impl` under the same guards as `TextDecodeRuntime.decode_token` (hotlist, GPU lock, wired fit)."""
    if getattr(rt, "_deferred", None) is not None:
        raise RuntimeError("finish_decoder() must run before a verify")
    rt._await_hotlist()
    with rt._gpu_lock:
        rt._gpu_busy = True
        try:
            rt._wired_fit()
            return verify_rows_impl(rt, token_ids, checkpoint=checkpoint, multi_row=multi_row, row_exact=row_exact)
        finally:
            from time import perf_counter

            rt._gpu_idle_since = perf_counter()
            rt._gpu_busy = False


def verify_rows_impl(rt, token_ids: list[int], *, checkpoint: bool = True, multi_row: bool = True,
                     row_exact: bool = False) -> VerifyResult:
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

    rows_ok = bool(multi_row and k_rows <= MAX_ROWS and reuse_rows_supported(rt.expert_store))
    rows_fns = {
        "sliding": getattr(rt, "_decode_sliding_rows", None),
        "reuse": getattr(rt, "_decode_reuse_rows", None),
        "source": getattr(rt, "_decode_source_rows", None),
        "index_source": getattr(rt, "_decode_index_source_rows", None),
    }
    stacked = None  # (x [R, hc, dim], pre_mix [R, hc], the per-row slices they were split into)

    def rows_kind(layer_id: int) -> str | None:
        if not rows_ok:
            return None
        if layer_id in (0, 1):
            kind = "sliding"
        elif layer_id in tdr.SOURCE_LAYERS:
            kind = "source"
        elif layer_id in tdr.INDEX_ONLY_SOURCE_LAYERS:
            kind = "index_source"
        elif _is_reuse_layer(layer_id):
            kind = "reuse"
        else:
            return None
        return kind if rows_fns[kind] is not None else None

    def run_rows(layer_id: int, kind: str) -> None:
        nonlocal stacked
        for r in range(k_rows):
            if main_hiddens[r] is not None and layer_id in tdr.MTP_TARGET_LAYERS:
                main_hiddens[r].append(mx.mean(xs[r], axis=0))
            if layer_id in tdr.ENGRAM_LAYER_IDS:
                rt._engram_decode_prefetch = {layer_id: prefetch[r][layer_id]} if layer_id in prefetch[r] else {}
                xs[r] = rt._apply_engram(xs[r], layer_id, hash_rows[r])
        if stacked is not None and all(a is b for a, b in zip(stacked[2], xs + mixes, strict=True)):
            x_rows, mix_rows = stacked[0], stacked[1]
        else:
            x_rows, mix_rows = mx.stack(xs), mx.stack(mixes)
        fn = rows_fns[kind]
        if kind == "sliding":
            x_rows, mix_rows, rt.windows[layer_id], routes = fn(layer_id, x_rows, mix_rows, start_pos, row_exact=row_exact)
        elif kind == "reuse":
            if layer_id in rt.compressor_states or layer_id in rt.compressed_caches:
                raise AssertionError(f"layer {layer_id} is not a plain reuse layer")
            x_rows, mix_rows, rt.windows[layer_id], routes = fn(
                layer_id, x_rows, mix_rows, start_pos, [shared[r][0] for r in range(k_rows)],
                [shared[r][2] for r in range(k_rows)], row_exact=row_exact)
        elif kind == "index_source":
            x_rows, mix_rows, rt.windows[layer_id], routes, out = fn(
                layer_id, x_rows, mix_rows, start_pos, list(shared), row_exact=row_exact)
            for r in range(k_rows):
                shared[r] = out[r]
        else:
            x_rows, mix_rows, rt.windows[layer_id], routes, out = fn(
                layer_id, x_rows, mix_rows, start_pos, list(shared), capture=checkpoint, row_exact=row_exact)
            rt.compressed_caches[layer_id] = out[-1][0]
            for r, (cache, row_shared, copies) in enumerate(out):
                shared[r] = row_shared
                if checkpoint:
                    st = row_states[r]
                    st.compressed_caches[layer_id] = cache
                    if copies is not None:
                        st.compressor_kv[layer_id], st.compressor_score[layer_id] = copies
        for r in range(k_rows):
            xs[r], mixes[r] = x_rows[r], mix_rows[r]
            rt._trace_decode_route(layer_id, start_pos + r, routes[r])
        stacked = (x_rows, mix_rows, list(xs) + list(mixes))

    # Layer 0 and layer 1 (Engram before its block, inside `run`), then 2 .. N_LAYERS - 1 (Engram at 14, inside `run`).
    # The store sees one walk for the whole verify: a layer asked for once per row is not a new token.
    store = getattr(rt, "expert_store", None)
    held = getattr(store, "same_layer_same_walk", None)
    if held is not None:
        store.same_layer_same_walk = True
    try:
        for layer_id in range(tdr.N_LAYERS):
            kind = rows_kind(layer_id)
            if kind is not None:
                run_rows(layer_id, kind)
            else:
                for r in range(k_rows):
                    run(r, layer_id)
    finally:
        if held is not None:
            store.same_layer_same_walk = held

    logits, hiddens, mains = [], [], []
    final_rows = getattr(rt, "_final_logits_rows", None) if rows_ok else None
    if final_rows is not None:
        hiddens, logits = final_rows(xs, mixes)
    else:
        for r in range(k_rows):
            hidden, lg = tdr.final_logits_decode(
                xs[r], mixes[r], rt._global("norm.weight"), rt._global("head.weight"),
                norm_eps=tdr.NORM_EPS, head_chunk_size=rt.head_chunk_size,
            )
            logits.append(lg)
            hiddens.append(hidden)
    for r in range(k_rows):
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
