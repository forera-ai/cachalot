"""
Multi-row blocks for the speculative verify, version 2 (`docs/D2-BUDGET0-RECORD.md`, the verify forward): the DeepSeek
compressed-attention reuse layer (`block_compressed_reuse.compressed_reuse_block_decode`) for R consecutive positions at once,
and its MoE (`moe_layer_metal.moe_layer_forward`) for R rows. Not wired into the server; `verify_forward` calls them.

Row exactness. Every own kernel used here is the multi-row twin of the one-row kernel the shipped block runs and is
bit-identical row by row (`decode_rows_metal`, `fp8_gemv_rows_metal`, `sparse_attn_rows_metal`). Two steps go through MLX with R
rows instead (Hamed's decision, 2026-11-29, "Use MLX multi-row"): the grouped wo_a matmul (R columns) and a routed expert that
two or more rows of the block chose (one `quantized_matmul` over those rows). MLX does not promise that a row of a multi-row
product equals the one-row product, so a row can differ in its last bits there; with one row per expert and R = 1 the
calls are the one-row ones.

The reuse attention, per row r at position p = start_pos + r, as the shipped block computes it:

* hc mixes, hc pre-norm, the fused q/kv FP8 projection, q norm, wq_b: one multi-row call each;
* RoPE on q and on the window KV with the row's own cos/sin (`rope_apply_rows`), KV norm, the FP8 round trip of the KV
  (32-value blocks: flattening rows keeps them whole);
* the window ring: the R slots the chunk overwrites are snapshotted first (`window_snapshot`), then written in row order;
  `sparse_attention_decode_rows` reads each row's keys as its own one-row step would have seen them;
* compressed KV: each row reads its own `[:compress_len]` bound of the latest published compressed cache (the last row's:
  compressed rows below a row's bound are final once written, so every earlier row sees the same values there), through
  the row's own top-k;
* inverse RoPE, wo_a (MLX, R columns), wo_b, hc post.

The MoE for R rows:

* one router launch for all rows (`route_topk_rows`), the next layer's predictions likewise, one host sync for all of them;
* the expert store is asked once for the whole layer when the miss budget is 0 or None (the drops are then the same as R
  one-row requests: budget 0 drops every expert that is neither resident nor in flight, None loads all), and once per row in
  row order otherwise (a per-row budget); each row's drops rescale that row's weights exactly as the shipped path does;
* every distinct expert runs once on the rows that chose it; each row then sums its experts' outputs in its own route order
  (padding with exact zeros where a row kept fewer);
* the shared expert through `fp8_linear_rows`.

The shipped compiled MoE trace and the fused FP4 path have no multi-row form here: an FP4 bank or
`CACHALOT_PRELAUNCH_SHARED` runs `moe_layer_forward` once per row instead (`moe_rows_supported`).
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from cachalot.model import decode_fused_metal as _dfm
from cachalot.model.attention_qkv_fusion import _fused_wqkv
from cachalot.model.decode_rows_metal import (
    hc_mixes_rows,
    hc_post_rows,
    hc_pre_norm_rows,
    rms_norm_rows,
    rope_apply_rows,
    route_topk_rows,
)
from cachalot.model.compressor_mlx import compressor_forward
from cachalot.model.fp4_act_mlx import fp4_act_roundtrip_mlx
from cachalot.model.fp8_fused_metal import act_quant_o
from cachalot.model.fp8_fused_metal import fp8_roundtrip_fused as fp8_roundtrip_activation_mlx
from cachalot.model.fp8_gemv_rows_metal import fp8_linear_rows
from cachalot.model.indexer_mlx import (
    IndexerDecodeResult,
    indexer_decode_base,
    indexer_decode_candidate_consumer,
    indexer_decode_candidate_source,
)
from cachalot.model.norm_rope_mlx import apply_rotary_emb
from cachalot.model.router_mlx import RouterResult
from cachalot.model.shared_expert_metal import _fused_w13
from cachalot.model.sparse_attn_mlx import get_window_topk_idxs
from cachalot.model.sparse_attn_rows_metal import (
    MAX_ROWS,
    pad_index_rows,
    sparse_attention_decode_rows,
    window_snapshot,
)


def moe_rows_supported(expert_store) -> bool:
    """The multi-row MoE reproduces the shipped affine-bank path; anything else runs one row at a time."""
    from cachalot.model import moe_layer_metal as _moe

    fmt = getattr(expert_store, "format", None)
    return bool(_dfm.FUSED_DECODE and fmt is not None and fmt.kind == "affine" and not _moe.PRELAUNCH_SHARED)


def reuse_rows_supported(expert_store) -> bool:
    """The multi-row reuse attention needs the fused one-row kernels it mirrors (CACHALOT_FUSED_DECODE, the default)."""
    return bool(_dfm.FUSED_DECODE)


# ------------------------------------------------------------------------------------------------------------------
# MoE
# ------------------------------------------------------------------------------------------------------------------
def _kept_experts(expert_ids, router_weights, experts):
    """The shipped drop rule for one row: (kept experts, their weights as the fp32 values the shipped path multiplies by)."""
    if any(e is None for e in experts):
        kept = [i for i, e in enumerate(experts) if e is not None]
        total = sum(router_weights)
        kept_sum = sum(router_weights[i] for i in kept) or 1.0
        return [experts[i] for i in kept], [router_weights[i] * total / kept_sum for i in kept]
    return list(experts), list(router_weights)


@lru_cache(maxsize=None)
def _expert_out(bits: int, group_size: int, swiglu_limit: float):
    """One affine expert on xe [m, hidden] (or one row [hidden]) with per-row weight w ([m, 1] or a scalar): the shipped
    `expert_affine.topk_core` arithmetic for one expert, traced (MLX keeps one trace per input shape, so m = 1 .. 8)."""
    kw = {"transpose": True, "group_size": group_size, "bits": bits}

    def fn(xe, w, w1, s1, b1, w2, s2, b2, w3, s3, b3):
        gate = mx.quantized_matmul(xe, w1, s1, b1, **kw).astype(mx.bfloat16).astype(mx.float32)
        up = mx.quantized_matmul(xe, w3, s3, b3, **kw).astype(mx.bfloat16).astype(mx.float32)
        if swiglu_limit > 0:
            up = mx.clip(up, -swiglu_limit, swiglu_limit)
            gate = mx.minimum(gate, swiglu_limit)
        h = (nn.silu(gate) * up * w).astype(mx.bfloat16)
        return mx.quantized_matmul(h, w2, s2, b2, **kw).astype(mx.bfloat16).astype(mx.float32)

    return mx.compile(fn)


def moe_rows_forward(
    xs: mx.array,
    *,
    layer_id: int,
    gate_weight: mx.array,
    gate_bias: mx.array,
    expert_index,
    expert_store,
    shared_w1: mx.array,
    shared_w1_scales: mx.array,
    shared_w2: mx.array,
    shared_w2_scales: mx.array,
    shared_w3: mx.array,
    shared_w3_scales: mx.array,
    topk: int = 6,
    gate_temp: float = 1.0,
    route_scale: float = 1.5,
    swiglu_limit: float = 10.0,
    row_exact: bool = False,
) -> tuple[mx.array, list[RouterResult]]:
    """xs [R, hidden] bf16 -> ([R, hidden] bf16, per-row RouterResult); row r is `moe_layer_forward(xs[r], ...)` (module
    docstring for where it may differ). `row_exact` runs every (row, expert) pair as its own one-row product, which makes
    every row bit-identical to the one-row path at the price of reading a shared expert once per row."""
    from cachalot.model import moe_layer_metal as _moe

    n_rows, hidden = xs.shape
    if not 1 <= n_rows <= MAX_ROWS:
        raise ValueError(f"1 <= rows <= {MAX_ROWS} required, got {n_rows}")
    if not moe_rows_supported(expert_store):
        outs, routes = [], []
        for r in range(n_rows):
            y, route = _moe.moe_layer_forward(
                xs[r], layer_id=layer_id, gate_weight=gate_weight, gate_bias=gate_bias, expert_index=expert_index,
                expert_store=expert_store, shared_w1=shared_w1, shared_w1_scales=shared_w1_scales, shared_w2=shared_w2,
                shared_w2_scales=shared_w2_scales, shared_w3=shared_w3, shared_w3_scales=shared_w3_scales, topk=topk,
                gate_temp=gate_temp, route_scale=route_scale, norm_topk_prob=True, swiglu_limit=swiglu_limit,
            )
            outs.append(y)
            routes.append(route)
        return mx.stack(outs), routes

    indices, weights, scores = route_topk_rows(xs, gate_weight, gate_bias, topk=topk, gate_temp=gate_temp,
                                               route_scale=route_scale)
    routes = [RouterResult(indices=indices[r], weights=weights[r], scores=scores[r]) for r in range(n_rows)]

    predicted = []
    pred_tracer = getattr(expert_store, "pred_tracer", None)
    gates = expert_store.decode_gates if _moe.PREDICT_TOPK > 0 else None
    if gates:
        for ahead in range(_moe.PREDICT_LEAD, _moe.PREDICT_LEAD + _moe.PREDICT_AHEAD):
            nxt = layer_id + ahead
            if nxt in gates:
                w_next, b_next = gates[nxt]
                p_idx, p_w, _ = route_topk_rows(xs, w_next, b_next, topk=_moe.PREDICT_TOPK)
                predicted.append((nxt, p_idx, p_w))

    sub_tau = getattr(expert_store, "decode_substitute_tau", None)
    # one sync for every row's routing and predictions
    mx.eval(indices, weights, *([scores] if sub_tau is not None else []),
            *[a for _, p_idx, p_w in predicted for a in (p_idx, p_w)])

    ids_h = indices.tolist()
    w_h = weights.tolist()
    pred_h = [(nxt, p_idx.tolist(), p_w.tolist()) for nxt, p_idx, p_w in predicted]
    if pred_tracer is not None:
        for r in range(n_rows):
            for nxt, p_idx, p_w in pred_h:
                pred_tracer.record_predicted(layer_id, nxt, p_idx[r], p_w[r])

    if sub_tau is not None:
        import numpy as np

        from cachalot.model.decode_substitution import plan_substitution, ranked_candidates

        selection = np.array(scores) + np.array(gate_bias.astype(mx.float32))[None, :]
        for r in range(n_rows):
            ids_h[r], replaced = plan_substitution(
                ids_h[r], w_h[r],
                ranked_candidates(selection[r], ids_h[r], getattr(expert_store, "decode_substitute_ranks", 4)),
                lambda e: expert_store.is_cached((layer_id, e)),
                sub_tau,
            )
            expert_store.substituted_experts += replaced

    def entries_of(ids):
        out = []
        for expert_id in ids:
            entry = expert_index.get((layer_id, int(expert_id)))
            if entry is None:
                raise KeyError(f"Missing routed expert layer={layer_id}, expert={expert_id}")
            out.append(entry)
        return out

    def prefetch_of(rows):
        seen, out = set(), []
        for nxt, p_idx, _ in pred_h if _moe.PREDICT_SUBMIT else ():
            for r in rows:
                for e in reversed(p_idx[r]):  # strongest first, as the shipped path
                    entry = expert_index.get((nxt, int(e)))
                    if entry is not None and (nxt, int(e)) not in seen:
                        seen.add((nxt, int(e)))
                        out.append(entry)
        return out

    row_entries = [entries_of(ids_h[r]) for r in range(n_rows)]
    miss_budget = getattr(expert_store, "decode_miss_budget", None)
    if miss_budget is None or miss_budget == 0:
        flat = [e for ents in row_entries for e in ents]
        got = expert_store.get_many(flat, max_misses=miss_budget, priorities=[w for ws in w_h for w in ws],
                                    prefetch=prefetch_of(range(n_rows)) or None)
        row_experts = [got[r * topk:(r + 1) * topk] for r in range(n_rows)]
    else:
        row_experts = [expert_store.get_many(row_entries[r], max_misses=miss_budget, priorities=w_h[r],
                                             prefetch=prefetch_of([r]) or None) for r in range(n_rows)]

    kept = [_kept_experts(ids_h[r], w_h[r], row_experts[r]) for r in range(n_rows)]

    # distinct experts, each on the rows that chose it (rows in order)
    fmt = expert_store.format
    from cachalot.model.expert_affine import slot_views

    by_key: dict = {}
    where: list[list[tuple]] = [[] for _ in range(n_rows)]  # row r's i-th kept expert: (key, its row index in by_key)
    for r, (experts, ws) in enumerate(kept):
        for e, w in zip(experts, ws, strict=True):
            entry = by_key.setdefault(e.key, (e, [], []))
            where[r].append((e.key, len(entry[1])))
            entry[1].append(r)
            entry[2].append(w)
    xb = xs.astype(mx.bfloat16)
    expert_out = _expert_out(fmt.bits, fmt.group_size, float(swiglu_limit))

    if row_exact:
        rows_out = []
        for r, (experts, ws) in enumerate(kept):
            acc = mx.zeros((hidden,), dtype=mx.float32)
            w_arr = mx.array(ws, dtype=mx.float32)
            for i, e in enumerate(experts):
                acc = acc + expert_out(xb[r], w_arr[i], *slot_views([e], fmt))
            rows_out.append(acc)
        routed = mx.stack(rows_out)
    else:
        outputs = []
        base: dict = {}
        offset = 0
        for key, (expert, rows, ws) in by_key.items():
            xe = xb if rows == list(range(n_rows)) else xb[mx.array(rows, dtype=mx.int32)]
            outputs.append(expert_out(xe, mx.array(ws, dtype=mx.float32)[:, None], *slot_views([expert], fmt)))
            base[key] = offset
            offset += len(rows)
        width = max((len(w) for w in where), default=0)
        routed = mx.zeros((n_rows, hidden), dtype=mx.float32)
        if width:
            stacked = mx.concatenate(outputs + [mx.zeros((1, hidden), dtype=mx.float32)], axis=0)
            gather = [[base[k] + j for k, j in where[r]] + [offset] * (width - len(where[r])) for r in range(n_rows)]
            g = stacked[mx.array(gather, dtype=mx.int32)]  # [R, width, hidden]
            # each row adds its experts in its own route order; a padded +0.0 leaves a sum that started at +0.0 unchanged
            for i in range(width):
                routed = routed + g[:, i]

    w13, w13_scales = _fused_w13(shared_w1, shared_w1_scales, shared_w3, shared_w3_scales)
    intermediate = w13.shape[0] // 2
    gu = fp8_linear_rows(xs, w13, w13_scales).astype(mx.float32)
    sh_gate, sh_up = gu[:, :intermediate], gu[:, intermediate:]
    if swiglu_limit > 0:
        sh_up = mx.clip(sh_up, -swiglu_limit, swiglu_limit)
        sh_gate = mx.minimum(sh_gate, swiglu_limit)
    sh_hidden = (nn.silu(sh_gate) * sh_up).astype(xs.dtype)
    shared = fp8_linear_rows(sh_hidden, shared_w2, shared_w2_scales)

    out = (routed + shared.astype(mx.float32)).astype(xs.dtype)
    if _moe.ASYNC_MOE:
        mx.async_eval(out)
    return out, routes


# ------------------------------------------------------------------------------------------------------------------
# Attention blocks: one skeleton, three middles
# ------------------------------------------------------------------------------------------------------------------
def _block_rows(
    layer_id: int,
    x: mx.array,
    *,
    start_pos: int,
    pre_mix: mx.array,
    window_cache: mx.array,
    middle,
    hc_attn_fn, hc_attn_scale, hc_attn_base, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
    attn_norm_weight, ffn_norm_weight,
    rope_cos, rope_sin, attn_sink, q_norm_weight, kv_norm_weight,
    wq_a, wq_a_scales, wq_b, wq_b_scales, wkv, wkv_scales, wo_a_bf16, wo_b, wo_b_scales,
    gate_weight, gate_bias, expert_index, expert_store,
    shared_w1, shared_w1_scales, shared_w2, shared_w2_scales, shared_w3, shared_w3_scales,
    hc_mult: int = 4,
    hc_sinkhorn_iters: int = 20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-20,
    window_size: int = 128,
    n_heads: int = 64,
    head_dim: int = 512,
    rope_head_dim: int = 64,
    n_groups: int = 8,
    o_lora_rank: int = 1024,
    row_exact: bool = False,
    **_unused,
):
    """
    The shared skeleton of the three compressed-attention blocks for R rows. `middle(attn_input, qr, positions)` is the
    layer kind's own step between the projections and the attention (nothing, the indexer, or the compressor, indexer
    and compressed-cache write, row by row in row order) and returns (compressed KV the attention reads, each row's top-k,
    each row's compressed length, anything the caller needs back).
    """
    n_rows = x.shape[0]
    if x.ndim != 3 or x.shape[1] != hc_mult or pre_mix.shape != (n_rows, hc_mult):
        raise ValueError(f"x {x.shape} / pre_mix {pre_mix.shape} do not describe {n_rows} rows of hc={hc_mult}")
    if not 1 <= n_rows <= min(MAX_ROWS, window_size):
        raise ValueError(f"1 <= rows <= {min(MAX_ROWS, window_size)} required, got {n_rows}")
    if window_cache.shape != (window_size, head_dim):
        raise ValueError(f"window_cache shape {window_cache.shape} != {(window_size, head_dim)}")
    positions = [start_pos + r for r in range(n_rows)]
    pos_idx = mx.array(positions, dtype=mx.int32)
    cos_rows = rope_cos[pos_idx]
    sin_rows = rope_sin[pos_idx]

    # ---- attention ------------------------------------------------------------------------------------------------
    residual = x
    attn_pre, attn_post, attn_comb = hc_mixes_rows(x, hc_attn_fn, hc_attn_scale, hc_attn_base, norm_eps=norm_eps,
                                                   hc_mult=hc_mult, sinkhorn_iters=hc_sinkhorn_iters, hc_eps=hc_eps)
    attn_input = hc_pre_norm_rows(x, pre_mix, attn_norm_weight, eps=norm_eps)

    wqkv, wqkv_scales = _fused_wqkv(wq_a, wq_a_scales, wkv, wkv_scales)
    qkv = fp8_linear_rows(attn_input, wqkv, wqkv_scales)
    q_rank = wq_a.shape[0]
    qr = rms_norm_rows(qkv[:, :q_rank], q_norm_weight, eps=norm_eps)
    q = fp8_linear_rows(qr, wq_b, wq_b_scales).reshape(n_rows, n_heads, head_dim)
    q = mx.concatenate([q[:, :, :-rope_head_dim], rope_apply_rows(q[:, :, -rope_head_dim:], cos_rows, sin_rows)], axis=-1)

    kv = rms_norm_rows(qkv[:, q_rank:], kv_norm_weight, eps=norm_eps)
    kv = mx.concatenate([kv[:, :-rope_head_dim], rope_apply_rows(kv[:, -rope_head_dim:], cos_rows, sin_rows)], axis=-1)
    kv = fp8_roundtrip_activation_mlx(kv)

    snap = window_snapshot(window_cache, start_pos, n_rows)
    ring = window_cache
    for r in range(n_rows):
        slot = positions[r] % window_size
        ring = mx.concatenate([ring[:slot], kv[r:r + 1], ring[slot + 1:]], axis=0)

    comp, topks, compress_lens, extra = middle(attn_input, qr, positions)

    idx_rows = []
    for r, p in enumerate(positions):
        window_idxs = get_window_topk_idxs(window_size, seqlen=1, start_pos=p)[0]
        if p == 0 or topks[r].shape[0] == 0:
            idx_rows.append(window_idxs)
        else:
            idx_rows.append(mx.concatenate([window_idxs, (topks[r] + window_size).astype(mx.int32)]))
    if comp is None or not any(compress_lens):
        comp = mx.zeros((0, head_dim), dtype=ring.dtype)
    o = sparse_attention_decode_rows(q, ring, snap, comp, attn_sink, pad_index_rows(idx_rows), head_dim ** -0.5,
                                     start_pos=start_pos)
    o = mx.concatenate([o[:, :, :-rope_head_dim],
                        rope_apply_rows(o[:, :, -rope_head_dim:], cos_rows, sin_rows, inverse=True)], axis=-1)

    group_input_dim = (n_heads * head_dim) // n_groups
    grouped_o = act_quant_o(o.reshape(n_rows, n_groups, group_input_dim))
    grouped_wo_a = wo_a_bf16.reshape(n_groups, o_lora_rank, group_input_dim)
    if row_exact:
        low_rank_o = mx.stack([mx.matmul(grouped_wo_a, grouped_o[r][..., None])[..., 0].reshape(-1) for r in range(n_rows)])
    else:
        # MLX with R columns (not row-exact for R > 1): [G, rank, in] @ [G, in, R] -> [G, rank, R]
        low_rank_o = mx.matmul(grouped_wo_a, grouped_o.transpose(1, 2, 0))
        low_rank_o = low_rank_o.transpose(2, 0, 1).reshape(n_rows, n_groups * o_lora_rank)
    attn_out = fp8_linear_rows(low_rank_o, wo_b, wo_b_scales)

    x = hc_post_rows(attn_out, residual, attn_post, attn_comb)

    # ---- MoE ------------------------------------------------------------------------------------------------------
    residual = x
    ffn_pre, ffn_post, ffn_comb = hc_mixes_rows(x, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, norm_eps=norm_eps,
                                                hc_mult=hc_mult, sinkhorn_iters=hc_sinkhorn_iters, hc_eps=hc_eps)
    ffn_input = hc_pre_norm_rows(x, attn_pre, ffn_norm_weight, eps=norm_eps)
    ffn_out, routes = moe_rows_forward(
        ffn_input, layer_id=layer_id, gate_weight=gate_weight, gate_bias=gate_bias, expert_index=expert_index,
        expert_store=expert_store, shared_w1=shared_w1, shared_w1_scales=shared_w1_scales, shared_w2=shared_w2,
        shared_w2_scales=shared_w2_scales, shared_w3=shared_w3, shared_w3_scales=shared_w3_scales, row_exact=row_exact,
    )
    x = hc_post_rows(ffn_out, residual, ffn_post, ffn_comb)
    return x, ffn_pre, ring, routes, extra


def _check_shared_kv(ckv, positions_r: int, compress_ratio: int, head_dim: int) -> int:
    if ckv is None:
        raise RuntimeError("shared_attn.compress_kv is None; a KV-source layer must run before this consumer")
    if ckv.ndim != 2 or ckv.shape[1] != head_dim:
        raise ValueError(f"shared compressed KV must have shape [N,{head_dim}], got {ckv.shape}")
    compress_len = (positions_r + 1) // compress_ratio
    if compress_len > ckv.shape[0]:
        raise IndexError(f"compress_len {compress_len} exceeds shared compressed cache length {ckv.shape[0]}")
    return compress_len


def compressed_reuse_block_rows(
    layer_id: int,
    x: mx.array,
    *,
    start_pos: int,
    pre_mix: mx.array,
    compress_ratio: int,
    window_cache: mx.array,
    compress_kvs: list[mx.array],
    topks: list[mx.array],
    row_exact: bool = False,
    **weights,
) -> tuple[mx.array, mx.array, mx.array, list[RouterResult]]:
    """
    `block_compressed_reuse.compressed_reuse_block_decode` for R rows: x [R, hc, hidden] for positions start_pos ..
    start_pos + R - 1, pre_mix [R, hc]; `compress_kvs[r]` and `topks[r]` are the shared compressed KV and top-k row r's own
    one-row step would read. Returns (x [R, hc, hidden], ffn_pre [R, hc], the window ring after all R writes, per-row
    RouterResult). `row_exact` runs wo_a and the routed experts one row at a time.
    """
    n_rows = x.shape[0]
    if len(compress_kvs) != n_rows or len(topks) != n_rows:
        raise ValueError("one shared compressed KV and one top-k per row required")
    head_dim = weights.get("head_dim", 512)

    def middle(attn_input, qr, positions):
        lens = []
        for r, p in enumerate(positions):
            if topks[r] is None:
                raise RuntimeError("shared_attn.topk_idxs is None; an index-source layer must run before this consumer")
            lens.append(_check_shared_kv(compress_kvs[r], p, compress_ratio, head_dim))
        # the latest publication; every row reads only below its own bound
        return compress_kvs[-1], topks, lens, None

    y, ffn_pre, ring, routes, _ = _block_rows(layer_id, x, start_pos=start_pos, pre_mix=pre_mix, window_cache=window_cache,
                                             middle=middle, row_exact=row_exact, **weights)
    return y, ffn_pre, ring, routes


def compressed_index_source_block_rows(
    layer_id: int,
    x: mx.array,
    *,
    start_pos: int,
    pre_mix: mx.array,
    compress_ratio: int,
    window_cache: mx.array,
    shared: list[tuple],
    indexer_weights_proj_weight: mx.array,
    indexer_wq_b_weight: mx.array,
    indexer_wq_b_scales: mx.array,
    index_topk: int = 512,
    row_exact: bool = False,
    **weights,
):
    """
    `block_compressed_index_source.compressed_index_source_block_decode` for R rows (the index-only sources 24, 28, 32,
    36). `shared[r]` is row r's (compress_kv, index_k, topk_idxs, candidates) on entry. The candidate-consumer indexer runs
    once per row in row order (it holds a host sync of its own). Returns (x, ffn_pre, ring, routes, each row's shared
    tuple after the layer: its new top-k published).
    """
    n_rows = x.shape[0]
    if len(shared) != n_rows:
        raise ValueError("one shared state per row required")
    head_dim = weights.get("head_dim", 512)

    def middle(attn_input, qr, positions):
        topks, lens, out = [], [], []
        for r, p in enumerate(positions):
            ckv, index_k, topk, cands = shared[r]
            if topk is None:
                raise RuntimeError("shared_attn.topk_idxs is None; an index-source layer must run before this consumer")
            if index_k is None:
                raise RuntimeError("shared_attn.index_k is None; layer 20 must publish index K before an index-only source")
            if cands is None:
                raise RuntimeError("shared_attn.candidates is None; layer 20 must publish candidate blocks first")
            if ckv is None or ckv.ndim != 2 or ckv.shape[1] != head_dim:
                raise ValueError(f"shared compressed KV must have shape [N,{head_dim}]")
            result = indexer_decode_candidate_consumer(
                x=attn_input[r], qr=qr[r], start_pos=p, compress_ratio=compress_ratio, index_k=index_k, candidates=cands,
                rope_cos=weights["rope_cos"], rope_sin=weights["rope_sin"],
                weights_proj_weight=indexer_weights_proj_weight, wq_b_weight=indexer_wq_b_weight,
                wq_b_scales=indexer_wq_b_scales, index_topk=index_topk,
            )
            lens.append(_check_shared_kv(ckv, p, compress_ratio, head_dim))
            topks.append(result.topk_idxs)
            out.append((ckv, index_k, result.topk_idxs, cands))
        return shared[-1][0], topks, lens, out

    return _block_rows(layer_id, x, start_pos=start_pos, pre_mix=pre_mix, window_cache=window_cache, middle=middle,
                       row_exact=row_exact, **weights)


def compressed_source_block_rows(
    layer_id: int,
    x: mx.array,
    *,
    start_pos: int,
    pre_mix: mx.array,
    compress_ratio: int,
    window_cache: mx.array,
    compressed_cache: mx.array,
    compressor_state,
    indexer_state,
    shared: list[tuple],
    compressor_norm_weight: mx.array,
    compressor_wkv_weight: mx.array,
    compressor_wgate_weight: mx.array | None,
    indexer_weights_proj_weight: mx.array,
    indexer_wq_b_weight: mx.array,
    indexer_wq_b_scales: mx.array,
    indexer_wk_weight: mx.array,
    indexer_k_norm_weight: mx.array,
    index_topk: int = 512,
    capture: bool = False,
    row_exact: bool = False,
    **weights,
):
    """
    `block_compressed_source.compressed_source_block_decode` for R rows (the KV and index sources 2, 8, 14, 20). The
    compressor, the indexer and the compressed-cache write run once per row in row order, exactly as R one-row steps run
    them (their state is sequential); everything around them is multi-row. `shared[r]` is row r's shared tuple on entry.
    Returns (x, ffn_pre, ring, routes, rows) where rows[r] = (compressed cache after row r, row r's shared tuple after the
    layer, (compressor kv, score) copies after row r when `capture` and the layer has a compressor state, else None).
    """
    n_rows = x.shape[0]
    if len(shared) != n_rows:
        raise ValueError("one shared state per row required")
    head_dim = weights.get("head_dim", 512)
    rope_head_dim = weights.get("rope_head_dim", 64)
    norm_eps = weights.get("norm_eps", 1e-20)
    rope_cos, rope_sin = weights["rope_cos"], weights["rope_sin"]
    if compressed_cache.ndim != 2 or compressed_cache.shape[1] != head_dim:
        raise ValueError(f"compressed_cache must have shape [N,{head_dim}], got {compressed_cache.shape}")
    candidate_source = layer_id == 20

    def middle(attn_input, qr, positions):
        cache = compressed_cache
        topks, lens, out = [], [], []
        for r, p in enumerate(positions):
            latent = compressor_forward(
                attn_input[r].reshape(1, 1, -1), start_pos=p, compress_ratio=compress_ratio,
                norm_weight=compressor_norm_weight, wkv_weight=compressor_wkv_weight,
                wgate_weight=compressor_wgate_weight, state=compressor_state, eps=norm_eps,
            )
            if latent is not None and latent.shape != (1, 1, head_dim):
                raise ValueError(f"Unexpected compressor latent shape {latent.shape}")
            latent_1d = None if latent is None else latent.reshape(head_dim)
            if (p + 1) // compress_ratio == 0:
                result = IndexerDecodeResult(topk_idxs=mx.empty((0,), dtype=mx.int32), compress_len=0)
            else:
                kw = dict(x=attn_input[r], qr=qr[r], latent=latent_1d, start_pos=p, compress_ratio=compress_ratio,
                          state=indexer_state, rope_cos=rope_cos, rope_sin=rope_sin,
                          weights_proj_weight=indexer_weights_proj_weight, wq_b_weight=indexer_wq_b_weight,
                          wq_b_scales=indexer_wq_b_scales, wk_weight=indexer_wk_weight,
                          k_norm_weight=indexer_k_norm_weight, norm_eps=norm_eps, index_topk=index_topk)
                result = indexer_decode_candidate_source(**kw) if candidate_source else indexer_decode_base(**kw)
            if latent_1d is not None:
                end_pos = p + 1
                if end_pos % compress_ratio:
                    raise ValueError(f"Compressor emitted latent at an invalid position: start_pos={p}, ratio={compress_ratio}")
                slot = end_pos // compress_ratio - 1
                if slot >= cache.shape[0]:
                    raise IndexError(f"compressed slot {slot} exceeds cache length {cache.shape[0]}")
                rope_pos = end_pos - compress_ratio
                latent_rope = apply_rotary_emb(latent_1d[None, -rope_head_dim:], rope_cos[rope_pos:rope_pos + 1],
                                               rope_sin[rope_pos:rope_pos + 1])[0]
                ckv = mx.concatenate([latent_1d[:-rope_head_dim], latent_rope], axis=-1)
                ckv = fp4_act_roundtrip_mlx(ckv, block_size=16, scale_dtype="e4m3")
                cache = mx.concatenate([cache[:slot], ckv[None, :], cache[slot + 1:]], axis=0)
            prev = shared[r]
            row_shared = (cache, indexer_state.k_cache, result.topk_idxs,
                          result.candidates if candidate_source else prev[3])
            copies = None
            if capture and compressor_state is not None:
                copies = (mx.array(compressor_state.kv_state), mx.array(compressor_state.score_state))
            topks.append(result.topk_idxs)
            lens.append(result.compress_len)
            out.append((cache, row_shared, copies))
        return cache, topks, lens, out

    return _block_rows(layer_id, x, start_pos=start_pos, pre_mix=pre_mix, window_cache=window_cache, middle=middle,
                       row_exact=row_exact, **weights)


def sliding_window_block_rows(
    layer_id: int,
    x: mx.array,
    *,
    start_pos: int,
    pre_mix: mx.array,
    window_cache: mx.array,
    row_exact: bool = False,
    **weights,
) -> tuple[mx.array, mx.array, mx.array, list[RouterResult]]:
    """`block_layer0.layer0_block_decode` / `block_sliding_window.sliding_window_block_decode` for R rows (layers 0 and 1:
    window attention only, no compressed KV). Returns (x, ffn_pre, the window ring after all R writes, per-row routes)."""
    n_rows = x.shape[0]

    def middle(attn_input, qr, positions):
        return None, [mx.zeros((0,), dtype=mx.int32)] * n_rows, [0] * n_rows, None

    y, ffn_pre, ring, routes, _ = _block_rows(layer_id, x, start_pos=start_pos, pre_mix=pre_mix, window_cache=window_cache,
                                             middle=middle, row_exact=row_exact, **weights)
    return y, ffn_pre, ring, routes
