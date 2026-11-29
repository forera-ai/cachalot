"""
Version 2 of the verify forward: the multi-row reuse block and MoE (`verify_rows_blocks`) against the shipped one-row block
(`block_compressed_reuse.compressed_reuse_block_decode`, its MoE `moe_layer_forward`) run row after row, at DeepSeek V4.1
Flash's decode shapes with synthetic weights: random E4M3 FP8 trunk, a BF16 wo_a, 2-bit g128 affine routed experts in a fake
store whose residency drops experts under miss budget 0.

* `row_exact=True` (wo_a and the routed experts one row at a time): every row bit-identical to the one-row block, state too.
* the default (MLX multi-row wo_a and shared experts): bit-identical at one row; a small bf16-level difference otherwise.
"""

from __future__ import annotations

import types

import mlx.core as mx
import numpy as np
import pytest

from cachalot.model.block_compressed_reuse import compressed_reuse_block_decode
from cachalot.model.decode_fused_metal import rope_apply_1d
from cachalot.model.decode_rows_metal import rope_apply_rows
from cachalot.model.shared_attention import SharedAttentionRuntime
from cachalot.model.verify_rows_blocks import compressed_reuse_block_rows, moe_rows_forward, moe_rows_supported
from cachalot.storage.index import FP4_FORMAT, ExpertFormat

H, HC, NH, HD, RD, W = 5120, 4, 64, 512, 64, 128
Q_RANK, GROUPS, O_RANK = 1280, 8, 1024
N_EXPERTS, LIVE_EXPERTS, INTER, SHARED_INTER = 384, 24, 2304, 2304
MAX_POS = 1100
LAYER = 23


def _fp8(n: int, k: int, seed: int):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
    raw[(raw & 0x7F) == 0x7F] = 0x38
    scales = rng.integers(112, 120, size=((n + 31) // 32, k // 32), dtype=np.uint8)
    return mx.array(raw), mx.array(scales)


SHAPES = {
    "w1.weight": (INTER, H * 2 // 32), "w1.scales": (INTER, H // 128), "w1.biases": (INTER, H // 128),
    "w3.weight": (INTER, H * 2 // 32), "w3.scales": (INTER, H // 128), "w3.biases": (INTER, H // 128),
    "w2.weight": (H, INTER * 2 // 32), "w2.scales": (H, INTER // 128), "w2.biases": (H, INTER // 128),
}
FMT = ExpertFormat(kind="affine", bits=2, group_size=128, tensor_names=tuple(SHAPES), shapes=SHAPES,
                   dtypes={k: ("uint32" if k.endswith("weight") else "bfloat16") for k in SHAPES})


class FakeExpert:
    def __init__(self, layer: int, expert: int, arrays: dict) -> None:
        self.layer, self.expert, self.key = layer, expert, (layer, expert)
        self.arrays = arrays
        self.slot = types.SimpleNamespace(typed={})

    def as_model_dict(self):
        return self.arrays


class FakeStore:
    """All experts readable; `resident` decides what a miss budget drops (misses kept by priority, as the real store)."""

    format = FMT

    def __init__(self, budget, resident, gates=None) -> None:
        self.decode_miss_budget = budget
        self.resident = resident
        self.decode_gates = gates or {}
        self.pred_tracer = None
        self.decode_substitute_tau = None
        self.token_trace = None
        self.calls: list[int] = []
        self.prefetched: list[tuple] = []
        self._experts: dict = {}

    def expert(self, layer: int, e: int) -> FakeExpert:
        if (layer, e) not in self._experts:
            mx.random.seed(1000 + e)
            arrays = {}
            for proj, shape in (("w1", (INTER, H)), ("w3", (INTER, H)), ("w2", (H, INTER))):
                w = (mx.random.normal(shape) * 0.05).astype(mx.bfloat16)
                wq, s, b = mx.quantize(w, group_size=128, bits=2)
                arrays[f"{proj}.weight"], arrays[f"{proj}.scales"], arrays[f"{proj}.biases"] = wq, s, b
            mx.eval(*arrays.values())
            self._experts[(layer, e)] = FakeExpert(layer, e, arrays)
        return self._experts[(layer, e)]

    def get_many(self, entries, *, max_misses=None, priorities=None, prefetch=None):
        self.calls.append(len(entries))
        self.prefetched.extend((p.layer, p.expert) for p in prefetch or ())
        misses = [i for i, e in enumerate(entries) if (e.layer, e.expert) not in self.resident]
        if max_misses is not None and len(misses) > max_misses:
            keep = set(sorted(misses, key=lambda i: -priorities[i])[:max_misses])
            misses_dropped = set(misses) - keep
        else:
            misses_dropped = set()
        return [None if i in misses_dropped else self.expert(e.layer, e.expert) for i, e in enumerate(entries)]


@pytest.fixture(scope="module")
def weights():
    mx.random.seed(7)
    r = mx.random
    wq_a, wq_a_s = _fp8(Q_RANK, H, 1)
    wkv, wkv_s = _fp8(HD, H, 2)
    wq_b, wq_b_s = _fp8(NH * HD, Q_RANK, 3)
    wo_b, wo_b_s = _fp8(H, GROUPS * O_RANK, 4)
    s1, s1_s = _fp8(SHARED_INTER, H, 5)
    s3, s3_s = _fp8(SHARED_INTER, H, 6)
    s2, s2_s = _fp8(H, SHARED_INTER, 7)
    ang = mx.arange(MAX_POS, dtype=mx.float32)[:, None] * (10000.0 ** (-mx.arange(RD // 2, dtype=mx.float32) / (RD // 2)))[None]
    gate_bias = mx.concatenate([mx.zeros((LIVE_EXPERTS,)), mx.full((N_EXPERTS - LIVE_EXPERTS,), -100.0)]).astype(mx.float32)
    w = dict(
        hc_attn_fn=(r.normal(((2 + HC) * HC, HC * H)) * 0.01).astype(mx.float32),
        hc_attn_scale=r.uniform(shape=(3,)).astype(mx.float32),
        hc_attn_base=r.normal(((2 + HC) * HC,)).astype(mx.float32),
        hc_ffn_fn=(r.normal(((2 + HC) * HC, HC * H)) * 0.01).astype(mx.float32),
        hc_ffn_scale=r.uniform(shape=(3,)).astype(mx.float32),
        hc_ffn_base=r.normal(((2 + HC) * HC,)).astype(mx.float32),
        attn_norm_weight=(1 + 0.1 * r.normal((H,))).astype(mx.bfloat16),
        ffn_norm_weight=(1 + 0.1 * r.normal((H,))).astype(mx.bfloat16),
        rope_cos=mx.cos(ang), rope_sin=mx.sin(ang),
        attn_sink=r.normal((NH,)).astype(mx.float32),
        q_norm_weight=(1 + 0.1 * r.normal((Q_RANK,))).astype(mx.bfloat16),
        kv_norm_weight=(1 + 0.1 * r.normal((HD,))).astype(mx.bfloat16),
        wq_a=wq_a, wq_a_scales=wq_a_s, wq_b=wq_b, wq_b_scales=wq_b_s, wkv=wkv, wkv_scales=wkv_s,
        wo_a_bf16=(r.normal((GROUPS * O_RANK, NH * HD // GROUPS)) * 0.02).astype(mx.bfloat16),
        wo_b=wo_b, wo_b_scales=wo_b_s,
        gate_weight=(r.normal((N_EXPERTS, H)) * 0.02).astype(mx.bfloat16), gate_bias=gate_bias,
        expert_index={(LAYER, e): types.SimpleNamespace(layer=LAYER, expert=e) for e in range(N_EXPERTS)},
        shared_w1=s1, shared_w1_scales=s1_s, shared_w2=s2, shared_w2_scales=s2_s, shared_w3=s3, shared_w3_scales=s3_s,
    )
    mx.eval(*[v for v in w.values() if isinstance(v, mx.array)])
    return w


def _inputs(start: int, rows: int, ratio: int, seed: int):
    mx.random.seed(seed)
    base = mx.random.normal((HC, H))
    x = (base[None] + 0.3 * mx.random.normal((rows, HC, H))).astype(mx.bfloat16)
    pre = mx.softmax(mx.random.normal((rows, HC)), axis=-1).astype(mx.float32)
    ring = mx.random.normal((W, HD)).astype(mx.bfloat16)
    full = mx.random.normal((MAX_POS, HD)).astype(mx.bfloat16)
    rng = np.random.default_rng(seed)
    ckvs, topks = [], []
    for r in range(rows):
        clen = (start + r + 1) // ratio
        # an in-place-like cache: written below the row's bound, zero above (later rows' entries not yet there)
        ckvs.append(mx.concatenate([full[:clen], mx.zeros((MAX_POS - clen, HD), dtype=mx.bfloat16)]))
        k = min(512, clen)
        topks.append(mx.array(np.sort(rng.choice(clen, size=k, replace=False)).astype(np.int32)) if k else
                     mx.zeros((0,), dtype=mx.int32))
    mx.eval(x, pre, ring, *ckvs, *topks)
    return x, pre, ring, ckvs, topks


def _reference(w, store, x, pre, ring, ckvs, topks, start, ratio):
    outs, pres, routes = [], [], []
    for r in range(x.shape[0]):
        sa = SharedAttentionRuntime()
        sa.compress_kv, sa.topk_idxs = ckvs[r], topks[r]
        y, p, ring, route = compressed_reuse_block_decode(
            LAYER, x[r], start_pos=start + r, pre_mix=pre[r], compress_ratio=ratio, window_cache=ring, shared_attn=sa, expert_store=store, **w)
        outs.append(y)
        pres.append(p)
        routes.append(route)
    mx.eval(*outs, *pres, ring)
    return outs, pres, ring, routes


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.view(mx.uint16) if a.dtype == mx.bfloat16 else a.view(mx.uint32))


RESIDENT = {(LAYER, e) for e in range(N_EXPERTS) if e % 4 != 3}

CASES = [(0, 1, 2), (0, 5, 2), (5, 3, 2), (126, 5, 2), (300, 4, 1), (1000, 8, 2), (777, 5, 1)]


@pytest.mark.parametrize("start,rows,ratio", CASES)
@pytest.mark.parametrize("budget", [None, 0])
def test_row_exact_mode_is_bit_identical(weights, start, rows, ratio, budget) -> None:
    x, pre, ring, ckvs, topks = _inputs(start, rows, ratio, seed=start + rows)
    ref_store, store = FakeStore(budget, RESIDENT), FakeStore(budget, RESIDENT)
    ro, rp, rring, rroutes = _reference(weights, ref_store, x, pre, ring, ckvs, topks, start, ratio)
    y, p, new_ring, routes = compressed_reuse_block_rows(
        LAYER, x, start_pos=start, pre_mix=pre, compress_ratio=ratio, window_cache=ring, compress_kvs=ckvs, topks=topks,
        row_exact=True, **{**weights, "expert_store": store})
    mx.eval(y, p, new_ring)
    for r in range(rows):
        assert np.array_equal(_bits(y[r]), _bits(ro[r])), f"x row {r}"
        assert np.array_equal(_bits(p[r]), _bits(rp[r])), f"ffn_pre row {r}"
        assert routes[r].indices.tolist() == rroutes[r].indices.tolist()
        assert np.array_equal(np.array(routes[r].weights), np.array(rroutes[r].weights))
    assert np.array_equal(_bits(new_ring), _bits(rring))
    # one store request for the whole layer under budget 0 / None, the same experts as R one-row requests
    assert store.calls == [6 * rows] and ref_store.calls == [6] * rows


@pytest.mark.parametrize("start,rows,ratio", CASES)
def test_default_mode_close_and_exact_at_one_row(weights, start, rows, ratio) -> None:
    x, pre, ring, ckvs, topks = _inputs(start, rows, ratio, seed=start + rows)
    ro, rp, rring, rroutes = _reference(weights, FakeStore(0, RESIDENT), x, pre, ring, ckvs, topks, start, ratio)
    y, p, new_ring, routes = compressed_reuse_block_rows(
        LAYER, x, start_pos=start, pre_mix=pre, compress_ratio=ratio, window_cache=ring, compress_kvs=ckvs, topks=topks,
        **{**weights, "expert_store": FakeStore(0, RESIDENT)})
    mx.eval(y, p, new_ring)
    assert np.array_equal(_bits(new_ring), _bits(rring))  # the ring does not depend on wo_a or the experts
    same_routes = 0
    for r in range(rows):
        if rows == 1:
            assert np.array_equal(_bits(y[r]), _bits(ro[r]))
            assert np.array_equal(_bits(p[r]), _bits(rp[r]))
        a = np.array(y[r].astype(mx.float32))
        b = np.array(ro[r].astype(mx.float32))
        assert np.max(np.abs(a - b)) <= 0.02 * np.max(np.abs(b)), f"row {r}"
        same_routes += routes[r].indices.tolist() == rroutes[r].indices.tolist()
    assert same_routes >= rows - 1


def test_per_row_budget_asks_the_store_per_row(weights) -> None:
    x, pre, ring, ckvs, topks = _inputs(300, 4, 2, seed=11)
    ref_store, store = FakeStore(1, RESIDENT), FakeStore(1, RESIDENT)
    ro, _, _, _ = _reference(weights, ref_store, x, pre, ring, ckvs, topks, 300, 2)
    y, _, _, _ = compressed_reuse_block_rows(
        LAYER, x, start_pos=300, pre_mix=pre, compress_ratio=2, window_cache=ring, compress_kvs=ckvs, topks=topks,
        row_exact=True, **{**weights, "expert_store": store})
    mx.eval(y)
    assert store.calls == [6] * 4
    for r in range(4):
        assert np.array_equal(_bits(y[r]), _bits(ro[r]))


def test_moe_predictions_issue_one_prefetch_for_all_rows(weights) -> None:
    gates = {LAYER + 1: (weights["gate_weight"], weights["gate_bias"])}
    mx.random.seed(3)
    xs = mx.random.normal((3, H)).astype(mx.bfloat16)
    store = FakeStore(0, RESIDENT, gates=gates)
    index = {**weights["expert_index"], **{(LAYER + 1, e): types.SimpleNamespace(layer=LAYER + 1, expert=e)
                                           for e in range(N_EXPERTS)}}
    kw = {k: weights[k] for k in ("gate_weight", "gate_bias", "shared_w1", "shared_w1_scales", "shared_w2",
                                  "shared_w2_scales", "shared_w3", "shared_w3_scales")}
    out, routes = moe_rows_forward(xs, layer_id=LAYER, expert_index=index, expert_store=store, **kw)
    mx.eval(out)
    assert store.calls == [18]
    assert len(set(store.prefetched)) == len(store.prefetched) and store.prefetched
    assert all(k[0] == LAYER + 1 for k in store.prefetched)


def test_fp4_bank_is_not_supported() -> None:
    assert moe_rows_supported(types.SimpleNamespace(format=FMT))
    assert not moe_rows_supported(types.SimpleNamespace(format=FP4_FORMAT))


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("shape", [(5, NH, RD), (3, RD), (1, NH, RD)])
def test_rope_rows_bit_identical(shape, inverse) -> None:
    mx.random.seed(1)
    x = mx.random.normal(shape).astype(mx.bfloat16)
    ang = mx.random.uniform(shape=(shape[0], RD // 2)) * 6.0
    cos, sin = mx.cos(ang), mx.sin(ang)
    out = rope_apply_rows(x, cos, sin, inverse=inverse)
    refs = [rope_apply_1d(x[r], cos[r], sin[r], inverse=inverse) for r in range(shape[0])]
    mx.eval(out, *refs)
    for r in range(shape[0]):
        assert np.array_equal(_bits(out[r]), _bits(refs[r]))


def test_runtime_wrapper_matches_decode_reuse(weights) -> None:
    from cachalot.model import text_decode_runtime as tdr

    start, rows, layer = 400, 4, 25
    ratio = tdr.COMPRESS_RATIO[layer]
    assert layer not in tdr.SOURCE_LAYERS and layer not in tdr.INDEX_ONLY_SOURCE_LAYERS
    x, pre, ring, ckvs, topks = _inputs(start, rows, ratio, seed=5)
    index = {(layer, e): types.SimpleNamespace(layer=layer, expert=e) for e in range(N_EXPERTS)}
    resident = {(layer, e) for e in range(N_EXPERTS) if e % 4 != 3}

    def fake(store):
        rt = types.SimpleNamespace(windows={layer: ring}, shared_attn=SharedAttentionRuntime())
        rt._common_block_kwargs = lambda layer_id, compressed: {**weights, "expert_index": index, "expert_store": store}
        return rt

    ref_rt = fake(FakeStore(0, resident))
    ref = []
    for r in range(rows):
        ref_rt.shared_attn.compress_kv, ref_rt.shared_attn.topk_idxs = ckvs[r], topks[r]
        y, _, ref_rt.windows[layer], _ = tdr.TextDecodeRuntime._decode_reuse(ref_rt, layer, x[r], pre[r], start + r)
        ref.append(y)
    rt = fake(FakeStore(0, resident))
    y, _, new_ring, _ = tdr.TextDecodeRuntime._decode_reuse_rows(rt, layer, x, pre, start, ckvs, topks, row_exact=True)
    mx.eval(y, new_ring, *ref)
    for r in range(rows):
        assert np.array_equal(_bits(y[r]), _bits(ref[r]))
    assert np.array_equal(_bits(new_ring), _bits(ref_rt.windows[layer]))


# ---- source and index-source layers ---------------------------------------------------------------------------------
from cachalot.model.block_compressed_index_source import compressed_index_source_block_decode  # noqa: E402
from cachalot.model.block_compressed_source import compressed_source_block_decode  # noqa: E402
from cachalot.model.compressor_mlx import CompressorState  # noqa: E402
from cachalot.model.indexer_mlx import IndexerState  # noqa: E402
from cachalot.model.verify_rows_blocks import (  # noqa: E402
    compressed_index_source_block_rows,
    compressed_source_block_rows,
)

IDX_HEADS, IDX_D = 32, 128


@pytest.fixture(scope="module")
def source_weights():
    mx.random.seed(17)
    r = mx.random
    iwq_b, iwq_b_s = _fp8(IDX_HEADS * IDX_D, Q_RANK, 11)
    w = dict(
        compressor_norm_weight=(1 + 0.1 * r.normal((HD,))).astype(mx.bfloat16),
        compressor_wkv_weight=(r.normal((HD, H)) * 0.02).astype(mx.bfloat16),
        compressor_wgate_weight=(r.normal((HD, H)) * 0.02).astype(mx.bfloat16),
        indexer_weights_proj_weight=(r.normal((IDX_HEADS, H)) * 0.02).astype(mx.bfloat16),
        indexer_wq_b_weight=iwq_b, indexer_wq_b_scales=iwq_b_s,
        indexer_wk_weight=(r.normal((IDX_D, HD)) * 0.05).astype(mx.bfloat16),
        indexer_k_norm_weight=(1 + 0.1 * r.normal((IDX_D,))).astype(mx.bfloat16),
    )
    mx.eval(*w.values())
    return w


def _layer_weights(weights, layer):
    return {**weights, "expert_index": {(layer, e): types.SimpleNamespace(layer=layer, expert=e) for e in range(N_EXPERTS)}}


def _source_state(start: int, ratio: int, seed: int):
    """Mid-sequence state as `start` earlier tokens would leave it (synthetic values)."""
    mx.random.seed(seed)
    clen0 = start // ratio
    n = (MAX_POS + ratio - 1) // ratio
    cache = mx.concatenate([mx.random.normal((clen0, HD)), mx.zeros((n - clen0, HD))]).astype(mx.bfloat16)
    ind = IndexerState.create(max_seq_len=MAX_POS, compress_ratio=ratio)
    if clen0:
        ind.k_cache[:clen0] = mx.random.normal((clen0, IDX_D)).astype(mx.bfloat16)
    comp = None
    if ratio > 1:
        comp = CompressorState.create(max_batch_size=1, compress_ratio=ratio, head_dim=HD)
        if start % ratio:
            comp.kv_state[:1, 0] = mx.random.normal((1, HD))
            comp.score_state[:1, 0] = mx.random.normal((1, HD))
    cands0 = mx.random.uniform(shape=(MAX_POS,)) > 0.4
    mx.eval(cache, ind.k_cache, cands0, *(() if comp is None else (comp.kv_state, comp.score_state)))
    return cache, ind, comp, cands0


SOURCE_CASES = [(8, 2, 0, 5), (8, 2, 1, 4), (8, 2, 127, 5), (14, 2, 301, 3), (8, 2, 1000, 8),
                (20, 1, 0, 3), (20, 1, 300, 5), (20, 1, 999, 4)]


@pytest.mark.parametrize("layer,ratio,start,rows", SOURCE_CASES)
def test_source_rows_bit_identical(weights, source_weights, layer, ratio, start, rows) -> None:
    w = _layer_weights(weights, layer)
    x, pre, ring, _, _ = _inputs(start, rows, ratio, seed=start + rows + layer)
    resident = {(layer, e) for e in range(N_EXPERTS) if e % 4 != 3}

    cache, ind, comp, cands0 = _source_state(start, ratio, seed=start + 1)
    sa = SharedAttentionRuntime()
    sa.candidates = cands0
    ref, ref_shared, ref_caches = [], [], []
    rring, rcache = ring, cache
    store = FakeStore(0, resident)
    for r in range(rows):
        y, p, rring, rcache, route, _ = compressed_source_block_decode(
            layer, x[r], start_pos=start + r, pre_mix=pre[r], compress_ratio=ratio, window_cache=rring,
            compressed_cache=rcache, compressor_state=comp, indexer_state=ind, shared_attn=sa,
            index_topk=512, expert_store=store,
            **{**w, **source_weights, "compressor_wgate_weight": None if ratio == 1 else source_weights["compressor_wgate_weight"]})
        ref.append((y, p, route))
        ref_shared.append((sa.compress_kv, sa.index_k, sa.topk_idxs, sa.candidates))
        ref_caches.append(rcache)
    mx.eval(*[a for t3 in ref for a in t3[:2]], rring, rcache, ind.k_cache)
    ref_comp = None if comp is None else (np.array(comp.kv_state), np.array(comp.score_state))
    ref_k = _bits(ind.k_cache)

    cache, ind, comp, cands0 = _source_state(start, ratio, seed=start + 1)
    store = FakeStore(0, resident)
    y, p, new_ring, routes, out = compressed_source_block_rows(
        layer, x, start_pos=start, pre_mix=pre, compress_ratio=ratio, window_cache=ring, compressed_cache=cache,
        compressor_state=comp, indexer_state=ind, shared=[(None, None, None, cands0)] * rows, capture=True,
        row_exact=True, expert_store=store,
        **{**w, **source_weights, "compressor_wgate_weight": None if ratio == 1 else source_weights["compressor_wgate_weight"]})
    mx.eval(y, p, new_ring, ind.k_cache)
    for r in range(rows):
        assert np.array_equal(_bits(y[r]), _bits(ref[r][0])), f"x row {r}"
        assert np.array_equal(_bits(p[r]), _bits(ref[r][1])), f"ffn_pre row {r}"
        assert routes[r].indices.tolist() == ref[r][2].indices.tolist()
        row_cache, row_shared, copies = out[r]
        assert np.array_equal(_bits(row_cache), _bits(ref_caches[r])), f"compressed cache after row {r}"
        assert row_shared[0] is row_cache
        assert row_shared[2].tolist() == ref_shared[r][2].tolist(), f"top-k row {r}"
        if layer == 20:
            assert np.array_equal(np.array(row_shared[3]), np.array(ref_shared[r][3])), f"candidates row {r}"
        else:
            assert row_shared[3] is cands0
        assert (copies is None) == (comp is None)
    assert np.array_equal(_bits(new_ring), _bits(rring))
    assert np.array_equal(_bits(ind.k_cache), ref_k)
    if comp is not None:
        assert np.array_equal(np.array(comp.kv_state), ref_comp[0])
        assert np.array_equal(np.array(comp.score_state), ref_comp[1])
        assert np.array_equal(np.array(out[-1][2][0]), ref_comp[0])
    assert store.calls == [6 * rows]


@pytest.mark.parametrize("start,rows", [(0, 3), (300, 5), (1000, 8), (57, 1)])
def test_index_source_rows_bit_identical(weights, source_weights, start, rows) -> None:
    layer = 28
    w = _layer_weights(weights, layer)
    x, pre, ring, ckvs, topks = _inputs(start, rows, 1, seed=start + rows + 7)
    rng = np.random.default_rng(start)
    index_k = (mx.random.normal((MAX_POS, IDX_D))).astype(mx.bfloat16)
    cands = [mx.array(rng.random(MAX_POS) > 0.3) for _ in range(rows)]
    resident = {(layer, e) for e in range(N_EXPERTS) if e % 4 != 3}
    iw = {k: source_weights[k] for k in ("indexer_weights_proj_weight", "indexer_wq_b_weight", "indexer_wq_b_scales")}
    shared = [(ckvs[r], index_k, topks[r], cands[r]) for r in range(rows)]

    ref, rring, store = [], ring, FakeStore(0, resident)
    for r in range(rows):
        sa = SharedAttentionRuntime()
        sa.compress_kv, sa.index_k, sa.topk_idxs, sa.candidates = shared[r]
        y, p, rring, route, _ = compressed_index_source_block_decode(
            layer, x[r], start_pos=start + r, pre_mix=pre[r], compress_ratio=1, window_cache=rring, shared_attn=sa,
            index_topk=512, expert_store=store, **w, **iw)
        ref.append((y, p, route, sa.topk_idxs))
    mx.eval(*[a for t4 in ref for a in t4[:2]], rring)

    store = FakeStore(0, resident)
    y, p, new_ring, routes, out = compressed_index_source_block_rows(
        layer, x, start_pos=start, pre_mix=pre, compress_ratio=1, window_cache=ring, shared=shared, index_topk=512,
        row_exact=True, expert_store=store, **w, **iw)
    mx.eval(y, p, new_ring)
    for r in range(rows):
        assert np.array_equal(_bits(y[r]), _bits(ref[r][0])), f"x row {r}"
        assert np.array_equal(_bits(p[r]), _bits(ref[r][1]))
        assert routes[r].indices.tolist() == ref[r][2].indices.tolist()
        assert out[r][2].tolist() == ref[r][3].tolist()
        assert out[r][0] is ckvs[r] and out[r][1] is index_k and out[r][3] is cands[r]
    assert np.array_equal(_bits(new_ring), _bits(rring))
    assert store.calls == [6 * rows]


@pytest.mark.parametrize("layer,start,rows", [(8, 301, 4), (20, 300, 3), (28, 300, 3)])
def test_runtime_source_wrappers_match_one_row_helpers(weights, source_weights, layer, start, rows) -> None:
    from cachalot.model import text_decode_runtime as tdr

    index_only = layer in tdr.INDEX_ONLY_SOURCE_LAYERS
    ratio = 1 if index_only else tdr.SOURCE_LAYERS[layer]
    w = _layer_weights(weights, layer)
    names = {
        "attn.compressor.norm.weight": "compressor_norm_weight", "attn.compressor.wkv.weight": "compressor_wkv_weight",
        "attn.compressor.wgate.weight": "compressor_wgate_weight",
        "attn.indexer.weights_proj.weight": "indexer_weights_proj_weight",
        "attn.indexer.wq_b.weight": "indexer_wq_b_weight", "attn.indexer.wq_b.scale": "indexer_wq_b_scales",
        "attn.indexer.wk.weight": "indexer_wk_weight", "attn.indexer.k_norm.weight": "indexer_k_norm_weight",
    }
    x, pre, ring, ckvs, topks = _inputs(start, rows, ratio, seed=layer)
    resident = {(layer, e) for e in range(N_EXPERTS) if e % 4 != 3}
    index_k = mx.random.normal((MAX_POS, IDX_D)).astype(mx.bfloat16)
    cands = mx.random.uniform(shape=(MAX_POS,)) > 0.3

    def fake():
        cache, ind, comp, cands0 = _source_state(start, ratio, seed=3)
        rt = types.SimpleNamespace(windows={layer: ring}, compressed_caches={layer: cache}, indexer_states={layer: ind},
                                   compressor_states={layer: comp} if comp is not None else {},
                                   shared_attn=SharedAttentionRuntime())
        store = FakeStore(0, resident)
        rt._t = lambda layer_id, name: source_weights[names[name]]
        rt._common_block_kwargs = lambda layer_id, compressed: {**w, "expert_store": store}
        sa = rt.shared_attn
        if index_only:
            sa.compress_kv, sa.index_k, sa.topk_idxs, sa.candidates = ckvs[-1], index_k, topks[0], cands
        else:
            sa.candidates = cands0
        return rt

    ref_rt = fake()
    shared0 = (ref_rt.shared_attn.compress_kv, ref_rt.shared_attn.index_k, ref_rt.shared_attn.topk_idxs,
               ref_rt.shared_attn.candidates)
    ref = []
    for r in range(rows):
        if index_only:
            y, _, ref_rt.windows[layer], _, _ = tdr.TextDecodeRuntime._decode_index_source(ref_rt, layer, x[r], pre[r],
                                                                                           start + r)
        else:
            y, _, ref_rt.windows[layer], ref_rt.compressed_caches[layer], _, _ = tdr.TextDecodeRuntime._decode_source(
                ref_rt, layer, x[r], pre[r], start + r)
        ref.append(y)
    rt = fake()
    if index_only:
        y, *_ = tdr.TextDecodeRuntime._decode_index_source_rows(rt, layer, x, pre, start, [shared0] * rows,
                                                                 row_exact=True)
    else:
        y, *_ = tdr.TextDecodeRuntime._decode_source_rows(rt, layer, x, pre, start, [shared0] * rows, row_exact=True)
    mx.eval(y, *ref)
    for r in range(rows):
        assert np.array_equal(_bits(y[r]), _bits(ref[r])), f"row {r}"


@pytest.mark.parametrize("layer,start,rows", [(0, 0, 4), (0, 126, 5), (1, 3, 2), (1, 1000, 8)])
def test_sliding_rows_bit_identical(weights, layer, start, rows) -> None:
    from cachalot.model import text_decode_runtime as tdr
    from cachalot.model.block_layer0 import layer0_block_decode
    from cachalot.model.block_sliding_window import sliding_window_block_decode
    from cachalot.model.verify_rows_blocks import sliding_window_block_rows

    w = _layer_weights(weights, layer)
    x, pre, ring, _, _ = _inputs(start, rows, 2, seed=start + layer)
    resident = {(layer, e) for e in range(N_EXPERTS) if e % 4 != 3}
    ref, rring, store = [], ring, FakeStore(0, resident)
    for r in range(rows):
        if layer == 0:
            y, p, rring, route = layer0_block_decode(x[r], start_pos=start + r, pre_mix=pre[r], window_cache=rring,
                                                     expert_store=store, **w)
        else:
            y, p, rring, route = sliding_window_block_decode(layer, x[r], start_pos=start + r, pre_mix=pre[r],
                                                             window_cache=rring, expert_store=store, **w)
        ref.append((y, p, route))
    store = FakeStore(0, resident)
    y, p, new_ring, routes = sliding_window_block_rows(layer, x, start_pos=start, pre_mix=pre, window_cache=ring,
                                                       row_exact=True, expert_store=store, **w)
    mx.eval(y, p, new_ring, rring)
    for r in range(rows):
        assert np.array_equal(_bits(y[r]), _bits(ref[r][0])), f"x row {r}"
        assert np.array_equal(_bits(p[r]), _bits(ref[r][1]))
        assert routes[r].indices.tolist() == ref[r][2].indices.tolist()
    assert np.array_equal(_bits(new_ring), _bits(rring))
    assert store.calls == [6 * rows]

    # the runtime wrapper passes the sliding-window weights
    rt = types.SimpleNamespace(windows={layer: ring})
    rt._common_block_kwargs = lambda layer_id, compressed: {**w, "expert_store": FakeStore(0, resident)}
    y2, *_ = tdr.TextDecodeRuntime._decode_sliding_rows(rt, layer, x, pre, start, row_exact=True)
    mx.eval(y2)
    assert np.array_equal(_bits(y2), _bits(y))


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_final_logits_rows_bit_identical(rows, monkeypatch) -> None:
    from cachalot.model import text_decode_runtime as tdr
    from cachalot.model.model_boundary_mlx import final_logits_decode

    mx.random.seed(rows)
    g = {"norm.weight": (1 + 0.1 * mx.random.normal((H,))).astype(mx.bfloat16),
         "head.weight": (mx.random.normal((6144, H)) * 0.02).astype(mx.bfloat16)}
    xs = [mx.random.normal((HC, H)).astype(mx.bfloat16) for _ in range(rows)]
    mixes = [mx.softmax(mx.random.normal((HC,))).astype(mx.float32) for _ in range(rows)]
    rt = types.SimpleNamespace(_global=lambda name: g[name], head_chunk_size=4096)
    for slow in (False, True):
        monkeypatch.setenv("CACHALOT_BF16_HEAD", "0" if slow else "1")
        hid, lg = tdr.TextDecodeRuntime._final_logits_rows(rt, xs, mixes)
        ref = [final_logits_decode(x, m, g["norm.weight"], g["head.weight"], norm_eps=tdr.NORM_EPS, head_chunk_size=4096)
               for x, m in zip(xs, mixes)]
        mx.eval(*hid, *lg)
        for r in range(rows):
            assert np.array_equal(_bits(hid[r]), _bits(ref[r][0]))
            assert np.array_equal(np.array(lg[r].view(mx.uint32)), np.array(ref[r][1].view(mx.uint32))), f"row {r}"
