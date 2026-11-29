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
