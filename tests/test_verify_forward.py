"""
The layer-major verify forward (`verify_forward.verify_rows`, version 1) must compute, for every row, exactly what the shipped
`TextDecodeRuntime._decode_token_impl` computes when the same tokens are decoded one at a time, and leave the same state; and a
rollback after it must continue exactly like plain decode.

The reference is the shipped `_decode_token_impl` itself, called on a stand-in runtime. The stand-in carries the real state
classes (`CompressorState`, `IndexerState`, `SharedAttentionRuntime`) and the real `compressor_forward`; its layer helpers
follow the real blocks' rules for every layer type of DeepSeek's topology (layer 0 and 1 sliding, ratio-2 and ratio-1 sources
publishing shared state, index-only sources, reuse layers, Engram at layers 1 and 14 through prefetch futures), and every one of
them reads what the earlier rows and layers wrote, with the real read bounds.
"""

from __future__ import annotations

import types

import mlx.core as mx
import numpy as np
import pytest

from cachalot.model import text_decode_runtime as tdr
from cachalot.model.compressor_mlx import CompressorState, compressor_forward
from cachalot.model.indexer_mlx import IndexerState
from cachalot.model.shared_attention import SharedAttentionRuntime
from cachalot.model.sparse_attn_mlx import get_window_topk_idxs
from cachalot.model.spec_rollback import rollback
from cachalot.model.verify_forward import verify_rows, verify_rows_impl

W, HC, DM, D, IDX_D, VOCAB, MAX_LEN = 128, 4, 16, 32, 128, 61, 1024


class _Future:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class _Engram:
    def __init__(self) -> None:
        self.history: list[int] = []

    def push(self, token_id: int):
        self.history.append(int(token_id) * 5 % 23)
        h = self.history[-3:]
        return [np.array([sum(h) + 1, len(h)]), np.array([sum(h) * 3 + 2, h[-1]])]


class StandIn:
    def __init__(self, seed: int = 0) -> None:
        mx.random.seed(seed)
        r = mx.random
        self.g = {
            "embed.weight": r.normal((VOCAB, DM)).astype(mx.bfloat16),
            "norm.weight": mx.ones((DM,), dtype=mx.bfloat16),
            "head.weight": r.normal((VOCAB, DM)).astype(mx.bfloat16),
        }
        self.w_layer = [(r.normal((D, DM)) * 0.3).astype(mx.bfloat16) for _ in range(tdr.N_LAYERS)]
        self.w_q = [(r.normal((D, DM)) * 0.3).astype(mx.bfloat16) for _ in range(tdr.N_LAYERS)]
        self.c2 = dict(norm_weight=mx.ones((D,), dtype=mx.bfloat16), wkv_weight=r.normal((D, DM)).astype(mx.bfloat16),
                       wgate_weight=r.normal((D, DM)).astype(mx.bfloat16))
        self.c1 = dict(norm_weight=mx.ones((D,), dtype=mx.bfloat16), wkv_weight=r.normal((D, DM)).astype(mx.bfloat16))
        self.w_k = r.normal((IDX_D, D)).astype(mx.bfloat16)
        self.w_iq = r.normal((IDX_D, DM)).astype(mx.bfloat16)
        self.w_out = (r.normal((DM, D)) * 0.2).astype(mx.bfloat16)
        self.engram_table = r.normal((97, DM)).astype(mx.bfloat16)
        mx.eval(*self.g.values(), *self.w_layer, *self.w_q, *self.c2.values(), *self.c1.values(), self.w_k, self.w_iq,
                self.w_out, self.engram_table)
        self._deferred = None
        self.tracer = None
        self.verbose = False
        self.capture_main_hidden = True
        self.max_seq_len = MAX_LEN
        self.head_chunk_size = 4096
        self.expert_store = types.SimpleNamespace(token_trace=None)
        self.position = 0
        self.tokens: list[int] = []
        self.engram_hash = _Engram()
        self._engram_decode_prefetch: dict = {}
        self.prefetch_issued = 0
        self.shared_attn = SharedAttentionRuntime()
        self.windows = {k: mx.zeros((W, D), dtype=mx.bfloat16) for k in range(tdr.N_LAYERS)}
        self.compressed_caches = {k: mx.zeros((MAX_LEN // ratio, D), dtype=mx.bfloat16) for k, ratio in tdr.SOURCE_LAYERS.items()}
        self.compressor_states = {k: CompressorState.create(max_batch_size=1, compress_ratio=2, head_dim=D)
                                  for k, ratio in tdr.SOURCE_LAYERS.items() if ratio == 2}
        self.indexer_states = {k: IndexerState.create(max_seq_len=MAX_LEN, compress_ratio=ratio) for k, ratio in tdr.SOURCE_LAYERS.items()}
        # decode_token's guards, used by verify_rows
        self._gpu_lock = __import__("threading").Lock()
        self._gpu_busy = False
        self._gpu_idle_since = 0.0

    # ---- hooks _decode_token_impl and verify_rows call -------------------------------------------------------------
    def _await_hotlist(self) -> None:
        pass

    def _wired_fit(self) -> None:
        pass

    def _global(self, name: str) -> mx.array:
        return self.g[name]

    def _trace_decode_route(self, layer_id, start_pos, route):
        return route

    def _start_decode_engram_prefetch(self, hash_rows) -> None:
        self._engram_decode_prefetch = {}
        for i, layer_id in enumerate(tdr.ENGRAM_LAYER_IDS):
            self.prefetch_issued += 1
            self._engram_decode_prefetch[layer_id] = _Future(self._rows(hash_rows[i]))

    def _rows(self, ids) -> mx.array:
        return self.engram_table[mx.array(np.asarray(ids) % 97)].astype(mx.float32).sum(axis=0)

    def _apply_engram(self, x, layer_id, hash_rows):
        pending = self._engram_decode_prefetch.pop(layer_id, None)
        rows = pending.result() if pending is not None else self._rows(hash_rows[tdr.ENGRAM_LAYER_IDS.index(layer_id)])
        return (x.astype(mx.float32) + 0.1 * rows).astype(x.dtype)

    # ---- the per-layer rules ---------------------------------------------------------------------------------------
    def _ring(self, layer_id, x, pos):
        v = x.astype(mx.float32).mean(axis=0).astype(mx.bfloat16)
        row = (self.w_layer[layer_id] @ v).astype(mx.bfloat16)
        ring = self.windows[layer_id]
        slot = pos % W
        ring = mx.concatenate([ring[:slot], row[None], ring[slot + 1:]], axis=0)
        idx = get_window_topk_idxs(W, seqlen=1, start_pos=pos)[0]
        keys = ring[mx.maximum(idx, 0)].astype(mx.float32)
        q = (self.w_q[layer_id] @ v).astype(mx.float32)
        attn = mx.softmax(mx.where(idx >= 0, keys @ q, -mx.inf)) @ keys
        return ring, attn, v

    def _finish(self, x, pre_mix, attn_like, layer_id):
        delta = (self.w_out @ attn_like.astype(mx.bfloat16)).astype(mx.float32)
        x = (x.astype(mx.float32) + 0.05 * delta[None, :]).astype(mx.bfloat16)
        pre_mix = pre_mix * 0.99 + 0.01 * float(layer_id + 1)
        route = types.SimpleNamespace(indices=mx.array([layer_id]), weights=mx.array([1.0]))
        return x, pre_mix, route

    def _decode_layer0(self, x, pre_mix, pos):
        ring, attn, _ = self._ring(0, x, pos)
        x, pre_mix, route = self._finish(x, pre_mix, attn, 0)
        return x, pre_mix, ring, route

    def _decode_sliding(self, layer_id, x, pre_mix, pos):
        ring, attn, _ = self._ring(layer_id, x, pos)
        x, pre_mix, route = self._finish(x, pre_mix, attn, layer_id)
        return x, pre_mix, ring, route

    def _index(self, k_cache, clen, v, layer_id):
        if clen == 0:
            return mx.zeros((0,), dtype=mx.int32), mx.zeros((D,), dtype=mx.float32)
        iscore = k_cache[:clen].astype(mx.float32) @ (self.w_iq @ v).astype(mx.float32)
        return mx.argsort(-iscore)[: min(4, clen)].astype(mx.int32), mx.full((D,), iscore.max())

    def _decode_source(self, layer_id, x, pre_mix, pos):
        ratio = tdr.SOURCE_LAYERS[layer_id]
        ring, attn, v = self._ring(layer_id, x, pos)
        if ratio == 2:
            latent = compressor_forward(v[None, None], start_pos=pos, compress_ratio=2,
                                        state=self.compressor_states[layer_id], **self.c2)
        else:
            latent = compressor_forward(v[None, None], start_pos=pos, compress_ratio=1, **self.c1)
        cache = self.compressed_caches[layer_id]
        kst = self.indexer_states[layer_id]
        if latent is not None:
            row = (pos + 1) // ratio - 1
            lat = latent.reshape(-1).astype(mx.bfloat16)
            cache = mx.concatenate([cache[:row], lat[None], cache[row + 1:]], axis=0)
            kst.k_cache[row] = (self.w_k @ lat).astype(mx.bfloat16)
        clen = (pos + 1) // ratio
        topk, score = self._index(kst.k_cache, clen, v, layer_id)
        sa = self.shared_attn
        sa.index_k, sa.topk_idxs, sa.compress_kv = kst.k_cache, topk, cache
        if ratio == 1:
            sa.candidates = mx.arange(MAX_LEN) < clen
        comp = cache[:clen][topk].astype(mx.float32).sum(axis=0) if clen else mx.zeros((D,), dtype=mx.float32)
        x, pre_mix, route = self._finish(x, pre_mix, attn + comp + score, layer_id)
        return x, pre_mix, ring, cache, route, None

    def _decode_index_source(self, layer_id, x, pre_mix, pos):
        ring, attn, v = self._ring(layer_id, x, pos)
        sa = self.shared_attn
        clen = pos + 1
        topk, score = self._index(sa.index_k, clen, v, layer_id)
        cand = sa.candidates[:clen].astype(mx.float32).sum()
        sa.topk_idxs = topk
        comp = sa.compress_kv[:clen][topk].astype(mx.float32).sum(axis=0)
        x, pre_mix, route = self._finish(x, pre_mix, attn + comp + score + cand, layer_id)
        return x, pre_mix, ring, route, None

    def _decode_reuse(self, layer_id, x, pre_mix, pos):
        ring, attn, _ = self._ring(layer_id, x, pos)
        sa = self.shared_attn
        ratio = tdr.COMPRESS_RATIO[layer_id]
        clen = (pos + 1) // ratio
        comp = (sa.compress_kv[:clen][sa.topk_idxs].astype(mx.float32).sum(axis=0) if clen and sa.topk_idxs.size
                else mx.zeros((D,), dtype=mx.float32))
        x, pre_mix, route = self._finish(x, pre_mix, attn + comp, layer_id)
        return x, pre_mix, ring, route


class StandInRows(StandIn):
    """The stand-in with version 2's multi-row hooks: each row runs the stand-in's rule for that layer kind with only the
    shared state the verify hands it for that row, and hands back what the real rows blocks return."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.rows_calls = 0

    def _decode_reuse_rows(self, layer_id, x, pre_mix, start_pos, compress_kvs, topks, *, row_exact=False):
        self.rows_calls += 1
        saved = self.shared_attn
        outs, pres, routes = [], [], []
        for r in range(x.shape[0]):
            self.shared_attn = SharedAttentionRuntime()
            self.shared_attn.compress_kv, self.shared_attn.topk_idxs = compress_kvs[r], topks[r]
            y, p, self.windows[layer_id], route = self._decode_reuse(layer_id, x[r], pre_mix[r], start_pos + r)
            outs.append(y)
            pres.append(p)
            routes.append(route)
        self.shared_attn = saved
        return mx.stack(outs), mx.stack(pres), self.windows[layer_id], routes

    def _decode_sliding_rows(self, layer_id, x, pre_mix, start_pos, *, row_exact=False):
        self.rows_calls += 1
        outs, pres, routes = [], [], []
        for r in range(x.shape[0]):
            fn = self._decode_layer0 if layer_id == 0 else (lambda *a: self._decode_sliding(layer_id, *a))
            y, p, self.windows[layer_id], route = fn(x[r], pre_mix[r], start_pos + r)
            outs.append(y)
            pres.append(p)
            routes.append(route)
        return mx.stack(outs), mx.stack(pres), self.windows[layer_id], routes

    def _with_shared(self, row_shared):
        sa = SharedAttentionRuntime()
        sa.compress_kv, sa.index_k, sa.topk_idxs, sa.candidates = row_shared
        self.shared_attn = sa
        return sa

    def _decode_source_rows(self, layer_id, x, pre_mix, start_pos, shared, *, capture=False, row_exact=False):
        self.rows_calls += 1
        saved = self.shared_attn
        outs, pres, routes, out = [], [], [], []
        for r in range(x.shape[0]):
            sa = self._with_shared(shared[r])
            y, p, self.windows[layer_id], self.compressed_caches[layer_id], route, _ = self._decode_source(
                layer_id, x[r], pre_mix[r], start_pos + r)
            c = self.compressor_states.get(layer_id)
            copies = (mx.array(c.kv_state), mx.array(c.score_state)) if capture and c is not None else None
            out.append((self.compressed_caches[layer_id], (sa.compress_kv, sa.index_k, sa.topk_idxs, sa.candidates), copies))
            outs.append(y)
            pres.append(p)
            routes.append(route)
        self.shared_attn = saved
        return mx.stack(outs), mx.stack(pres), self.windows[layer_id], routes, out

    def _decode_index_source_rows(self, layer_id, x, pre_mix, start_pos, shared, *, row_exact=False):
        self.rows_calls += 1
        saved = self.shared_attn
        outs, pres, routes, out = [], [], [], []
        for r in range(x.shape[0]):
            sa = self._with_shared(shared[r])
            y, p, self.windows[layer_id], route, _ = self._decode_index_source(layer_id, x[r], pre_mix[r], start_pos + r)
            out.append((sa.compress_kv, sa.index_k, sa.topk_idxs, sa.candidates))
            outs.append(y)
            pres.append(p)
            routes.append(route)
        self.shared_attn = saved
        return mx.stack(outs), mx.stack(pres), self.windows[layer_id], routes, out


N_REUSE = sum(1 for k in range(tdr.N_LAYERS)
              if k > 1 and k not in tdr.SOURCE_LAYERS and k not in tdr.INDEX_ONLY_SOURCE_LAYERS)


def _embed(token_id, embed, hc_mult):
    return mx.broadcast_to(embed[token_id][None, :], (hc_mult, DM)).astype(mx.bfloat16)


def _final(x, pre_mix, norm_w, head_w, *, norm_eps, head_chunk_size):
    hidden = (x.astype(mx.float32) * pre_mix.reshape(-1, 1)[:HC]).sum(axis=0)
    return hidden, head_w.astype(mx.float32) @ hidden


@pytest.fixture(autouse=True)
def _patch(monkeypatch):
    monkeypatch.setattr(tdr, "embed_token_decode", _embed)
    monkeypatch.setattr(tdr, "make_identity_pre_mix_decode", lambda hc_mult: mx.ones((hc_mult,), dtype=mx.float32))
    monkeypatch.setattr(tdr, "final_logits_decode", _final)


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32).view(mx.uint32))


def _state_bits(rt) -> list[np.ndarray]:
    out = [_bits(rt.windows[k]) for k in sorted(rt.windows)]
    out += [_bits(rt.compressed_caches[k]) for k in sorted(rt.compressed_caches)]
    out += [_bits(rt.indexer_states[k].k_cache) for k in sorted(rt.indexer_states)]
    for k in sorted(rt.compressor_states):
        out += [_bits(rt.compressor_states[k].kv_state), _bits(rt.compressor_states[k].score_state)]
    sa = rt.shared_attn
    out += [_bits(a) for a in (sa.compress_kv, sa.index_k, sa.topk_idxs, sa.candidates) if a is not None]
    out.append(np.array(rt.engram_hash.history))
    out.append(np.array(rt.tokens + [rt.position]))
    return out


TOKENS = [int(t) for t in np.random.default_rng(9).integers(0, VOCAB, 400)]


def _sequential(n: int):
    rt = StandIn()
    res = [tdr.TextDecodeRuntime._decode_token_impl(rt, t) for t in TOKENS[:n]]
    return rt, res


@pytest.mark.parametrize("cls", [StandIn, StandInRows])
@pytest.mark.parametrize("start,k", [(0, 3), (5, 5), (130, 4), (131, 8), (255, 2), (200, 1)])
def test_verify_equals_sequential_decode(start: int, k: int, cls) -> None:
    ref_rt, ref = _sequential(start + k)
    rt = cls()
    for t in TOKENS[:start]:
        tdr.TextDecodeRuntime._decode_token_impl(rt, t)
    out = verify_rows(rt, TOKENS[start:start + k])
    for r in range(k):
        assert np.array_equal(_bits(out.logits[r]), _bits(ref[start + r].logits)), f"logits row {r}"
        assert np.array_equal(_bits(out.hidden[r]), _bits(ref[start + r].hidden)), f"hidden row {r}"
        assert np.array_equal(_bits(out.main_hidden[r]), _bits(ref[start + r].main_hidden)), f"main hidden row {r}"
    for a, b in zip(_state_bits(rt), _state_bits(ref_rt), strict=True):
        assert np.array_equal(a, b)
    if cls is StandInRows:
        assert rt.rows_calls == tdr.N_LAYERS == N_REUSE + 10


@pytest.mark.parametrize("cls", [StandIn, StandInRows])
@pytest.mark.parametrize("start,k", [(130, 4), (131, 5), (200, 8)])
def test_rollback_after_verify_continues_like_plain_decode(start: int, k: int, cls) -> None:
    _, plain = _sequential(start + k + 140)
    for accepted in range(1, k + 1):
        rt = cls()
        for t in TOKENS[:start]:
            tdr.TextDecodeRuntime._decode_token_impl(rt, t)
        draft = list(TOKENS[start:start + k])
        if accepted < k:
            draft[accepted] = (draft[accepted] + 1) % VOCAB  # the first rejected row carries a wrong token
        out = verify_rows_impl(rt, draft)
        for r in range(accepted):
            assert np.array_equal(_bits(out.logits[r]), _bits(plain[start + r].logits))
        rollback(rt, out.checkpoint, accepted)
        first = start + accepted
        for p in range(first, first + 140):
            res = tdr.TextDecodeRuntime._decode_token_impl(rt, TOKENS[p])
            assert np.array_equal(_bits(res.logits), _bits(plain[p].logits)), f"accepted {accepted}: position {p}"


def test_rows_must_fit_the_sequence() -> None:
    rt = StandIn()
    rt.position = MAX_LEN - 2
    with pytest.raises(IndexError):
        verify_rows_impl(rt, [1, 2, 3])


def test_control_without_per_row_shared_state(monkeypatch) -> None:
    # If every row read the last row's published state, earlier rows' consumer layers would differ: the test must see it.
    import cachalot.model.verify_forward as vf

    monkeypatch.setattr(vf, "_install", lambda rt, shared: None)
    _, ref = _sequential(131 + 4)
    rt = StandIn()
    for t in TOKENS[:131]:
        tdr.TextDecodeRuntime._decode_token_impl(rt, t)
    out = vf.verify_rows_impl(rt, TOKENS[131:135], checkpoint=False)
    assert not all(np.array_equal(_bits(out.logits[r]), _bits(ref[131 + r].logits)) for r in range(4))


def test_version_one_is_kept(monkeypatch) -> None:
    rt = StandInRows()
    for t in TOKENS[:131]:
        tdr.TextDecodeRuntime._decode_token_impl(rt, t)
    verify_rows_impl(rt, TOKENS[131:134], multi_row=False)
    assert rt.rows_calls == 0


def test_control_rows_given_the_last_rows_shared_state() -> None:
    # If the multi-row hook received the last row's shared state for every row, earlier rows would differ.
    class LastRowOnly(StandInRows):
        def _decode_reuse_rows(self, layer_id, x, pre_mix, start_pos, compress_kvs, topks, *, row_exact=False):
            n = x.shape[0]
            return super()._decode_reuse_rows(layer_id, x, pre_mix, start_pos, [compress_kvs[-1]] * n, [topks[-1]] * n)

    _, ref = _sequential(131 + 4)
    rt = LastRowOnly()
    for t in TOKENS[:131]:
        tdr.TextDecodeRuntime._decode_token_impl(rt, t)
    out = verify_rows_impl(rt, TOKENS[131:135], checkpoint=False)
    assert not all(np.array_equal(_bits(out.logits[r]), _bits(ref[131 + r].logits)) for r in range(4))


def test_the_store_sees_one_walk_during_a_verify() -> None:
    seen = []

    class Recording(StandInRows):
        def _decode_reuse_rows(self, *a, **kw):
            seen.append(self.expert_store.same_layer_same_walk)
            return super()._decode_reuse_rows(*a, **kw)

    rt = Recording()
    rt.expert_store = types.SimpleNamespace(token_trace=None, same_layer_same_walk=False)
    for t in TOKENS[:20]:
        tdr.TextDecodeRuntime._decode_token_impl(rt, t)
    verify_rows_impl(rt, TOKENS[20:23])
    assert seen and all(seen)
    assert rt.expert_store.same_layer_same_walk is False


def test_control_source_rows_capture_only_the_last_row() -> None:
    # If the source hook reported the last row's compressed cache and compressor copies for every row, a rollback that
    # keeps fewer rows would restore the wrong state: the rollback check must see it.
    class LastCapture(StandInRows):
        def _decode_source_rows(self, *a, **kw):
            y, p, ring, routes, out = super()._decode_source_rows(*a, **kw)
            return y, p, ring, routes, [(out[-1][0], s, out[-1][2]) for _, s, _ in out]

    start, k = 131, 5
    _, plain = _sequential(start + k + 40)
    failures = 0
    for accepted in range(1, k):
        rt = LastCapture()
        for t in TOKENS[:start]:
            tdr.TextDecodeRuntime._decode_token_impl(rt, t)
        draft = list(TOKENS[start:start + k])
        draft[accepted] = (draft[accepted] + 1) % VOCAB
        out = verify_rows_impl(rt, draft)
        rollback(rt, out.checkpoint, accepted)
        for p in range(start + accepted, start + accepted + 40):
            res = tdr.TextDecodeRuntime._decode_token_impl(rt, TOKENS[p])
            if not np.array_equal(_bits(res.logits), _bits(plain[p].logits)):
                failures += 1
                break
    assert failures > 0
