"""
The DSpark speculation loop (`cachalot.model.speculation`, S1f of `docs/D2-BUDGET0-RECORD.md`).

F1: on the stand-in runtime of `test_verify_forward` (real `verify_rows`, real `rollback`, version 2's rows hooks), greedy
speculation with an oracle draft that is wrong at every block index emits exactly the plain loop's tokens and leaves exactly
its state, at depths 1-5, with stop tokens and length limits falling inside a round. The loop also has to record every kept
position in the draft's window, and only kept ones. Cancel and a changed miss budget end a round there.
F2: at temperature above 0 the emitted token follows the processed target distribution.
"""

from __future__ import annotations

import threading
import types

import mlx.core as mx
import numpy as np
import pytest

import test_verify_forward as tv
from cachalot.model import generation, speculation
from cachalot.model import text_decode_runtime as tdr
from cachalot.model.generation import SamplingParams, _plain_tokens, shape_logits, stream_tokens
from cachalot.model.speculation import Speculator, depth_from_env, row_exact_from_env

PROMPT = [int(t) for t in np.random.default_rng(3).integers(0, tv.VOCAB, 131)]


@pytest.fixture(autouse=True)
def _patch(monkeypatch):
    monkeypatch.setattr(tdr, "embed_token_decode", tv._embed)
    monkeypatch.setattr(tdr, "make_identity_pre_mix_decode", lambda hc_mult: mx.ones((hc_mult,), dtype=mx.float32))
    monkeypatch.setattr(tdr, "final_logits_decode", tv._final)


class SpecRT(tv.StandInRows):
    """The stand-in with decode_token and a sequential prefill (one decode step a prompt token, main hidden per row)."""

    def decode_token(self, token_id: int):
        return tdr.TextDecodeRuntime._decode_token_impl(self, token_id)

    def prefill_tokens(self, token_ids, **_):
        outs = [self.decode_token(t) for t in token_ids]
        last = outs[-1]
        return tdr.DecodeResult(logits=last.logits, hidden=last.hidden, routes=(), position=last.position,
                                main_hidden=mx.stack([o.main_hidden for o in outs]))


class OracleDraft:
    """Proposes the plain loop's own continuation with one wrong token per block, at block index `wrong[call % len]`
    (an index of 5 or more: no wrong token). Records every window write."""

    def __init__(self, ref: list[int], n_prompt: int, wrong: list[int]) -> None:
        self.ref, self.n_prompt, self.wrong = ref, n_prompt, wrong
        self.calls = 0
        self.writes: list[tuple[int, np.ndarray]] = []

    def reset(self) -> None:
        self.writes.append(("reset", None))

    def observe(self, main_hidden, start_pos) -> None:
        rows = main_hidden[None, :] if main_hidden.ndim == 1 else main_hidden
        for i in range(rows.shape[0]):
            self.writes.append((start_pos + i, tv._bits(rows[i])))

    def draft(self, main_hidden, anchor, start_pos, *, temperature=0.0):
        self.observe(main_hidden, start_pos)
        i = start_pos + 1 - self.n_prompt  # the anchor is reply token i
        assert self.ref[i] == anchor, "anchor is not the token plain decode emitted there"
        truth = [self.ref[j] if j < len(self.ref) else 0 for j in range(i + 1, i + 6)]
        bad = self.wrong[self.calls % len(self.wrong)]
        self.calls += 1
        tokens = [(t + 1) % tv.VOCAB if k == bad else t for k, t in enumerate(truth)]
        return types.SimpleNamespace(tokens=tokens)


def _prompted(cls=SpecRT):
    rt = cls()
    res = rt.prefill_tokens(PROMPT)
    return rt, res


def _state(rt) -> list[np.ndarray]:
    """test_verify_forward._state_bits with each indexer K cache cut at its read bound: rollback leaves the rows a rejected
    verify row wrote past the bound (spec_rollback: every read is bounded by compress_len), and the next write there
    replaces them."""
    saved = {k: s.k_cache for k, s in rt.indexer_states.items()}
    sa = rt.shared_attn
    index_k = sa.index_k
    try:
        for k, s in rt.indexer_states.items():
            s.k_cache = s.k_cache[: rt.position // tdr.SOURCE_LAYERS[k]]
        if index_k is not None:  # the published K cache is one of those buffers, by reference
            sa.index_k = index_k[: rt.position // (tv.MAX_LEN // index_k.shape[0])]
        return tv._state_bits(rt)
    finally:
        for k, s in rt.indexer_states.items():
            s.k_cache = saved[k]
        sa.index_k = index_k


def _drain(gen, on_token=None):
    tokens = []
    while True:
        try:
            tok = next(gen)
        except StopIteration as done:
            return tokens, done.value
        tokens.append(tok.token if hasattr(tok, "token") else tok)
        if on_token is not None:
            on_token(len(tokens), tok)


_PLAIN: dict = {}


def _plain(params, stop=()):
    """The plain loop's run from the prompt: (state bits, tokens, finish, final result, main hidden bits by position).
    Cached per (params, stop): every test compares against the same few references."""
    key = (params, tuple(stop))
    if key in _PLAIN:
        return _PLAIN[key]
    rt, res = _prompted()
    hidden = {i: tv._bits(res.main_hidden[i]) for i in range(res.main_hidden.shape[0])}
    orig = rt.decode_token

    def decode(t):
        out = orig(t)
        hidden[out.position] = tv._bits(out.main_hidden)
        return out

    rt.decode_token = decode
    tokens, (result, finish, generated) = _drain(
        _plain_tokens(rt, res, params, set(stop), None, [], bool(params.frequency_penalty or params.no_repeat_ngram_size),
                      max(1, params.penalty_window)))
    _PLAIN[key] = (_state(rt), tokens, finish, result, hidden)
    return _PLAIN[key]


def _spec(params, depth, wrong, ref, stop=(), on_token=None, cancel=None, row_exact=False):
    rt, res = _prompted()
    draft = OracleDraft(ref, len(PROMPT), wrong)
    spec = Speculator(draft, depth, row_exact=row_exact)
    spec.begin_request(len(PROMPT), [Speculator.tail(res)])
    tokens, (finish, result, generated) = _drain(
        spec.decode(rt, res, params, stop_ids=set(stop), cancel=cancel), on_token)
    assert generated == len(tokens)
    return rt, tokens, finish, result, draft, spec


GREEDY = SamplingParams(max_new_tokens=24, temperature=0.0)


@pytest.mark.parametrize("depth", [1, 2, 3, 5])
@pytest.mark.parametrize("wrong", [[0], [3], [9], [0, 3, 9, 1, 4, 2]])
def test_greedy_speculation_equals_plain_decode(depth: int, wrong: list[int]) -> None:
    ref_state, ref, ref_finish, ref_result, ref_hidden = _plain(GREEDY)
    rt, got, finish, result, draft, spec = _spec(GREEDY, depth, wrong, ref + [0] * 8)
    assert got == ref
    assert finish == ref_finish == "length"
    assert np.array_equal(tv._bits(result.logits), tv._bits(ref_result.logits))
    for a, b in zip(_state(rt), ref_state, strict=True):
        assert np.array_equal(a, b)
    assert spec.stats.rounds > 0
    if wrong == [9]:
        # nothing is ever wrong: every round emits depth + 1 tokens until the length cut
        assert spec.stats.accepted == spec.stats.drafted


@pytest.mark.parametrize("depth", [2, 4, 5])
@pytest.mark.parametrize("max_new", [1, 2, 3, 7])
def test_length_limit_inside_a_round(depth: int, max_new: int) -> None:
    params = SamplingParams(max_new_tokens=max_new, temperature=0.0)
    ref_state, ref, _, ref_result, _ = _plain(params)
    rt, got, finish, result, _, _ = _spec(params, depth, [9], ref + [0] * 8)
    assert got == ref and finish == "length"
    assert np.array_equal(tv._bits(result.logits), tv._bits(ref_result.logits))
    for a, b in zip(_state(rt), ref_state, strict=True):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("depth", [1, 3, 5])
@pytest.mark.parametrize("stop_index", [0, 1, 2, 5, 9])
def test_stop_token_inside_a_round(depth: int, stop_index: int) -> None:
    _, full, _, _, _ = _plain(GREEDY)
    stop = full[stop_index]
    ref_state, ref, ref_finish, ref_result, _ = _plain(GREEDY, stop=[stop])
    assert ref_finish == "stop"
    rt, got, finish, result, _, _ = _spec(GREEDY, depth, [9, 2, 0], full + [0] * 8, stop=[stop])
    assert got == ref and finish == "stop"
    assert np.array_equal(tv._bits(result.logits), tv._bits(ref_result.logits))
    for a, b in zip(_state(rt), ref_state, strict=True):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("depth", [1, 3, 5])
def test_window_records_every_kept_position_and_nothing_else(depth: int) -> None:
    _, ref, _, _, ref_hidden = _plain(GREEDY)
    rt, got, _, _, draft, _ = _spec(GREEDY, depth, [0, 3, 9, 1], ref + [0] * 8)
    seen = {}
    for pos, bits in draft.writes:
        if pos == "reset":
            continue
        assert pos in ref_hidden, f"position {pos} was never fed by plain decode"
        assert np.array_equal(bits, ref_hidden[pos]), f"position {pos}: a rejected row's hidden state reached the window"
        seen[pos] = True
    last_fed = rt.position - 1
    assert set(range(len(PROMPT) - 1, last_fed + 1)) <= set(seen), "a kept position is missing from the window"


def test_prompt_rows_and_reset() -> None:
    rt, res = _prompted()
    draft = OracleDraft([], len(PROMPT), [9])
    spec = Speculator(draft, 3)
    tail = Speculator.tail(res)
    assert tail[0].shape[0] == speculation.WINDOW and tail[1] == len(PROMPT) - speculation.WINDOW
    spec.begin_request(0, [tail, None])
    assert draft.writes[0] == ("reset", None)
    assert [p for p, _ in draft.writes[1:]] == list(range(len(PROMPT) - 128, len(PROMPT)))
    draft.writes.clear()
    spec.begin_request(500, [])
    assert draft.writes == []  # a request that reused a prefix keeps the window


@pytest.mark.parametrize("cancel_after", [1, 2, 4, 6])
def test_cancel_inside_a_round_feeds_like_plain(cancel_after: int) -> None:
    def make():
        ev = threading.Event()
        return ev, (lambda n, _tok: ev.set() if n == cancel_after else None)

    ev, hook = make()
    rt0, res0 = _prompted()
    ref, (ref_result, ref_finish, _) = _drain(
        _plain_tokens(rt0, res0, GREEDY, set(), ev, [], False, 1), hook)
    assert ref_finish == "cancel" and len(ref) == cancel_after
    _, full, _, _, _ = _plain(GREEDY)
    ev2, hook2 = make()
    rt, got, finish, result, _, _ = _spec(GREEDY, 4, [9], full + [0] * 8, on_token=hook2, cancel=ev2)
    assert got == ref and finish == "cancel"
    assert np.array_equal(tv._bits(result.logits), tv._bits(ref_result.logits))
    for a, b in zip(_state(rt), _state(rt0), strict=True):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("change_at", [1, 2, 3, 5])
def test_changed_miss_budget_ends_the_round(change_at: int) -> None:
    """The tool-exact lift: no token after the change may come from a forward run under the old budget."""
    _, full, _, _, _ = _plain(GREEDY)
    rt, res = _prompted()
    rt.expert_store = types.SimpleNamespace(token_trace=None, decode_miss_budget=0)
    produced_under: list = []
    last = {"budget": None}
    orig_decode = rt.decode_token

    def decode(t):
        last["budget"] = rt.expert_store.decode_miss_budget
        return orig_decode(t)

    rt.decode_token = decode

    def verify(rt_, ids, **kw):
        last["budget"] = rt_.expert_store.decode_miss_budget
        return speculation.verify_forward.verify_rows(rt_, ids, **kw) if hasattr(speculation, "verify_forward") else \
            __import__("cachalot.model.verify_forward", fromlist=["verify_rows"]).verify_rows(rt_, ids, **kw)

    spec = Speculator(OracleDraft(full + [0] * 8, len(PROMPT), [9]), 5, verify=verify)
    spec.begin_request(len(PROMPT), [Speculator.tail(res)])

    def hook(n, _tok):
        produced_under.append(last["budget"])
        if n == change_at:
            rt.expert_store.decode_miss_budget = None

    tokens, (finish, _, _) = _drain(spec.decode(rt, res, GREEDY, stop_ids=set()), hook)
    assert tokens == full
    # token 1 comes from the prefill; every token after the change came from a forward under the new budget
    assert all(b is None for b in produced_under[change_at:]), produced_under
    # the exact path stays plain: after the lift only decode_token steps run (one per token after the change, + the last feed)
    assert spec.stats.plain_steps >= len(full) - change_at


def test_exact_path_speculates_when_allowed() -> None:
    _, full, _, _, _ = _plain(GREEDY)
    rt, res = _prompted()
    rt.expert_store = types.SimpleNamespace(token_trace=None, decode_miss_budget=None)
    spec = Speculator(OracleDraft(full + [0] * 8, len(PROMPT), [9]), 3)
    tokens, _ = _drain(spec.decode(rt, res, GREEDY, stop_ids=set()))
    assert tokens == full and spec.stats.rounds == 0
    rt, res = _prompted()
    rt.expert_store = types.SimpleNamespace(token_trace=None, decode_miss_budget=None)
    spec = Speculator(OracleDraft(full + [0] * 8, len(PROMPT), [9]), 3)
    spec.exact_path_plain = False
    tokens, _ = _drain(spec.decode(rt, res, GREEDY, stop_ids=set()))
    assert tokens == full and spec.stats.rounds > 0


def test_penalties_greedy_equal_plain() -> None:
    params = SamplingParams(max_new_tokens=30, temperature=0.0, frequency_penalty=0.7, no_repeat_ngram_size=3,
                            penalty_window=16)
    rt0, res0 = _prompted()
    ref, (ref_result, _, _) = _drain(_plain_tokens(rt0, res0, params, set(), None, [], True, 16))
    rt, got, _, result, _, _ = _spec(params, 3, [1, 9, 0], ref + [0] * 8)
    assert got == ref
    assert np.array_equal(tv._bits(result.logits), tv._bits(ref_result.logits))


def test_first_step_without_main_hidden_is_plain() -> None:
    """A snapshot-restored prompt has no main hidden state: one plain step, then rounds."""
    _, ref, _, _, _ = _plain(GREEDY)
    rt, res = _prompted()
    res = tdr.DecodeResult(logits=res.logits, hidden=res.hidden, routes=(), position=res.position)
    spec = Speculator(OracleDraft(ref + [0] * 8, len(PROMPT), [9]), 3)
    got, (finish, _, _) = _drain(spec.decode(rt, res, GREEDY, stop_ids=set()))
    assert got == ref
    assert spec.stats.plain_steps >= 2 and spec.stats.rounds > 0


def test_stream_tokens_with_a_speculator_equals_plain() -> None:
    _, ref, _, _, _ = _plain(GREEDY)
    for with_spec in (False, True):
        rt = SpecRT()
        rt.tokenizer = types.SimpleNamespace(eos_token_id=10_000)
        rt.speculator = Speculator(OracleDraft(ref + [0] * 8, len(PROMPT), [2, 9]), 3) if with_spec else None
        events = list(stream_tokens(rt, PROMPT, GREEDY, reset=False, use_prefix_cache=False))
        tokens = [e.token for e in events if e.kind == "token"]
        assert tokens == ref
        assert events[-1].kind == "done" and events[-1].finish_reason == "length"
        if with_spec:
            assert rt.speculator.stats.rounds > 0


# ---------------------------------------------------------------------------------------------------------------------
# F2: temperature
# ---------------------------------------------------------------------------------------------------------------------
class FixedRT:
    """Every forward returns the same logits; enough for the acceptance rule's distribution."""

    def __init__(self, logits: mx.array) -> None:
        self.logits = logits
        self.position = 10
        self.max_seq_len = 10_000
        self.expert_store = None

    def _res(self, pos):
        return tdr.DecodeResult(logits=self.logits, hidden=self.logits, routes=(), position=pos,
                                main_hidden=mx.zeros((3,), dtype=mx.float32))

    def decode_token(self, token_id):
        self.position += 1
        return self._res(self.position - 1)

    def verify(self, rt, ids, **_):
        start = self.position
        self.position += len(ids)
        return types.SimpleNamespace(logits=[self.logits] * len(ids), hidden=[self.logits] * len(ids),
                                     main_hidden=[mx.zeros((3,), dtype=mx.float32)] * len(ids), checkpoint=start)

    def rollback(self, rt, ckpt, kept):
        self.position = ckpt + kept


class PointDraft:
    def __init__(self, token: int) -> None:
        self.token = token

    def reset(self):
        pass

    def observe(self, *_):
        pass

    def draft(self, *_a, **_k):
        return types.SimpleNamespace(tokens=[self.token] * 5)


CHI2_DF7_P001 = 24.322  # chi-square critical value, 7 degrees of freedom, p = 0.001


@pytest.mark.parametrize("draft_token,top_p", [(2, 1.0), (5, 0.9), (0, 0.9)])
def test_temperature_acceptance_follows_the_target(draft_token: int, top_p: float) -> None:
    logits = mx.array([2.0, 1.5, 1.2, 0.3, -0.5, 0.9, -1.0, 0.0], dtype=mx.float32)
    params = SamplingParams(max_new_tokens=3, temperature=0.8, top_p=top_p)
    p = np.array(mx.softmax(shape_logits(logits, temperature=0.8, top_p=top_p)))
    mx.random.seed(7)
    n = 4000
    counts = np.zeros(8)
    accepted = 0
    for _ in range(n):
        rt = FixedRT(logits)
        spec = Speculator(PointDraft(draft_token), 1, verify=rt.verify, rollback=rt.rollback)
        res = rt._res(rt.position - 1)
        tokens, _ = _drain(spec.decode(rt, res, params, stop_ids=set()))
        counts[tokens[1]] += 1  # tokens[0] is a plain sample; tokens[1] comes from the verify's row 0
        accepted += spec.stats.accepted
    support = p > 0
    expected = p[support] * n
    chi2 = float(((counts[support] - expected) ** 2 / expected).sum())
    assert counts[~support].sum() == 0, "a token outside top-p was emitted"
    df = int(support.sum()) - 1
    assert df <= 7
    assert chi2 < CHI2_DF7_P001, (chi2, counts, expected)
    # the acceptance rate is p(draft)
    assert abs(accepted / n - p[draft_token]) < 4 * np.sqrt(max(p[draft_token] * (1 - p[draft_token]), 1e-4) / n) + 1e-3


# ---------------------------------------------------------------------------------------------------------------------
# knobs
# ---------------------------------------------------------------------------------------------------------------------
def test_depth_from_env() -> None:
    assert depth_from_env({}) == 0
    assert depth_from_env({"CACHALOT_DSPARK_DEPTH": ""}) == 0
    assert depth_from_env({"CACHALOT_DSPARK_DEPTH": " 3 "}) == 3
    for bad in ("6", "-1", "x", "2.5"):
        with pytest.raises(ValueError):
            depth_from_env({"CACHALOT_DSPARK_DEPTH": bad})
    assert row_exact_from_env({"CACHALOT_DSPARK_ROW_EXACT": "1"}) is True
    assert row_exact_from_env({}) is False
    with pytest.raises(ValueError):
        Speculator(PointDraft(0), 0)


def test_shape_logits_is_what_sample_logits_draws_from() -> None:
    logits = mx.random.normal((50,))
    recent = [1, 2, 3, 1, 2]
    for kw in (dict(temperature=0.0), dict(temperature=0.7, top_p=0.8), dict(temperature=1.0, top_k=5),
               dict(temperature=0.6, frequency_penalty=0.5, recent=recent, no_repeat_ngram_size=2)):
        mx.random.seed(11)
        a = generation.sample_logits(logits, **kw)
        shaped = shape_logits(logits, **kw)
        if kw["temperature"] == 0:
            b = int(mx.argmax(shaped).item())
        else:
            mx.random.seed(11)
            b = int(mx.argmax(shaped + mx.random.gumbel(shape=shaped.shape, dtype=mx.float32)).item())
        assert a == b


# ---------------------------------------------------------------------------------------------------------------------
# the Pareto harness's verify arm (F7): teacher forcing through the verify must line positions up with plain decode
# ---------------------------------------------------------------------------------------------------------------------
def test_pareto_teacher_forcing_through_the_verify_matches_plain(monkeypatch) -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import pareto

    monkeypatch.setattr(pareto, "TOP_K", 8)

    class TFRT(SpecRT):
        def __init__(self) -> None:
            super().__init__()
            self.tokenizer = types.SimpleNamespace(encode=lambda text: PROMPT[:40] + PROMPT[:30])
            self.expert_store = types.SimpleNamespace(token_trace=None, stats=lambda: types.SimpleNamespace(cache_misses=0))

        def reset(self) -> None:
            self.__init__()

    model = types.SimpleNamespace(runtime=TFRT())
    texts = [("a", "x"), ("b", "y")]
    plain = pareto.teacher_forced(model, texts, prefill=20, decode=11, prefill_chunk=None, ref_ids=None)
    for k in (1, 3, 4):
        got = pareto.teacher_forced(model, texts, prefill=20, decode=11, prefill_chunk=None, ref_ids=None, verify_rows=k)
        for name in ("target_logp", "ids", "logp", "top1", "group"):
            assert np.array_equal(got[name], plain[name]), (k, name)
