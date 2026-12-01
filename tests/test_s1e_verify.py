"""The S1e harness's phases (`benchmarks/s1e_verify.py`) on the stand-in runtime of `test_verify_forward`: exactness reports
bit-identity where the stand-in is exact, the rollback check passes, every timing arm leaves the runtime where it was."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import s1e_verify as s1e  # noqa: E402
from test_verify_forward import TOKENS, StandInRows, _bits, _patch  # noqa: E402,F401

from cachalot.model import text_decode_runtime as tdr  # noqa: E402


class Runtime(StandInRows):
    def __init__(self) -> None:
        super().__init__()
        self.expert_store = types.SimpleNamespace(token_trace=None, same_layer_same_walk=False, skipped_experts=0,
                                                  cache_hits=0, cache_misses=0, predicted_expired=0,
                                                  decode_miss_budget=0)

    def decode_token(self, token_id):
        return tdr.TextDecodeRuntime._decode_token_impl(self, token_id)


def _ready(n: int = 140) -> Runtime:
    rt = Runtime()
    for t in TOKENS[:n]:
        rt.decode_token(t)
    return rt


def test_phases_leave_the_runtime_unchanged() -> None:
    # The indexer K caches keep entries beyond every read bound after a rollback (by design), so the check is
    # behavioural: after all phases the runtime decodes exactly like one that never ran them.
    rt, fresh = _ready(), _ready()
    first = TOKENS[140]
    ex = s1e.exactness(rt, first, 4)
    assert ex["v1"]["bit_identical"] and ex["v2_row_exact"]["bit_identical"] and ex["v2"]["bit_identical"]
    rb = s1e.rollback_check(rt, first, 5, 10, [1, 4])
    assert all(v["accepted_rows_identical"] and v["continuation_identical"] for v in rb.values())
    tm = s1e.timing(rt, first, [1, 3], reps=2, log=lambda *_: None)
    assert set(tm) == {"1", "3"} and tm["3"]["overlap"]["layers"] == tdr.N_LAYERS
    assert rt.position == fresh.position and rt.tokens == fresh.tokens
    for t in TOKENS[140:180]:
        a, b = rt.decode_token(t), fresh.decode_token(t)
        assert np.array_equal(_bits(a.logits), _bits(b.logits))


def test_timing_arms_feed_the_same_tokens() -> None:
    rt = _ready()
    fed = s1e.greedy_block(rt, TOKENS[140], 4)
    ref = s1e.sequential(rt, fed[0], 4, forced=fed)
    s1e.rollback(rt, s1e.take_checkpoint(rt, 1), 0)  # no-op rollback at the new position is allowed
    assert ref[0] == fed


def test_rollback_check_sees_a_broken_rollback(monkeypatch) -> None:
    rt = _ready()
    real = s1e.rollback

    def broken(rt_, ckpt, accepted):
        real(rt_, ckpt, accepted)
        if accepted:  # forget to restore the windows' rejected slots
            rt_.windows = {k: (v + 0.25 if k == 5 else v) for k, v in rt_.windows.items()}

    monkeypatch.setattr(s1e, "rollback", broken)
    rb = s1e.rollback_check(rt, TOKENS[140], 5, 10, [2])
    assert not rb["2"]["continuation_identical"]


def test_fit_and_price() -> None:
    fixed, m = s1e.fit([1, 2, 3, 4], [90.0, 102.0, 114.0, 126.0])
    assert abs(fixed - 78.0) < 1e-6 and abs(m - 12.0) < 1e-6
    p = s1e.price(90.0, {2: 120.0, 4: 146.0}, 23.5)
    assert abs(p["3"] - 90.0 * 2.63 / (146.0 + 23.5)) < 1e-9 and abs(p["1"] - 90.0 * 1.78 / (120.0 + 23.5)) < 1e-9
    assert p["2"] is None and s1e.price(90.0, {4: 146.0}, None)["3"] is None
    assert np.isfinite(mx.array(1.0).item())
