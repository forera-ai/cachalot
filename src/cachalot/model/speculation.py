"""
DSpark speculative decoding in DeepSeek's decode loop (S1f of `docs/D2-BUDGET0-RECORD.md`), off by default.

`CACHALOT_DSPARK_DEPTH=d` (1-5; 0 or unset = off) makes `generation.stream_tokens` decode in rounds:

1. the DSpark draft (`dspark_draft.DSparkDraft`, the checkpoint's `mtp.*` stages) proposes d tokens from the main hidden
   state of the row that produced the pending token (the last emitted one, not yet fed);
2. one verify forward (`verify_forward.verify_rows`) feeds the pending token and the d drafts as d + 1 rows: version 2
   (MLX multi-row wo_a and experts, last-bit differences from sequential decode) by default, row-exact with
   `CACHALOT_DSPARK_ROW_EXACT=1`;
3. the rows are walked in order: row r's logits accept draft r + 1 or replace it, and the walk stops at the first
   replacement, after the bonus token of the last row, or at a stop token;
4. `spec_rollback.rollback` keeps the rows whose tokens were fed in plain decode, so the state equals sequential decode of
   the emitted tokens.

Acceptance uses the distribution plain decode samples from (`generation.shape_logits`: penalties, temperature, top-k,
top-p). Greedy: a draft is accepted when it is the argmax. Temperature above 0: the draft (which drafts greedily, so it is a
point mass) is accepted with probability p(draft); a rejection samples from p with the draft removed. That is speculative
sampling for a deterministic draft and emits tokens from exactly the target's distribution.

The loop yields one token at a time and looks after each yield:
* **Cancel:** a set `cancel` ends the round there.
* **Changed miss budget:** a changed `expert_store.decode_miss_budget` ends the round there too. This happens when the
  server lifts the budget at a tool-call opener (`CACHALOT_DECODE_TOOL_EXACT`). The rows the verify ran after that token
  under the old budget are rolled back, never emitted.

**The exact path stays plain.** While the store's miss budget is None (`CACHALOT_DECODE_MISS_BUDGET=off`, or a tool-call
block under `CACHALOT_DECODE_TOOL_EXACT`), the loop takes plain steps: there every verified row reads its missing experts,
and a rejected row's reads are wasted, which is what closed D2 on the exact path (HANDOFF 18.56). `exact_path_plain = False`
speculates there too; the exactness checks (F3, the Pareto gate) use it.

Stop, length and cancel leave the runtime exactly as the plain loop does: the stop token is not fed, every other emitted
token is (the pending one by a last `decode_token`).

The draft's 128-entry window must hold the main hidden rows of the positions before the one it drafts from. The loop
observes them from three sources: every prefill call and `finish_decoder` result (`prepare_prompt(on_result=...)`),
the kept rows of each verify, and the plain steps. The window is reset only when a request reuses nothing from the prefix
cache. A request restored from a snapshot starts with whatever the window held, which can only lower acceptance; a
snapshot carries no main hidden state, so such a request starts with one plain step.

The token trace and the routing tracer see only the plain steps (`decode_token`); the verify does not report to them.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from time import perf_counter

import mlx.core as mx

DEPTH_ENV = "CACHALOT_DSPARK_DEPTH"
ROW_EXACT_ENV = "CACHALOT_DSPARK_ROW_EXACT"
MAX_DEPTH = 5  # dspark_draft.BLOCK_SIZE: the draft proposes five tokens a block
WINDOW = 128   # dspark_draft.WINDOW_SIZE


def depth_from_env(environ=None) -> int:
    """CACHALOT_DSPARK_DEPTH as an int in 0..5 (0 = off). Anything else is an error, not a silent default."""
    env = os.environ if environ is None else environ
    raw = (env.get(DEPTH_ENV) or "0").strip()
    try:
        depth = int(raw)
    except ValueError:
        raise ValueError(f"{DEPTH_ENV}={raw!r}: expected an integer 0-{MAX_DEPTH}") from None
    if not 0 <= depth <= MAX_DEPTH:
        raise ValueError(f"{DEPTH_ENV}={depth}: expected 0-{MAX_DEPTH}")
    return depth


def row_exact_from_env(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return (env.get(ROW_EXACT_ENV) or "0").strip() == "1"


@dataclass
class SpecStats:
    rounds: int = 0
    drafted: int = 0        # draft tokens verified
    accepted: int = 0       # of those, accepted
    round_tokens: int = 0   # tokens the rounds emitted (accepted drafts plus one replacement or bonus a round, unless cut)
    plain_steps: int = 0    # decode_token steps: no main hidden yet, a depth cut to 0, or the last token's feed
    draft_s: float = 0.0
    verify_s: float = 0.0

    def add(self, other: SpecStats) -> None:
        for k, v in asdict(other).items():
            setattr(self, k, getattr(self, k) + v)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["tokens_a_round"] = self.round_tokens / self.rounds if self.rounds else None
        d["acceptance"] = self.accepted / self.drafted if self.drafted else None
        return d

    def line(self) -> str:
        if not self.rounds:
            return f"rounds 0, plain steps {self.plain_steps}"
        return (f"rounds {self.rounds}, {self.round_tokens / self.rounds:.2f} tokens a round, "
                f"accepted {self.accepted}/{self.drafted} drafts ({self.accepted / max(self.drafted, 1):.0%}), "
                f"plain steps {self.plain_steps}, draft {self.draft_s * 1e3 / self.rounds:.1f} ms a round, "
                f"verify {self.verify_s * 1e3 / self.rounds:.1f} ms a round")


def _hidden_rows(main_hidden: mx.array) -> mx.array:
    return main_hidden[None, :] if main_hidden.ndim == 1 else main_hidden


class Speculator:
    """The draft, the depth and the verify mode; `decode` is the loop. One per runtime (`rt.speculator`)."""

    def __init__(self, draft, depth: int, *, row_exact: bool = False, verify=None, rollback=None) -> None:
        if not 1 <= depth <= MAX_DEPTH:
            raise ValueError(f"depth must be 1-{MAX_DEPTH}, got {depth}")
        from cachalot.model import spec_rollback, verify_forward

        self.draft = draft
        self.depth = depth
        self.row_exact = row_exact
        self._verify = verify if verify is not None else verify_forward.verify_rows
        self._rollback = rollback if rollback is not None else spec_rollback.rollback
        self.stats = SpecStats()   # the current (or last) request
        self.total = SpecStats()   # since load
        self.exact_path_plain = True

    # ------------------------------------------------------------------ the draft's window
    @staticmethod
    def tail(result) -> tuple[mx.array, int] | None:
        """(the last <= 128 main hidden rows of a prefill / finish_decoder / decode result, the position of the first)."""
        mh = getattr(result, "main_hidden", None)
        if mh is None:
            return None
        mh = _hidden_rows(mh)
        n = mh.shape[0]
        keep = min(n, WINDOW)
        return mh[n - keep:], result.position - keep + 1

    def begin_request(self, reused: int, observed: list) -> None:
        """Before the first token: reset the window for a fresh sequence, then record the prompt rows the prefill made."""
        if self.stats.rounds or self.stats.plain_steps:
            self.total.add(self.stats)
        self.stats = SpecStats()
        if reused == 0:
            self.draft.reset()
        for item in observed:
            if item is not None:
                self.draft.observe(*item)

    def _locked(self, rt):
        lock = getattr(rt, "_gpu_lock", None)
        return lock if lock is not None else nullcontext()

    def _draft_tokens(self, rt, hidden: mx.array, anchor: int, position: int, depth: int) -> list[int]:
        t0 = perf_counter()
        with self._locked(rt):
            out = self.draft.draft(hidden.reshape(-1), anchor, position)
        self.stats.draft_s += perf_counter() - t0
        return list(out.tokens[:depth])

    # ------------------------------------------------------------------ the loop
    def decode(self, rt, result, params, *, stop_ids, cancel=None):
        """
        Generator of emitted token ids, from the state `prepare_prompt` left (`result` predicts the first token). Its return
        value (StopIteration.value, `x = yield from ...`) is (finish_reason, result, generated) with the same meaning as
        `stream_tokens`'s plain loop: `result` is what that loop's `result` would be at the end.
        """
        from cachalot.model.generation import shape_logits
        from cachalot.model.text_decode_runtime import DecodeResult

        store = getattr(rt, "expert_store", None)
        penalties_on = bool(params.frequency_penalty or params.presence_penalty or params.no_repeat_ngram_size)
        window = max(1, int(params.penalty_window))
        history: list[int] = []

        def budget():
            return getattr(store, "decode_miss_budget", None)

        def exact_path() -> bool:
            # a store that has a miss budget and has it lifted (a stand-in without the attribute is not the exact path)
            return self.exact_path_plain and store is not None and hasattr(store, "decode_miss_budget") and budget() is None

        def cancelled() -> bool:
            return cancel is not None and cancel.is_set()

        def choose(logits: mx.array, draft_token: int | None) -> tuple[int, bool]:
            shaped = shape_logits(
                logits.reshape(-1),
                temperature=params.temperature, top_p=params.top_p, top_k=params.top_k,
                recent=history[-window:] if penalties_on else None,
                frequency_penalty=params.frequency_penalty, presence_penalty=params.presence_penalty,
                no_repeat_ngram_size=params.no_repeat_ngram_size,
            )
            if params.temperature == 0:
                token = int(mx.argmax(shaped).item())
                return token, token == draft_token
            if draft_token is not None:
                p = mx.softmax(shaped)[draft_token]
                u = mx.random.uniform(dtype=mx.float32)
                mx.eval(p, u)
                if u.item() < p.item():
                    return draft_token, True
                # the residual of p after a point-mass draft: p with the draft removed, renormalised
                shaped = mx.where(mx.arange(shaped.shape[0]) == draft_token, mx.array(-mx.inf, dtype=mx.float32), shaped)
            noise = mx.random.gumbel(shape=shaped.shape, dtype=mx.float32)
            return int(mx.argmax(shaped + noise).item()), False

        generated = 0
        if params.max_new_tokens <= 0:
            return "length", result, 0
        if cancelled():
            return "cancel", result, 0
        token, _ = choose(result.logits, None)
        if token in stop_ids:
            return "stop", result, 0
        generated += 1
        if penalties_on:
            history.append(token)
        yield token

        pending = token                     # emitted, not fed yet
        hidden = None if result.main_hidden is None else _hidden_rows(result.main_hidden)[-1]
        hidden_pos = result.position        # the row that produced `pending`
        finish = "length"

        while True:
            if generated >= params.max_new_tokens:
                finish = "length"
                break
            if cancelled():
                finish = "cancel"
                break
            depth = min(self.depth, params.max_new_tokens - generated - 1, rt.max_seq_len - rt.position - 1)

            if depth <= 0 or hidden is None or hidden_pos < 1 or exact_path():
                if hidden is not None:
                    self.draft.observe(hidden[None, :], hidden_pos)  # no draft call will record this row
                result = rt.decode_token(pending)
                self.stats.plain_steps += 1
                token, _ = choose(result.logits, None)
                if token in stop_ids:
                    if result.main_hidden is not None:
                        self.draft.observe(_hidden_rows(result.main_hidden)[-1:], result.position)
                    pending = None
                    finish = "stop"
                    break
                generated += 1
                if penalties_on:
                    history.append(token)
                yield token
                pending = token
                hidden = None if result.main_hidden is None else _hidden_rows(result.main_hidden)[-1]
                hidden_pos = result.position
                continue

            if rt.position != hidden_pos + 1:
                raise RuntimeError(f"speculation out of step: runtime at {rt.position}, pending token at {hidden_pos + 1}")
            drafts = self._draft_tokens(rt, hidden, pending, hidden_pos, depth)
            start = rt.position
            t0 = perf_counter()
            res = self._verify(rt, [pending] + drafts, row_exact=self.row_exact)
            self.stats.verify_s += perf_counter() - t0
            self.stats.rounds += 1
            self.stats.drafted += len(drafts)

            kept = len(drafts) + 1
            stopped = False
            next_pending = None
            for r in range(len(drafts) + 1):
                draft_token = drafts[r] if r < len(drafts) else None
                token, accepted = choose(res.logits[r], draft_token)
                if token in stop_ids:
                    kept, stopped = r + 1, True
                    break
                generated += 1
                self.stats.round_tokens += 1
                self.stats.accepted += int(accepted)
                if penalties_on:
                    history.append(token)
                before = budget()
                yield token
                if (not accepted or draft_token is None or generated >= params.max_new_tokens or cancelled()
                        or budget() != before):
                    kept, next_pending = r + 1, token
                    break

            self._rollback(rt, res.checkpoint, kept)
            # the kept rows' positions; the last one is recorded by the next draft call unless the reply stops here
            n_obs = kept if stopped else kept - 1
            if n_obs:
                self.draft.observe(mx.stack([_hidden_rows(h)[-1] for h in res.main_hidden[:n_obs]]), start)
            last = kept - 1
            result = DecodeResult(logits=res.logits[last], hidden=res.hidden[last], routes=(), position=start + last,
                                  main_hidden=res.main_hidden[last])
            if stopped:
                pending = None
                finish = "stop"
                break
            pending = next_pending
            hidden = None if res.main_hidden[last] is None else _hidden_rows(res.main_hidden[last])[-1]
            hidden_pos = start + last

        if pending is not None:
            # the plain loop feeds every token it emitted; so does this one
            if hidden is not None:
                self.draft.observe(hidden[None, :], hidden_pos)
            result = rt.decode_token(pending)
            self.stats.plain_steps += 1
            if result.main_hidden is not None:
                self.draft.observe(_hidden_rows(result.main_hidden)[-1:], result.position)
        return finish, result, generated

    # ------------------------------------------------------------------ load
    def warm_up(self, rt, *, prompt_ids: list[int]) -> float:
        """One draft block and one verify at every row count 1 .. depth + 1 (version 2 traces its expert chain per row count:
        up to 480 ms on a first call, S1e), then a reset. Returns the seconds it took."""
        t0 = perf_counter()
        rt.reset()
        res = rt.prefill_tokens(list(prompt_ids))
        token = int(mx.argmax(res.logits.reshape(-1)).item())
        self.draft.reset()
        drafts = self._draft_tokens(rt, _hidden_rows(res.main_hidden)[-1], token, res.position, self.depth)
        for rows in range(1, self.depth + 2):
            out = self._verify(rt, [token] + drafts[:rows - 1], row_exact=self.row_exact)
            self._rollback(rt, out.checkpoint, 0)
        rt.reset()
        self.draft.reset()
        self.stats = SpecStats()
        return perf_counter() - t0


def attach(rt, depth: int, *, row_exact: bool = False, log=print) -> Speculator:
    """Load the DSpark draft for `rt` (dense tensors, then every expert packed to 2-bit, as S1d and S1e measured it), warm
    the verify up, turn on `capture_main_hidden` and set `rt.speculator`. ~1 minute and ~4.2 GiB outside the expert budget."""
    from cachalot.model.dspark_draft import N_MTP_LAYERS, N_ROUTED_EXPERTS, DSparkDraft
    from cachalot.storage.quant_affine import quantize_2bit

    t0 = perf_counter()
    draft = DSparkDraft.load(
        rt.model_path, embed_weight=rt._global("embed.weight"), head_weight=rt._global("head.weight"),
        rope_cos=rt.sliding_rope_cos, rope_sin=rt.sliding_rope_sin,
        expert_quantizer=quantize_2bit, expert_bits=2, expert_group=128,
    )
    dense = sum(t.nbytes for t in draft.tensors.values())
    for stage in range(N_MTP_LAYERS):
        for expert_id in range(N_ROUTED_EXPERTS):
            draft._quantized_expert(stage, expert_id)
    loaded = perf_counter() - t0
    spec = Speculator(draft, depth, row_exact=row_exact)
    rt.capture_main_hidden = True
    try:
        ids = list(rt.tokenizer.encode("Speculative decoding warm-up: the quick brown fox jumps over the lazy dog."))[:16]
    except Exception:
        ids = []
    warm = spec.warm_up(rt, prompt_ids=ids if len(ids) >= 2 else [1, 2, 3, 4])
    rt.speculator = spec
    log(f"DSpark speculation on: depth {depth} ({depth + 1}-row verify, "
        f"{'row-exact' if row_exact else 'version 2'}), draft {dense / 2**30:.2f} GiB dense + "
        f"{draft.resident_expert_bytes() / 2**30:.2f} GiB experts loaded in {loaded:.1f} s, warm-up {warm:.1f} s "
        f"(changes outputs; {DEPTH_ENV}, {ROW_EXACT_ENV})")
    return spec
