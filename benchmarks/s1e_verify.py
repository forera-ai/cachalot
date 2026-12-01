"""
S1e of docs/D2-BUDGET0-RECORD.md: the speculative verify on the real model.

One process, the 1017 checkpoint as `serve.sh` runs it (budget 0 for timing, DI-1 prefill for long prompts). Per context
length (`--contexts`, default 512 and 25,000 tokens):

1. **Exactness (budget None, the exact path).** From the same state, K = `--exact-rows` greedy tokens by K `decode_token`
   calls against `verify_rows` version 1 (`multi_row=False`), version 2 `row_exact` and version 2 default. Version 1 and
   `row_exact` must be bit-identical in every row's logits; the default is reported (max |diff|, top-1 agreement, KL).
2. **Rollback (P9, budget None).** A verify of K rows whose row `a` carries a wrong token, `rollback(..., a)`, then
   `--rollback-tokens` decode steps, against plain decode of the same tokens: logits bit-identical at every step, for a = 1
   and a = K - 1.
3. **Timing (budget `--decode-miss-budget`, default 0).** For each K in `--rows`, `--reps` rounds in alternating order of
   three arms from the same state: K `decode_token` calls (sequential), `verify_rows` (version 2) and `verify_rows`
   (`row_exact`). Every arm is undone with `spec_rollback.rollback(..., 0)`. Per arm: wall time, the store's skipped experts
   (drops, P7) and hits. One untimed pass records each layer's routes for the rows' expert overlap f (P3, P4).
4. **Draft (`--draft`, short context only).** The DSpark draft head (2-bit experts as S1d) timed per block on real hidden
   states: the last unmeasured term of the price.

The summary fits wall = fixed + m K for version 2, prints the sequential token B, and prices D2 with S1d's acceptance from
the measured round: `B T(d) / (verify(K = d + 1) + draft)`. The draft's experts are packed before it is timed
(`--no-draft-prewarm` times it cold); `--phases` runs a subset.

Long runs: give Hamed the estimate first. Load ~20 s; a 25k DI-1 prefill ~150-170 s (22k measured 136.5 s at 34 GiB);
the rest is a few minutes per context.

    cd /Users/hamedprooshani/Projects/deepseek-v41-mac && benchmarks/settle.sh --budget-gib 16 && benchmarks/guarded_run.sh \\
      --budget-gib 16 --max-seconds 3600 --tag s1e -- env \\
      CACHALOT_MODEL_PATH=/Volumes/X10Pro/Flash4-1/DeepSeek-V4.1-Flash-1017 \\
      CACHALOT_EXPERT_BANK=/Users/hamedprooshani/DeepSeek-V4.1-Flash-1017-q2g128 \\
      CACHALOT_PAGE_CACHE=1 CACHALOT_PREFILL_ENCODER_ONLY=1 PYTHONPATH=src ~/venvs/deepseek-v41/bin/python \\
      benchmarks/s1e_verify.py --draft
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cachalot.model.spec_rollback import rollback, take_checkpoint  # noqa: E402
from cachalot.model.verify_forward import verify_rows  # noqa: E402

# S1d (0.91.1): tokens a round at verified depth 1-5, greedy
ACCEPT_T = {1: 1.78, 2: 2.30, 3: 2.63, 4: 2.85, 5: 3.00}

ARMS = ("sequential", "v2", "v2_row_exact")


# ---------------------------------------------------------------------------------------------------------------------
# phases (each takes a runtime standing at some position and leaves it there)
# ---------------------------------------------------------------------------------------------------------------------
def _argmax(logits: mx.array) -> int:
    return int(mx.argmax(logits.reshape(-1)).item())


def _store(rt):
    return getattr(rt, "expert_store", None)


def _counters(rt) -> dict:
    s = _store(rt)
    return {k: int(getattr(s, k, 0) or 0) for k in ("skipped_experts", "cache_hits", "cache_misses", "predicted_expired")}


def sequential(rt, first: int, n: int, *, forced: list[int] | None = None) -> tuple[list[int], list[mx.array]]:
    """n `decode_token` steps from `first`; greedy, or the `forced` tokens. Returns (the n tokens fed, their logits)."""
    fed, logits = [first], []
    for k in range(n):
        res = rt.decode_token(fed[-1])
        mx.eval(res.logits)
        logits.append(res.logits.reshape(-1))
        if k + 1 < n:
            fed.append(forced[k + 1] if forced is not None else _argmax(res.logits))
    return fed, logits


def greedy_block(rt, first: int, k: int) -> list[int]:
    """The model's own next k tokens fed (a draft that is all accepted), state left unchanged."""
    ckpt = take_checkpoint(rt, k)
    fed, _ = sequential(rt, first, k)
    rollback(rt, ckpt, 0)
    return fed


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32).view(mx.uint32))


def _compare(ref: list[mx.array], got: list[mx.array]) -> dict:
    exact = all(np.array_equal(_bits(a), _bits(b)) for a, b in zip(ref, got, strict=True))
    diffs, top1, kls = [], 0, []
    for a, b in zip(ref, got, strict=True):
        fa, fb = np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))
        diffs.append(float(np.max(np.abs(fa - fb))))
        top1 += int(np.argmax(fa) == np.argmax(fb))
        pa = np.exp(fa - fa.max()); pa /= pa.sum()
        lb = fb - fb.max(); lb = lb - np.log(np.exp(lb).sum())
        la = np.log(pa + 1e-30)
        kls.append(float(np.sum(pa * (la - lb))))
    return {"bit_identical": exact, "max_abs_diff": max(diffs), "top1_agree": top1 / len(ref), "kl_max": max(kls)}


def exactness(rt, first: int, k: int) -> dict:
    """Sequential decode against version 1, version 2 row_exact and version 2 default, all from the same state."""
    fed = greedy_block(rt, first, k)
    ckpt = take_checkpoint(rt, k)
    _, ref = sequential(rt, first, k, forced=fed)
    rollback(rt, ckpt, 0)
    out = {}
    for name, kw in (("v1", dict(multi_row=False)), ("v2_row_exact", dict(row_exact=True)), ("v2", {})):
        res = verify_rows(rt, fed, **kw)
        out[name] = _compare(ref, res.logits)
        rollback(rt, res.checkpoint, 0)
    return out


def rollback_check(rt, first: int, k: int, n_after: int, accepted_list: list[int], *, row_exact: bool = True) -> dict:
    """P9: verify K rows with row `a` wrong, roll back to a, decode n_after more; compare with plain decode. The verify is
    `row_exact` by default: the default verify's MLX multi-row rows differ from sequential decode in their last bits, so a
    bit-for-bit comparison of what follows would test those bits, not the rollback."""
    total = k + n_after
    ckpt0 = take_checkpoint(rt, total)
    plain_fed, plain_logits = sequential(rt, first, total)
    rollback(rt, ckpt0, 0)
    result = {}
    for a in accepted_list:
        draft = list(plain_fed[:k])
        vocab = int(rt._global("head.weight").shape[0])
        draft[a] = (draft[a] + 1) % vocab  # a token the model did not produce
        res = verify_rows(rt, draft, row_exact=row_exact)
        same_rows = all(np.array_equal(_bits(res.logits[r]), _bits(plain_logits[r])) for r in range(a))
        rollback(rt, res.checkpoint, a)
        _, after = sequential(rt, plain_fed[a], n_after + (k - a), forced=plain_fed[a:])
        same_after = [np.array_equal(_bits(x), _bits(y)) for x, y in zip(after, plain_logits[a:], strict=True)]
        result[str(a)] = {"accepted_rows_identical": same_rows, "continuation_identical": all(same_after),
                          "first_mismatch": None if all(same_after) else same_after.index(False)}
        rollback(rt, ckpt0, 0)
    return result


def time_arm(rt, arm: str, fed: list[int]) -> dict:
    k = len(fed)
    before = _counters(rt)
    mx.synchronize()
    t0 = perf_counter()
    if arm == "sequential":
        ckpt = take_checkpoint(rt, k)
        sequential(rt, fed[0], k, forced=fed)
    else:
        res = verify_rows(rt, fed, row_exact=(arm == "v2_row_exact"))
        ckpt = res.checkpoint
    mx.synchronize()
    wall = (perf_counter() - t0) * 1e3
    after = _counters(rt)
    rollback(rt, ckpt, 0)
    return {"ms": wall, **{k2: after[k2] - before[k2] for k2 in after}}


def overlap(rt, fed: list[int]) -> dict:
    """Untimed: each layer's routes per row from one version 2 verify; f = share of a row's experts an earlier row of the
    block already chose, by row index."""
    seen: dict[int, dict[int, list[int]]] = {}
    orig = rt._trace_decode_route

    def record(layer_id, pos, route):
        seen.setdefault(layer_id, {})[pos] = [int(e) for e in route.indices.tolist()]
        return orig(layer_id, pos, route)

    rt._trace_decode_route = record
    try:
        res = verify_rows(rt, fed)
    finally:
        rt._trace_decode_route = orig
    rollback(rt, res.checkpoint, 0)
    k = len(fed)
    by_row = []
    for r in range(1, k):
        shared, total = 0, 0
        for layer_rows in seen.values():
            pos = sorted(layer_rows)
            if len(pos) < k:
                continue
            earlier = {e for p in pos[:r] for e in layer_rows[p]}
            mine = layer_rows[pos[r]]
            shared += sum(e in earlier for e in mine)
            total += len(mine)
        by_row.append(shared / total if total else None)
    return {"f_by_row": by_row, "layers": len(seen)}


def fit(rows: list[int], ms: list[float]) -> tuple[float, float]:
    """Least squares wall = fixed + m K."""
    x, y = np.array(rows, float), np.array(ms, float)
    m, fixed = np.polyfit(x, y, 1)
    return float(fixed), float(m)


def price(b_ms: float, round_ms: dict[int, float], draft_ms: float | None) -> dict:
    """D2 speed-up by verified depth d from measured times: a round is one verify of K = d + 1 rows (the last emitted token
    and d drafted) plus one draft block, and yields T(d) tokens; plain decode yields one token per B."""
    out = {}
    for d, t in ACCEPT_T.items():
        k = d + 1
        if draft_ms is None or math.isnan(draft_ms) or k not in round_ms:
            out[str(d)] = None
        else:
            out[str(d)] = b_ms * t / (round_ms[k] + draft_ms)
    return out


def timing(rt, first: int, rows: list[int], reps: int, log=print) -> dict:
    out = {}
    for k in rows:
        fed = greedy_block(rt, first, k)
        arms = {a: [] for a in ARMS}
        for rep in range(reps):
            order = ARMS if rep % 2 == 0 else tuple(reversed(ARMS))
            for arm in order:
                arms[arm].append(time_arm(rt, arm, fed))
        med = {a: float(np.median([r["ms"] for r in v])) for a, v in arms.items()}
        log(f"  K {k}: sequential {med['sequential']:.1f} ms | v2 {med['v2']:.1f} | v2 row_exact {med['v2_row_exact']:.1f}"
            f" | skipped experts seq {np.median([r['skipped_experts'] for r in arms['sequential']]):.0f}"
            f" v2 {np.median([r['skipped_experts'] for r in arms['v2']]):.0f}")
        out[str(k)] = {"median_ms": med, "arms": arms}
        if k > 1:
            out[str(k)]["overlap"] = overlap(rt, fed)
    return out


def prewarm_draft(draft) -> float:
    """Pack every draft expert (FP4 read from the checkpoint, quantized to 2-bit) before timing, as a server would at
    load: the draft otherwise packs each expert the first time it routes to it, and a short timing pays that instead of the
    block. Returns the seconds it took."""
    from cachalot.model.dspark_draft import N_MTP_LAYERS, N_ROUTED_EXPERTS

    t0 = perf_counter()
    for stage in range(N_MTP_LAYERS):
        for expert_id in range(N_ROUTED_EXPERTS):
            draft._quantized_expert(stage, expert_id)
    return perf_counter() - t0


def draft_timing(rt, draft, first_result, n_blocks: int) -> tuple[dict, int]:
    """The DSpark head per block on the runtime's own hidden states (capture_main_hidden on). Returns (stats, the next
    token to feed)."""
    times = []
    token = _argmax(first_result.logits)
    for _ in range(n_blocks):
        step = rt.decode_token(token)
        mx.eval(step.logits)
        nxt = _argmax(step.logits)
        mx.synchronize()
        t0 = perf_counter()
        draft.draft(step.main_hidden, nxt, step.position)
        mx.synchronize()
        times.append((perf_counter() - t0) * 1e3)
        token = nxt
    return {"ms": times, "median_ms": float(np.median(times[1:] if len(times) > 1 else times))}, token


# ---------------------------------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", default="512,25000")
    ap.add_argument("--rows", default="1,2,3,4,5")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--exact-rows", type=int, default=4)
    ap.add_argument("--rollback-tokens", type=int, default=24)
    ap.add_argument("--warm-tokens", type=int, default=8)
    ap.add_argument("--decode-miss-budget", default="0", help="the timing phase's budget ('off' = exact)")
    ap.add_argument("--draft", action="store_true", help="also time the DSpark draft head (short context)")
    ap.add_argument("--draft-blocks", type=int, default=24)
    ap.add_argument("--no-draft-prewarm", action="store_true", help="time the draft cold (packing experts as it routes)")
    ap.add_argument("--phases", default="exactness,rollback,timing",
                    help="comma list of exactness, rollback, timing (draft runs with --draft)")
    ap.add_argument("--text-file", default="docs/HANDOFF.md", help="prompt text (cold text: not one an earlier arm read)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from _common import MODEL_PATH, RESULTS_DIR
    from cachalot.model.generation import load_official_encoding
    from cachalot.model.text_decode_runtime import TextDecodeRuntime
    from trace_routing import build_prompt

    contexts = [int(c) for c in args.contexts.split(",")]
    rows = [int(r) for r in args.rows.split(",")]
    text = Path(args.text_file).read_text()
    budget = None if args.decode_miss_budget == "off" else max(0, int(args.decode_miss_budget))
    payload = {"args": vars(args), "contexts": {}}

    with TextDecodeRuntime(MODEL_PATH, max_seq_len=max(contexts) + 512) as rt:
        print(f"runtime ready (expert budget {rt.expert_cache_budget_bytes / 2**30:.1f} GiB, "
              f"wired {rt.mlx_wired_limit_bytes / 2**30:.1f} GiB)", flush=True)
        enc = load_official_encoding(MODEL_PATH)
        draft = None
        phases = set(args.phases.split(","))
        if args.draft:
            from cachalot.model.dspark_draft import DSparkDraft
            from quant_affine import quantize_2bit

            draft = DSparkDraft.load(MODEL_PATH, embed_weight=rt._global("embed.weight"),
                                     head_weight=rt._global("head.weight"), rope_cos=rt.sliding_rope_cos,
                                     rope_sin=rt.sliding_rope_sin, expert_quantizer=quantize_2bit, expert_bits=2,
                                     expert_group=128)
            if not args.no_draft_prewarm:
                payload["draft_prewarm_s"] = prewarm_draft(draft)
                print(f"draft experts packed in {payload['draft_prewarm_s']:.1f} s "
                      f"({draft.resident_expert_bytes() / 2**30:.2f} GiB)", flush=True)
        for ci, n_ctx in enumerate(contexts):
            print(f"\n=== context {n_ctx} tokens ===", flush=True)
            rt.reset()
            # each context reads its own slice of the text (a cold prompt), at most ~4 characters a token plus margin
            span = max(20_000, 6 * n_ctx)
            ids = build_prompt(rt, enc, text[ci * 400_000:ci * 400_000 + span], n_ctx)
            rt.reset()
            rt.capture_main_hidden = draft is not None and ci == 0
            t0 = perf_counter()
            if len(ids) > 4096:
                rt.prefill_tokens(ids, encoder_only=True)
                result = rt.finish_decoder()
            else:
                result = rt.prefill_tokens(ids)
            print(f"prefill {len(ids)} tokens {perf_counter() - t0:.1f} s", flush=True)
            entry = {"prompt_tokens": len(ids)}
            if draft is not None and ci == 0:
                draft.reset()
                draft.observe(result.main_hidden, 0)
                entry["draft"], first = draft_timing(rt, draft, result, args.draft_blocks)
                print(f"draft block median {entry['draft']['median_ms']:.1f} ms", flush=True)
                rt.capture_main_hidden = False
            else:
                first = _argmax(result.logits)
            _, warm = sequential(rt, first, args.warm_tokens)
            first = _argmax(warm[-1])

            rt.expert_store.decode_miss_budget = None
            if "exactness" in phases:
                entry["exactness"] = exactness(rt, first, args.exact_rows)
                print(f"exactness (budget None, K {args.exact_rows}): {entry['exactness']}", flush=True)
            k = max(rows)
            if "rollback" in phases:
                entry["rollback"] = rollback_check(rt, first, k, args.rollback_tokens, [1, k - 1])
                print(f"rollback (budget None, K {k}, row_exact verify): {entry['rollback']}", flush=True)

            rt.expert_store.decode_miss_budget = budget
            if "timing" not in phases:
                payload["contexts"][str(n_ctx)] = entry
                continue
            print(f"timing (budget {budget}):", flush=True)
            entry["timing"] = timing(rt, first, rows, args.reps)
            seq1 = entry["timing"][str(rows[0])]["median_ms"]["sequential"] / rows[0]
            fixed, m = fit(rows, [entry["timing"][str(r)]["median_ms"]["v2"] for r in rows])
            fixed_x, m_x = fit(rows, [entry["timing"][str(r)]["median_ms"]["v2_row_exact"] for r in rows])
            d_ms = payload["contexts"].get(str(contexts[0]), {}).get("draft", {}).get("median_ms") if ci else \
                entry.get("draft", {}).get("median_ms")
            entry["summary"] = {"B_ms": seq1, "v2_fixed_ms": fixed, "v2_m_ms": m, "row_exact_fixed_ms": fixed_x,
                                "row_exact_m_ms": m_x, "draft_ms": d_ms,
                                "d2_price_by_depth": price(seq1, {r: entry["timing"][str(r)]["median_ms"]["v2"] for r in rows},
                                                           d_ms)}
            print(f"summary: {entry['summary']}", flush=True)
            payload["contexts"][str(n_ctx)] = entry

    out = Path(args.out) if args.out else RESULTS_DIR / "s1e_verify.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
