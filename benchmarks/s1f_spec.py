"""
S1f of docs/D2-BUDGET0-RECORD.md: the DSpark speculation loop (`cachalot.model.speculation`) on the real model, in process,
through `generation.stream_tokens` (the loop the chat and completions APIs run).

One process, the 1017 checkpoint as `serve.sh` runs it (DI-1 prefill for long prompts). The speculator is attached once
(`speculation.attach`: draft dense tensors, every draft expert packed to 2-bit, a verify warm-up at every row count) and
switched per arm by setting `rt.speculator` to it or to None. Phases (`--phases`):

1. **exact (F3).** Budget None (the exact path, with the speculator's `exact_path_plain` off so it speculates there),
   greedy, the row-exact verify at `--depth`: for each of four 512-token
   prompts (S1d's sources), `--exact-tokens` tokens plain and speculative, fresh state each. The token streams must be
   identical. With `--long-exact N` one more prompt of N tokens (encoder-only prefill: the window is filled from
   `finish_decoder`'s rows) is compared the same way.
2. **speed (P8, F5).** Budget `--decode-miss-budget` (default 0, as served), temperature `--temperature` (default 0.6), the
   default verify unless `--row-exact`. For each prompt the arms run in ABBA order (plain, spec, spec, plain), each
   `--speed-tokens` tokens from a fresh state with the same seed. Reports decode tokens a second per arm, the ratio, and
   the loop's statistics (tokens a round, acceptance, draft and verify ms a round).
3. **long (F4).** One prompt of `--long-tokens` tokens (default 25,000), prefilled once; each arm restores its snapshot (the
   draft's window is refilled from the prefill's tail first, as a fresh prefill would leave it), ABBA, `--long-reps`
   rounds of `--speed-tokens` tokens.

F6: MLX active memory and the draft's bytes are recorded at attach.

Long runs: give Hamed the estimate first. Load ~20 s; attach ~60 s (51 s expert packing measured in S1e); exact ~4 min
(budget None at 16 GiB); speed ~4 min; long: a 25k DI-1 prefill ~150-170 s plus ~1 min a round.

    cd /Users/hamedprooshani/Projects/deepseek-v41-mac && benchmarks/settle.sh --budget-gib 16 && benchmarks/guarded_run.sh \\
      --budget-gib 16 --max-seconds 3600 --tag s1f -- env \\
      CACHALOT_MODEL_PATH=/Volumes/X10Pro/Flash4-1/DeepSeek-V4.1-Flash-1017 \\
      CACHALOT_EXPERT_BANK=/Users/hamedprooshani/DeepSeek-V4.1-Flash-1017-q2g128 \\
      CACHALOT_PAGE_CACHE=1 CACHALOT_PREFILL_ENCODER_ONLY=1 PYTHONPATH=src ~/venvs/deepseek-v41/bin/python \\
      benchmarks/s1f_spec.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def run(rt, spec, ids, params, *, on: bool, use_prefix_cache: bool = False, seed: int | None = None) -> dict:
    """One reply through stream_tokens with the speculator on or off. Returns tokens, decode seconds and the loop's stats."""
    from dataclasses import replace

    from cachalot.model.generation import stream_tokens

    rt.speculator = spec if on else None
    # the plain arm as served with the knob off: no main hidden capture (its extra eval would be charged to plain decode)
    rt.capture_main_hidden = on
    if seed is not None:
        params = replace(params, seed=seed)
    tokens, done = [], None
    for ev in stream_tokens(rt, ids, params, use_prefix_cache=use_prefix_cache):
        if ev.kind == "token":
            tokens.append(ev.token)
        elif ev.kind == "done":
            done = ev
    out = {"tokens": tokens, "decode_s": done.decode_seconds, "prefill_s": done.prefill_seconds,
           "reused": done.reused_prefix_tokens, "tok_s": len(tokens) / done.decode_seconds if done.decode_seconds else None}
    if on:
        out["stats"] = spec.stats.as_dict()
    rt.speculator = None
    return out


def summarize(pairs: list[tuple[dict, dict]]) -> dict:
    plain = [p["tok_s"] for p, _ in pairs]
    spec = [s["tok_s"] for _, s in pairs]
    ratio = [s / p for p, s in pairs]
    st = [s["stats"] for _, s in pairs]
    rounds = sum(x["rounds"] for x in st)
    return {
        "plain_tok_s_median": float(np.median(plain)), "spec_tok_s_median": float(np.median(spec)),
        "ratio_median": float(np.median(ratio)), "ratio_min": float(min(ratio)), "ratio_max": float(max(ratio)),
        "plain_ms_a_token": float(1000 / np.median(plain)), "spec_ms_a_token": float(1000 / np.median(spec)),
        "tokens_a_round": sum(x["round_tokens"] for x in st) / rounds if rounds else None,
        "acceptance": sum(x["accepted"] for x in st) / max(sum(x["drafted"] for x in st), 1),
        "draft_ms_a_round": 1000 * sum(x["draft_s"] for x in st) / rounds if rounds else None,
        "verify_ms_a_round": 1000 * sum(x["verify_s"] for x in st) / rounds if rounds else None,
        "plain_steps": sum(x["plain_steps"] for x in st),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--phases", default="exact,speed,long")
    ap.add_argument("--exact-tokens", type=int, default=48)
    ap.add_argument("--long-exact", type=int, default=0, help="also compare a prompt of this many tokens (encoder-only prefill)")
    ap.add_argument("--speed-tokens", type=int, default=128)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--decode-miss-budget", default="0", help="the speed and long phases' budget ('off' = exact)")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--row-exact", action="store_true", help="the speed and long phases with the row-exact verify")
    ap.add_argument("--long-tokens", type=int, default=25_000)
    ap.add_argument("--long-reps", type=int, default=2, help="ABBA rounds in the long phase")
    ap.add_argument("--text-file", default="docs/HANDOFF.md", help="the long prompt's text")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from _common import MODEL_PATH, RESULTS_DIR
    from cachalot.model import speculation
    from cachalot.model.generation import SamplingParams, load_official_encoding
    from cachalot.model.text_decode_runtime import TextDecodeRuntime
    from trace_routing import build_prompt, prompt_sources

    phases = set(args.phases.split(","))
    budget = None if args.decode_miss_budget == "off" else max(0, int(args.decode_miss_budget))
    max_seq = max(args.prompt_tokens, args.long_tokens if "long" in phases else 0, args.long_exact) + 1024
    payload: dict = {"args": vars(args)}
    out_path = Path(args.out) if args.out else RESULTS_DIR / "s1f_spec.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        out_path.write_text(json.dumps(payload, indent=1))

    with TextDecodeRuntime(MODEL_PATH, max_seq_len=max_seq) as rt:
        print(f"runtime ready (expert budget {rt.expert_cache_budget_bytes / 2**30:.1f} GiB, "
              f"wired {rt.mlx_wired_limit_bytes / 2**30:.1f} GiB)", flush=True)
        enc = load_official_encoding(MODEL_PATH)
        sources = prompt_sources()[:4]
        prompts = []
        for _, text in sources:
            rt.reset()
            prompts.append(build_prompt(rt, enc, text, args.prompt_tokens))
        rt.reset()

        # F6: the speculator's memory. Attach with the exact verify for the exact phase; the mode is switched after.
        mx.synchronize()
        active0 = mx.get_active_memory()
        t0 = perf_counter()
        spec = speculation.attach(rt, args.depth, row_exact=True, log=lambda m: print(m, flush=True))
        mx.synchronize()
        payload["attach"] = {"seconds": perf_counter() - t0,
                             "active_delta_gib": (mx.get_active_memory() - active0) / 2**30,
                             "draft_dense_gib": sum(t.nbytes for t in spec.draft.tensors.values()) / 2**30,
                             "draft_experts_gib": spec.draft.resident_expert_bytes() / 2**30}
        print(f"attach: {payload['attach']}", flush=True)
        save()

        if "exact" in phases:
            rt.expert_store.decode_miss_budget = None
            spec.row_exact = True
            spec.exact_path_plain = False  # speculate on the exact path: that is what F3 checks
            greedy = SamplingParams(max_new_tokens=args.exact_tokens, temperature=0.0)
            cases = list(prompts)
            if args.long_exact:
                rt.reset()
                cases.append(build_prompt(rt, enc, Path(args.text_file).read_text()[:8 * args.long_exact], args.long_exact))
            res = []
            for i, ids in enumerate(cases):
                a = run(rt, spec, ids, greedy, on=False)
                b = run(rt, spec, ids, greedy, on=True)
                first = next((j for j, (x, y) in enumerate(zip(a["tokens"], b["tokens"], strict=False)) if x != y), None)
                same = a["tokens"] == b["tokens"]
                res.append({"prompt_tokens": len(ids), "identical": same, "first_difference": first,
                            "plain_tokens": a["tokens"], "spec_tokens": b["tokens"], "stats": b["stats"]})
                print(f"exact [{i}] {len(ids)} tokens: identical={same} first_difference={first} "
                      f"tokens a round {b['stats']['tokens_a_round']}", flush=True)
            payload["exact"] = {"cases": res, "all_identical": all(r["identical"] for r in res)}
            print(f"F3: all identical = {payload['exact']['all_identical']}", flush=True)
            save()

        rt.expert_store.decode_miss_budget = budget
        spec.row_exact = args.row_exact
        spec.exact_path_plain = budget is not None  # '--decode-miss-budget off' speculates on the exact path
        params = SamplingParams(max_new_tokens=args.speed_tokens, temperature=args.temperature)

        if "speed" in phases:
            pairs, rows = [], []
            for i, ids in enumerate(prompts):
                seed = args.seed + i
                a1 = run(rt, spec, ids, params, on=False, seed=seed)
                b1 = run(rt, spec, ids, params, on=True, seed=seed)
                b2 = run(rt, spec, ids, params, on=True, seed=seed)
                a2 = run(rt, spec, ids, params, on=False, seed=seed)
                pairs += [(a1, b1), (a2, b2)]
                rows.append({k: {kk: vv for kk, vv in v.items() if kk != "tokens"} for k, v in
                             (("plain1", a1), ("spec1", b1), ("spec2", b2), ("plain2", a2))})
                print(f"speed [{i}] plain {a1['tok_s']:.2f}/{a2['tok_s']:.2f} tok/s, spec {b1['tok_s']:.2f}/{b2['tok_s']:.2f} "
                      f"tok/s, {b1['stats']['tokens_a_round']:.2f}/{b2['stats']['tokens_a_round']:.2f} tokens a round",
                      flush=True)
            payload["speed"] = {"runs": rows, "summary": summarize(pairs)}
            print(f"P8/F5 (W1, {args.prompt_tokens}-token prompts): {payload['speed']['summary']}", flush=True)
            save()

        if "long" in phases:
            rt.reset()
            text = Path(args.text_file).read_text()
            ids = build_prompt(rt, enc, text[-8 * args.long_tokens:], args.long_tokens)
            # one DI-1 prefill (finish_decoder captures the tail's main hidden rows), snapshotted with its logits: every
            # arm restores it (reused == the whole prompt), and the speculative arms start from the window a fresh
            # prefill leaves (the prompt's last 128 positions)
            rt.reset()
            rt.capture_main_hidden = True
            t0 = perf_counter()
            rt.prefill_tokens(ids, encoder_only=True)
            r = rt.finish_decoder()
            payload["long_prefill_s"] = perf_counter() - t0
            tail = spec.tail(r)
            rt.prefix_cache.add(rt.snapshot(logits=r.logits))
            print(f"long prompt {len(ids)} tokens prefilled in {payload['long_prefill_s']:.1f} s; "
                  f"tail rows {None if tail is None else tail[0].shape[0]}", flush=True)
            pairs = []
            for rep in range(args.long_reps):
                got = {}
                for j, on in enumerate((False, True, True, False)):
                    if on:
                        spec.draft.reset()
                        if tail is not None:
                            spec.draft.observe(*tail)
                    got[j] = run(rt, spec, ids, params, on=on, use_prefix_cache=True, seed=args.seed + 100 + rep)
                    if got[j]["reused"] != len(ids):
                        raise RuntimeError(f"long arm reused {got[j]['reused']} of {len(ids)} prompt tokens")
                pairs += [(got[0], got[1]), (got[3], got[2])]
                print(f"long [{rep}] plain {got[0]['tok_s']:.2f}/{got[3]['tok_s']:.2f} tok/s, "
                      f"spec {got[1]['tok_s']:.2f}/{got[2]['tok_s']:.2f} tok/s", flush=True)
            payload["long"] = {"prompt_tokens": len(ids), "tail_rows": None if tail is None else int(tail[0].shape[0]),
                               "summary": summarize(pairs)}
            print(f"F4 (W6, {len(ids)} tokens): {payload['long']['summary']}", flush=True)
            save()

    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
