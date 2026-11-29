"""
Lever F1 on a real decode token: `CACHALOT_FP8_GEMV_F16ACT` (the one-row FP8 GEMV through `fp8_gemv_rows_metal` with fp16
activations) against the shipped GEMV, in one process, all-resident, exact path (HANDOFF 18.287).

Method (decode_resident.py's): prefill a short prompt and decode N greedy tokens; repeat from `rt.reset()`. Greedy exact decode
is deterministic, so after the first (warm, arm off) pass every pass requests only resident experts and its per-token time is the
all-resident floor. The arm is flipped between passes through the module global `fp8_linear_metal.F16ACT` (the compiled MoE block
keys its trace on it) in the order off, then ABBA repeated (A = off, B = on), so drift and warm-up fall on both arms alike.

Bit identity: every pass's decoded ids and a SHA-256 of every step's logits bytes must equal the warm pass's.

    cd /Users/hamedprooshani/Projects/deepseek-v41-mac && benchmarks/guarded_run.sh --budget-gib 36 --max-seconds 1800 \
      --tag f1 -- env CACHALOT_MODEL_PATH=/Volumes/X10Pro/Flash4-1/DeepSeek-V4.1-Flash-1017 \
      CACHALOT_EXPERT_BANK=/Users/hamedprooshani/DeepSeek-V4.1-Flash-1017-q2g128 CACHALOT_PAGE_CACHE=1 MLX_METAL_FAST_SYNCH=1 \
      PYTHONPATH=src ~/venvs/deepseek-v41/bin/python benchmarks/f1_fp8_f16act_ab.py --decode-tokens 32 --blocks 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MODEL_PATH, RESULTS_DIR, StoreSnapshot  # noqa: E402
from cachalot.model import fp8_linear_metal  # noqa: E402
from cachalot.model.generation import load_official_encoding  # noqa: E402
from cachalot.model.text_decode_runtime import TextDecodeRuntime  # noqa: E402
from trace_routing import build_prompt, prompt_sources  # noqa: E402


def one_pass(rt, ids, n_tokens):
    rt.reset()
    before = StoreSnapshot.take(rt)
    res = rt.prefill_tokens(ids)
    mx.eval(res.logits)
    token = int(res.logits.argmax().item())
    decoded, logits, step_ms = [], [], []
    t_all = perf_counter()
    for _ in range(n_tokens):
        t0 = perf_counter()
        step = rt.decode_token(token)
        token = int(step.logits.argmax().item())
        step_ms.append((perf_counter() - t0) * 1e3)
        decoded.append(token)
        logits.append(step.logits)
    total_ms = (perf_counter() - t_all) * 1e3
    delta = before.delta(StoreSnapshot.take(rt))
    req = delta.cache_hits + delta.cache_misses
    digest = hashlib.sha256()
    for lg in logits:
        digest.update(np.array(lg.astype(mx.float32)).tobytes())
    return {
        "ms_per_token": total_ms / n_tokens,
        "median_step_ms": statistics.median(step_ms),
        "hit_rate": delta.cache_hits / req if req else 0.0,
        "misses_per_token": delta.cache_misses / n_tokens,
        "ids": decoded,
        "logits_sha256": digest.hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-tokens", type=int, default=16)
    ap.add_argument("--decode-tokens", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=3, help="ABBA blocks after the warm pass")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    order = ["off"] + ["off", "on", "on", "off"] * args.blocks
    with TextDecodeRuntime(MODEL_PATH, max_seq_len=4096) as rt:
        print(f"runtime ready (expert budget {rt.expert_cache_budget_bytes / 2**30:.1f} GiB)", flush=True)
        enc = load_official_encoding(MODEL_PATH)
        _, text = prompt_sources()[0]
        ids = build_prompt(rt, enc, text, args.prompt_tokens)
        rows = []
        for i, arm in enumerate(order):
            fp8_linear_metal.F16ACT = arm == "on"
            row = one_pass(rt, ids, args.decode_tokens)
            row.update(index=i, arm=arm, warm=(i == 0))
            rows.append(row)
            same = row["ids"] == rows[0]["ids"] and row["logits_sha256"] == rows[0]["logits_sha256"]
            print(f"pass {i:2d} {arm:3s}: {row['ms_per_token']:6.2f} ms/token (median step {row['median_step_ms']:6.2f}) "
                  f"hit {row['hit_rate']:6.1%} misses/token {row['misses_per_token']:4.1f} "
                  f"{'identical' if same else 'DIFFERENT'} to the warm pass", flush=True)
        fp8_linear_metal.F16ACT = False
        # Every pass after the warm one: each pass's prefill reloads the experts it evicted, so the hit rate (prefill + decode)
        # stays under 100 % at small budgets while the decode requests are the same in every pass; misses are reported per row.
        timed = rows[1:]
        summary = {}
        for arm in ("off", "on"):
            vals = [r["ms_per_token"] for r in timed if r["arm"] == arm]
            med = [r["median_step_ms"] for r in timed if r["arm"] == arm]
            summary[arm] = {"n": len(vals), "mean_ms": statistics.mean(vals) if vals else None,
                            "min_ms": min(vals) if vals else None, "mean_median_step_ms": statistics.mean(med) if med else None}
        identical = all(r["ids"] == rows[0]["ids"] and r["logits_sha256"] == rows[0]["logits_sha256"] for r in rows)
        pairs = []
        for b in range(args.blocks):
            blk = rows[1 + 4 * b: 5 + 4 * b]
            if len(blk) == 4:
                off = (blk[0]["ms_per_token"] + blk[3]["ms_per_token"]) / 2
                on = (blk[1]["ms_per_token"] + blk[2]["ms_per_token"]) / 2
                pairs.append(on - off)
        print(f"\nall passes bit-identical to the warm pass: {identical}")
        for arm, s in summary.items():
            if s["n"]:
                print(f"arm {arm}: n {s['n']}, mean {s['mean_ms']:.2f} ms/token, min {s['min_ms']:.2f}, "
                      f"mean of median steps {s['mean_median_step_ms']:.2f}")
        if pairs:
            print(f"ABBA block differences (on - off), ms/token: {', '.join(f'{p:+.2f}' for p in pairs)}; mean {statistics.mean(pairs):+.2f}")
        out = Path(args.out) if args.out else RESULTS_DIR / "f1_fp8_f16act_ab.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"args": vars(args), "order": order, "passes": rows, "summary": summary,
                                   "identical": identical, "abba_on_minus_off": pairs}, indent=2))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
