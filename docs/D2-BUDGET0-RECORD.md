# Experiment record: D2 under budget 0 (DSpark speculation with a decode-shaped verify), DeepSeek-V4.1-Flash-1017

Charter section 7.2. Fields 1-3 written on 2026-11-29 (0.85.7) **before any build**; fields 4-8 are filled as the steps of
`docs/RESEARCH-SWEEP-2026-11-29.md` section 6 (S1a-S1f) run. Workload classes: W1 (short interactive decode) and W6 (Hermes,
22-27k context) for speed; W4 (code) and the Pareto battery for output.

## 1. Baseline (recorded, not re-measured this session)

* Manifest of the shipped arm: `serve.sh` defaults at 0.85.6, `CACHALOT_MODEL_PATH=/Volumes/X10Pro/Flash4-1/DeepSeek-V4.1-Flash-1017`,
  internal bank `~/DeepSeek-V4.1-Flash-1017-q2g128`, `--expert-budget-gib 48`, `CACHALOT_DECODE_MISS_BUDGET=0`,
  `CACHALOT_DECODE_TOOL_EXACT=1`, temperature 0.6, sysctl `iogpu.wired_limit_mb=88064`, MLX 0.32.4.
* W1: budget-0 mixed token 89.8 ms (11.1 tok/s), all-resident 78.3-80.1 ms (DS1017-FLOOR-SRV, 18.248).
* W6: ~85 ms floor at 25k (DS-FLOOR-CTX) plus that context's in-flight waits; live Hermes decode 9.8-10.7 tok/s on the first
  release at 22-27k (DS-LIVE-0.61.1).
* DSpark: draft block 25.3 ms (FP4 era, 9.20); acceptance 2.85 tokens a round at width 5, greedy, four short prompts, first
  release (p about 0.72). Only multi-row forward today: the prefill path, 242.6 ms + 26.9 ms a row (DS-D2-VERIFY).

## 2. Hypothesis and prediction

**Hypothesis.** Under budget 0 a decode token is one dense forward (the floor) plus small in-flight waits; a verify of K rows
costs that forward plus a marginal `m` a row and drops, not reads, the experts it does not hold. Speculation therefore
amortises the whole forward, which the exact path (18.56) could not do because every verified row paid its misses.

**Predictions (each with its falsifier).**

| id | quantity | prediction (interval) | falsified if |
|---|---|---|---|
| P1 | S1a: each row of a 2/5/8-row call of the new kernel against today's one-row kernel at its position | bit-identical (max abs diff 0) | any difference |
| P2 | S1a: kernel time per extra row at 25k, synthetic | 0.005-0.03 ms a layer | over 0.05 ms |
| P3 | S1b+S1e: `m`, the marginal ms a verified row, in-process, budget 0, short context | 9-16 ms (Rapid-MLX: ~10-13) | over 22 ms |
| P4 | S1e: fixed part of a K-row verify over one budget-0 forward | +0 to +8 ms | over +15 ms |
| P5 | S1d: accepted tokens a round at width 4, greedy, 1017, budget 0 | 2.3-3.0 (p 0.65-0.8) | under 2.0 |
| P6 | S1d: the same at temperature 0.6 | 1.9-2.7 | under 1.7 |
| P7 | S1e: dropped experts per accepted token, block K = 4 against sequential budget 0 | +0 to +30 % | over +60 % (a quality cost the Pareto harness must then price) |
| P8 | S1f: W1 decode at the best K | 1.35-1.6x over 89.8 ms (56-67 ms per accepted token) | under 1.15x |
| P9 | S1c: greedy speculative output with an oracle draft rejecting at every index, context past the 128 window | identical to plain greedy decode | any divergence |

The arithmetic behind P8 is section 3 of the research file (`(B + m (K-1) + d) / A`); the lever stays above the 10 % stop
rule for `m` up to about 30 ms at p = 0.72.

## 3. Intervention

* A new knob, off by default (name chosen at S1f, for example `CACHALOT_DSPARK_VERIFY_K`), in the DeepSeek decode loop: draft a
  DSpark block with `src/cachalot/model/dspark_draft.py`, verify K rows in one decode-shaped forward, accept the longest
  matching prefix (greedy) or by rejection sampling (temperature > 0), roll back the ring and compressed state for the rest.
* Kernel: a multi-row variant of `sparse_attention_decode_1d` reading the ring and the compressed KV in place (also removes
  the two per-token concatenations, 0.7-1.2 ms at 25k, measured 0.85.7).
* **Output-changing** as a whole: the emitted tokens follow the target's distribution, but a batched verify can round
  differently from a one-row forward wherever a multi-row kernel is not bit-identical, and budget-0 drops per row may differ
  from sequential decode (P7). The default is Hamed's call after the Pareto harness.
* Not in scope: MiniMax and GLM speculation (closed on reads, 18.7 and G4); batched multi-request decode (W7).

## 4. Result (filled per step)

### S1a, 2026-11-29 (0.86.0): the multi-row in-place sparse-attention kernel

`src/cachalot/model/sparse_attn_rows_metal.py` (`sparse_attention_decode_rows`, `window_snapshot`, `pad_index_rows`), not
wired into any decode path; tests `tests/test_sparse_attn_rows_metal.py`; timing `benchmarks/micro_sparse_attn_rows.py`.
Synthetic tensors at DeepSeek's shapes (64 heads, head_dim 512, window 128, ratio 2, 512 compressed keys a row); MLX 0.32.4;
the machine was in use for Hamed's other development (GPU timings are therefore upper bounds within a few percent).

* **P1 held (measured).** 29 cases, every output row compared bit for bit (uint16 view) with the shipped one-row kernel
  run at that row's position over the buffer the decode path concatenates: R = 1, 2, 5, 8 at chunk starts 1, 5, 120, 125
  (wrapping the ring inside the chunk), 300 and 1001; a chunk from position 0; no compressed rows; ragged top-k with 1,128
  keys (the max-keys > 1024 template). All identical. A control passes the post-write ring as the snapshot: row 0 then
  differs and the last row does not, so the test can see a wrong-slot read.
* **P2: 0.031-0.032 ms a layer per extra row at 2k, 25k and 64k** (three runs, median of five chains each), just above
  the predicted 0.005-0.03 and well under the 0.05 falsifier: held at the edge. The cost is linear in rows because each
  (head, row) is its own threadgroup and rows share no key reads. Over 40 attention layers that is **~1.3 ms a verified
  row**, against the 8-12 ms budget for `m` in the price (section 2).
* **One row in place against the shipped path (measured):** 0.049-0.050 ms against 0.046 at 2k (+0.004, the index
  resolution), 0.067 at 25k (-0.018) and 0.118 at 64k (-0.068). Eight rows: 0.272 ms against 0.29 (2k), 0.47 (25k) and
  0.87 (64k) for the shipped path run eight times. Using the kernel for ordinary one-row decode would be bit-identical and
  save ~0.5 ms a token at 25k and ~2 ms at 64k, lose ~0.1 ms at short context (derived from 30 layers); not wired, it
  belongs to the verify build.

**Next:** S1c (ring and compressed-state rollback with an injected-rejection test), then S1b (a row-exact verify forward
and its synthetic timing).

## 5-8. Explanation, generalization, bottleneck after, kind

After S1e.
