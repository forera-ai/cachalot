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
* **Hamed, 2026-11-29: MLX multi-row kernels are allowed for the routed experts and wo_a** (section 4, S1b part 3).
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

### S1c, 2026-11-29 (0.87.0): rollback after a verify

`src/cachalot/model/spec_rollback.py` (`take_checkpoint`, `record_row`, `rollback`, `restore_ring`), not wired; tests
`tests/test_spec_rollback.py`.

**What decode changes, read from the source before building** (`TextDecodeRuntime._decode_token_impl`, the per-layer
blocks, `compressor_mlx`, `indexer_mlx`): window rings and compressed caches are replaced functionally; the compressor's
`kv_state`/`score_state` (layers 2, 8, 14) are written **in place** at slot pos % 2 and pooled at odd positions; the indexer
K caches are written **in place** at (pos + 1) // ratio - 1; every reader of a compressed or index-K cache is bounded by
compress_len = (pos + 1) // ratio (`indexer_decode_base`, `indexer_decode_candidate_consumer`, the three attention decode
functions); the shared published state is rewritten by source layers before consumers read it; the Engram history,
`tokens` and `position` grow by one a token.

**The contract built.** Ring slots of the rejected rows are written back from a pre-verify snapshot (required: a rejected row
overwrites a slot still inside the next query's window); the compressor buffers come back from a copy taken after the last
accepted row (required: a rejected even position overwrites slot 0, which the next odd accepted position pools with);
compressed caches and shared state come back as references after the last accepted row; the indexer K caches are left as
they are (by the read bound, a rejected row's index-K row is rewritten before any read; copying them would cost MBs a
round); lists are truncated. The expert store is not rolled back (residency never changes exact outputs; under budget 0 it
is P7's question).

* **P9 held (measured).** A stand-in runtime with the real `CompressorState`, `IndexerState`, `SharedAttentionRuntime` and
  `compressor_forward` (ratio 2 and ratio 1), and a decode step that changes them by the real rules and reads every one of
  them. For chunk starts 130, 131, 200 and 255 (both parities, past the 128 window) and K = 1, 2, 4, 5, 8, a wrong token
  injected at every index 0..K-1 (and none): after `rollback` every continuation output for the next 140 positions (a full
  ring turn) is bit-identical to plain sequential decode. Also a verify before the window fills (position 40) and two rounds in
  one sequence. 24 cases. Controls: skipping the ring restore, or leaving the rejected rows' compressor slots in place,
  breaks at least one continuation, so the test sees both defects.
* **Cost (measured, synthetic state at the real sizes: 43 rings of 128 x 512 bf16, three compressors):** checkpoint plus K
  row records 0.40-0.41 ms, a rollback 0.45-0.51 ms, each timed with its own `mx.eval`; ~0.9 ms a round at most, inside P4's
  +0 to +8 ms fixed part (in a real loop the evaluations fold into the verify's).
* **Caveat.** The stand-in follows the real mutation rules but is not the real runtime; the end-to-end check (K real decode
  steps on 1017, a rejection, rollback, continuation logits bit-identical to plain exact decode) belongs to S1e, where the
  model is loaded anyway.

**Next:** S1b, a row-exact verify forward (each layer's rows through today's one-row kernels except the bit-identical
multi-row attention) and its synthetic timing; it must leave the state in the form `record_row` expects after each row.

### S1b, part 1, 2026-11-29 (0.88.0): the trunk projections at R rows

**Design fork found first.** A verify that runs each row through today's one-row kernels is exact by construction but re-reads
every weight once per row, so a K-row verify costs about K tokens and buys nothing. The gain needs multi-row kernels that read
each weight once; they are bit-identical to sequential decode only if every row keeps the one-row kernel's arithmetic order.
That is possible in Cachalot's own Metal kernels (FP8 GEMVs, sparse attention, shared expert, router, hyper-connections, head
GEMV) and not for the ops that run on MLX's kernels (`mx.matmul` for the grouped BF16 wo_a, the routed experts'
`quantized_matmul`/`gather_qmm`), whose one-row and multi-row paths are different kernels.

**Built.** `src/cachalot/model/fp8_gemv_rows_metal.py` (`fp8_gemv_decoded_rows`, `fp8_linear_rows`): the shipped
`_gemv_v2_kernel`'s thread-to-(row, block) mapping and statements with R accumulators; each weight word is decoded once per
block and used for every row; activations are quantized by the shipped quantizer on the flattened rows (no 32-value block
straddles two rows) and passed as fp16, which holds every E4M3 value exactly, so the kernel multiplies the same floats while
reading half the activation bytes. Not wired. Three versions were measured on the way: a 32-float decode array per block (R
of 3 or more cost nearly a full one-row launch per extra row, consistent with spilled registers), per-row `block_acc[R]`
registers (better), then fp16 activations (below).

* **Exactness (measured).** `tests/test_fp8_gemv_rows_metal.py`, 49 cases: R = 1, 2, 5, 8 at six decode shapes (fused
  wq_a+wkv 1792 x 5120, wq_b 32768 x 1280, wo_b 5120 x 8192, indexer wq_b 4096 x 1280, shared w13 4608 x 5120, w2 5120 x 2304),
  with both E4M3 decodes (table and arithmetic): every row bit-identical to the shipped `fp8_linear`, and the fp32 outputs before
  the bf16 cast too.
* **Cost at R rows (measured, synthetic weights, chained launches re-reading the same weights, desktop in use, two runs plus a
  third at R 1/3/5).** Extra ms a row: wq_a+wkv 0.000-0.001 (R 2-5), 0.005 (R 8); wq_b 0.005-0.013 (R 3-5), 0.018 (R 8); wo_b
  0.002-0.009 (R 3-5), 0.037 (R 8). The grouped BF16 wo_a through `mx.matmul` with R columns: 0.054-0.061 ms at one row,
  0.125-0.130 ms flat from R = 2 to 8 (+0.018 a row at R 5), not row-exact. **The attention projections of one layer (three FP8
  plus wo_a): 0.39-0.41 ms at R = 5 against 1.15-1.20 ms for the one-row path run five times: about +1.9-2.4 ms a verified row
  over 43 layers** (wo_a via `mx.matmul`; running wo_a row by row through the exact one-row matmul would add ~2.4 ms a row).
* **A side result: the one-row case is faster than the shipped kernel and still bit-identical.** At R = 1: wq_a+wkv -13 to
  -14 %, wq_b -30 to -32 %, wo_b -21 to -24 %, shared w13 -19 to -21 %, shared w2 -21 to -22 %, indexer wq_b -2 to -4 %; over
  the 223 FP8 GEMVs of a decode token 10.8-11.1 ms against 8.2-8.6 ms: **-2.5 ms a token (three runs)**. Synthetic and
  chained, so the smaller weights partly sit in the system cache; a real token streams every layer's weights from DRAM, and the
  effect there is unmeasured. It is a candidate bit-identical floor lever of its own (`F1` in the research file, needs a model
  A/B).

**`m` so far (derived, per verified row, 43 layers):** sparse attention ~1.3 ms (S1a) + attention projections ~1.9-2.4 ms.
Not yet priced: the routed experts (the union of the rows' experts; MLX kernels), the shared expert (FP8, the rows kernel
applies), the router, hyper-connections, norms and RoPE (one-row kernels per row), the head GEMV (1.32 GB, Cachalot's own
BF16 kernel), Engram, and the per-layer host synchronisation (one per MoE layer for all rows, so shared by the rows).

**Needs Hamed (later):** whether the verify may use MLX's multi-row kernels for wo_a and the routed experts (cheaper, rows
round differently from one-row decode, so emitted tokens can differ at near-ties, as Rapid-MLX's do) or must stay row-exact
(row-by-row one-row calls for those ops, +2-3 ms a row for wo_a alone).

### F1 and a streamed re-price, 2026-11-29 (0.89.0)

**F1 on a real token (measured).** `CACHALOT_FP8_GEMV_F16ACT=1` (default off) routes the one-row decode FP8 GEMV through the
rows kernel at R = 1; the compiled MoE block keys its trace on the knob. `benchmarks/f1_fp8_f16act_ab.py` under
`guarded_run.sh --budget-gib 20`, one process, 1017 checkpoint and internal bank, exact path: a warm pass, then three ABBA
blocks of a 16-token prompt and 16 greedy tokens. The machine: Hamed's applications open (load 3.6-5.4, `siriactionsd` near
100 % CPU), settle passed at 54 GiB available. **Bit identity held on the model:** all 13 passes gave the warm pass's decoded
ids and SHA-256 of every step's logits. **Speed: no gain.** Off 90.9-96.4 ms a token (mean 93.6), on 93.7-106.0 (mean 96.2,
94.3 without the first on-pass, which also compiles the new kernels and trace); ABBA blocks on - off +5.3, +0.5, +2.0 ms.
Hit rate 74 % (each pass's prefill reloads the experts it evicted at 20 GiB; the decode requests are the same in every pass).

**Why the synthetic gain vanished.** 0.88.0's -2.5 ms re-read one weight buffer per shape, which partly stayed in the system
cache. `benchmarks/micro_trunk_rows_stream.py` uses 40 distinct copies per shape (each launch streams from DRAM): at one
row the kernel is only 1-9 % faster per launch (three runs, the second noisy), about -0.65 ms of GPU time a token, and the
real-token wiring adds one fp16-conversion dispatch per GEMV (223 a token). **F1 closed**; the knob stays, default off.

**S1b re-priced with streamed weights (measured, runs 1 and 3 agree; run 2 noisy).** A layer's attention projections (three
FP8 through the rows kernel, wo_a through `mx.matmul`): R 1 0.27 ms, R 3 0.34, R 5 0.42-0.43, R 8 0.73, against 0.28 / 0.84 /
1.39-1.41 / 2.25 ms for the one-row path run R times: **+1.5-1.7 ms a verified row** over 43 layers at R 3-5 (the cached
estimate was 1.9-2.4). wo_a streamed costs 0.10 ms at one row (0.055 cached) and ~0.147 from R 2 to 8. Shared expert rows
kernel streamed: w13 0.047 / 0.050 / 0.067 ms and w2 0.033 / 0.038-0.041 / 0.051-0.052 at R 1 / 3 / 5.

**`m` so far (derived):** attention ~1.3 + projections ~1.5-1.7 + shared expert ~0.6-0.8 (43 x (w13 + w2) extra a row at R 5)
= ~3.4-3.8 ms a verified row; routed experts, router, hyper-connections, norms, head and Engram not yet priced.

### S1b, part 2, 2026-11-29 (0.90.0): head, glue and routed experts, streamed

**Row exactness of MLX's kernels (measured).** `mx.quantized_matmul` (2-bit g128, both expert shapes) at M = 2-16 rows and the
grouped BF16 `mx.matmul` of wo_a at R = 2-8 columns do not give each row the one-row call's bits (two chance matches out of
20 cells). A row-exact verify must therefore call them once per row; the second call on the same expert or the same layer's
wo_a may find its weights in the system cache.

**Built.** `src/cachalot/model/decode_rows_metal.py`: `bf16_gemv_f32_rows` (the head GEMV with R accumulators, the 1.32 GB
read once) and `hc_mixes_rows` (the hyper-connection mixes, one threadgroup per row in one launch). Tests
`tests/test_decode_rows_metal.py`: every row bit-identical to `bf16_gemv_f32` and `hc_mixes_1d` (R 1, 2, 5, 8; 8 cases). Not
wired.

**Streamed prices (measured, `benchmarks/micro_glue_rows_stream.py`, 40 distinct buffers where weights are read, two runs,
load 3-4).** Head: one row 1.68-1.77 ms; rows kernel 1.66-1.72 / 1.70-1.76 / 2.34-2.39 ms at R 1 / 3 / 5 (~0-0.17 ms a
verified row against 1.7 for a call per row). hc mixes: one row 0.024 ms; rows kernel 0.020-0.025 ms flat from R 1 to 5
(~0.05-0.1 ms a verified row over 86 launches, against 2.0-2.1). Per-row glue still without a rows variant: hc_pre_norm 0.013,
hc_post 0.014, rms_norm 0.011, router 0.023 ms a launch, **3.8 ms a verified row** (86 + 86 + 43 + 43 launches). Routed experts,
row-exact one-row calls (three `quantized_matmul`s an expert): 0.026-0.030 ms streamed, 0.016-0.024 ms repeated at once on
the same expert; **+5.5-7.2 ms a verified row** for an overlap f of 0-0.5 with the block's earlier rows (f unknown without a
routing trace; MLX's multi-row qmm would cost about 6.3 (1 - f) ms but is not row-exact).

**`m`, assembled (derived, ms a verified row):** sparse attention 1.3 + attention projections 1.5-1.7 + shared expert 0.6-0.8
+ head 0.0-0.2 + hc mixes 0.05-0.1 + other glue 3.8 (0.3-0.5 if rows variants behave like hc mixes, hypothesis) + routed
experts 5.5-7.2 + compressor, indexer, Engram and small ops (unpriced; 2.3 ms of the token's GPU time today, an upper bound
of ~2.3 a row) = **~15-17 ms with today's per-row glue, ~12-14 ms with rows glue.** At p = 0.72 that prices D2 at roughly
1.37-1.45x (m 16) to 1.45-1.55x (m 12) at K 3-4 (section 2's table). The routed experts are now the largest term.

**Not priced and the largest risk:** the host. Today a token builds ~18 ms of graph on the CPU between 44 synchronisations.
Every op that runs once per row multiplies its share of that; ops with a rows kernel do not. Only the in-process S1e
measurement says whether the verify is GPU- or CPU-bound.

### Decision and S1b part 3, 2026-11-29 (0.91.0): MLX multi-row allowed; the glue has rows kernels

**Hamed's decision (2026-11-29): "Use MLX multi-row".** The verify may run the routed experts (`mx.quantized_matmul`) and the
grouped wo_a (`mx.matmul`) with several rows per call, so verified rows round differently from one-row decode there and the
emitted tokens can differ from sequential decode at near-ties. Everything Cachalot computes with its own kernels stays
row-exact. The knob will be off by default and output-changing; its default goes through the Pareto harness and is Hamed's.

**Built.** `decode_rows_metal`: `hc_pre_norm_rows`, `rms_norm_rows`, `hc_post_rows` (one threadgroup or grid row per row, the
one-row body with the row's arrays offset) and `route_topk_rows` (scores with R accumulators so the 384 x 5120 gate is read
once, then one top-k threadgroup per row). 16 cases bit-identical to the one-row kernels (`tests/test_decode_rows_metal.py`).
Small inputs sit in Metal's constant address space, so the row pointers are `auto`.

**Streamed prices (measured, two runs).** Glue with rows kernels: 4.1-4.5 ms a token at every R from 1 to 5 (one run's R 3 cell
noisy), i.e. **+0.06-0.07 ms a verified row** (3.7-3.8 when the glue runs per row). Routed experts through MLX multi-row qmm:
an expert 0.027 / 0.035 / 0.045 / 0.056 ms at M = 1 / 2 / 3 / 4 rows; per verified row **+6.4-6.7 ms at overlap 0, 5.3-5.5 at
0.25, 4.2-4.3 at 0.5**; row-exact one-row calls 5.4-5.9 at any overlap, so multi-row saves ~1.1-1.6 ms a row only when rows
share experts.

**`m`, reassembled (derived, ms a verified row):** attention 1.3 + projections 1.5-1.7 + shared expert 0.6-0.8 + head 0-0.2 +
hc mixes 0.05-0.1 + glue 0.06-0.07 + routed experts 4.2-6.7 + compressor, indexer, Engram, RoPE and FP8 activation quantization
(unpriced, at most ~2.3) = **~7.8-13.1 ms, central ~10.5** (overlap 0.25, small ops ~1.2). At p = 0.72 and K 3-4 that is
**~1.45-1.69x** (section 2's table, m 8-12), before the host's graph cost. Remaining unknowns for the record: overlap f and the
host (S1e), acceptance (S1d).

### S1d, 2026-11-29 (0.91.1): DSpark acceptance on 1017 under budget 0

**Method.** `benchmarks/dspark_acceptance.py` with two new options: `--decode-miss-budget 0` (the main model drops non-resident
experts, as `serve.sh` does) and `--target-temperatures 0,0.6` (the ground truth is the main model's own continuation, greedy
or sampled by the server's `sample_logits` at 0.6, top_p 1.0, seed per prompt). For a deterministic draft, matching a sampled
target has the same accepted-length distribution as speculative sampling (accept d with probability p_T(d)). One guarded
process (`--budget-gib 16`, peak wired 43.2 GiB, swap flat at 736 MB, 314 s), 1017 and its internal bank, MLX 0.32.4; the
draft's experts quantized to 2-bit at load (as in 9.20); four prompts of 512 tokens (code review, model-card summary, code
explanation, an engineering document; non-thinking chat), 128 target tokens each, 512 drafted blocks an arm.
Raw: `benchmarks/results/s1d/dspark_acceptance_1017_b0.json` (gitignored), log `benchmarks/results/guarded/s1d_20261129-170827.out`.

**Result (measured).** Per-depth acceptance, greedy: 77.5 / 56.7 / 39.1 / 28.2 / 21.6 %; at 0.6: 76.2 / 57.7 / 43.1 / 32.2 / 24.2 %.
Tokens a round by verified depth d (K = d + 1 rows):

| d | greedy | T 0.6 |
|---:|---:|---:|
| 1 | 1.78 | 1.76 |
| 2 | 2.30 | 2.30 |
| 3 | 2.63 | 2.65 |
| 4 | **2.85** | **2.89** |
| 5 | 3.00 | 3.05 |

By prompt (greedy, k1 / k5): code review 79.7 / 25.0 %, summary 75.0 / 29.8 %, code explanation 84.4 / 22.6 %, engineering
document 71.1 / 8.9 % (the weakest; its depth-5 acceptance is a third of the others'). Accepted-length histogram (0-5),
greedy: 115, 128, 100, 57, 37, 75. The draft's confidence separates hits from misses (mean +2.06 against -0.57 greedy,
+2.20 against -0.30 at 0.6), so a confidence-scheduled width (DSpark's design) has signal to work with. Draft experts touched:
1.98-2.17 of 6.72 GiB.

**Scored.** P5 (width 4, greedy, 2.3-3.0) **held**: 2.85. P6 (width 4 at 0.6, 1.9-2.7) **missed high**: 2.89; sampling at 0.6 did
not lower acceptance on these prompts (within noise of greedy). Kill rule (under 2.0) not fired.

**Price with the measured acceptance (derived; B 89.8 ms a budget-0 token, draft 20-25 ms a block unmeasured on 1017):**
`B / ((B + m d + draft) / T(d))` with T(d) from the greedy column: at m 10.5 (central) **1.61-1.69x at d 3-4**; at m 13.1
1.53-1.58x; at m 7.8 1.71-1.82x. Best depth 3-4 (K 4-5 rows) at every m. Still before the host's graph cost (S1e).

### The verify forward, version 1, 2026-11-29 (0.92.0): the layer-major orchestration, exact

`src/cachalot/model/verify_forward.py`: `verify_rows(rt, token_ids)` (under `decode_token`'s guards) and
`verify_rows_impl`. K tokens at positions p0 .. p0 + K - 1 go through the 40 layers layer by layer, every row through the
shipped one-row helpers (`_decode_layer0`, `_decode_sliding`, `_decode_source`, `_decode_index_source`, `_decode_reuse`,
`_apply_engram`, `final_logits_decode`). Version 1 reads every weight once per row, so it is not faster; it fixes the
orchestration version 2 keeps:

* per-layer state (rings, compressor, compressed and index-K caches) evolves in row order within each layer, as in
  sequential decode;
* the cross-layer `shared_attn` state is kept per row and installed before each of the row's layer calls (otherwise the last
  row's publication reaches earlier rows' consumer layers);
* each row's Engram reads are issued by the shipped `_start_decode_engram_prefetch` and installed before its Engram layers;
* the rollback state after row r (compressor copies, compressed-cache references, the row's shared state) is captured in
  the layer where it exists, so `spec_rollback.rollback(rt, result.checkpoint, accepted)` applies unchanged;
* the DSpark target hidden state (layers 37-39) is captured per row for the draft's `observe`.

**Tested (measured, `tests/test_verify_forward.py`, 11 cases).** The reference is the shipped
`TextDecodeRuntime._decode_token_impl`, called on a stand-in runtime with the real state classes and `compressor_forward` and
helpers for every DeepSeek layer type that follow the real blocks' mutation and read rules. For chunk starts 0, 5, 130, 131,
200, 255 and K 1-8: every row's logits, hidden and DSpark hidden are bit-identical to sequential decode, and every piece of
state after the verify too. Rollback after a verify with the first rejected row carrying a wrong token, at every accepted
count, continues bit-identically to plain decode for 140 positions. A control without the per-row shared state fails.

**Correction.** DeepSeek has 40 decoder layers (`N_LAYERS = 40`); the per-row prices above multiplied the per-layer costs by
43, so the attention, projection, shared-expert and glue figures are about 7 % high (`m` central ~10 ms instead of ~10.5).

**Version 2, the design (not built).** A hybrid driver: layer types with a multi-row implementation run it, the rest stay on
version 1's per-row path. First the 30 reuse layers: hc mixes (`hc_mixes_rows`), hc pre-norm (`hc_pre_norm_rows`), the fused
q/kv FP8 projection, q norm, wq_b and wo_b (`fp8_linear_rows`, `rms_norm_rows`), RoPE and the FP8 KV round trip per row, the ring
written for all rows with a pre-write snapshot, sparse attention (`sparse_attention_decode_rows`, each row's own top-k from its
shared state, the latest compressed cache read within each row's bound), wo_a through MLX with R columns, hc post
(`hc_post_rows`); then the MoE: one router launch (`route_topk_rows`) and one host sync for all rows, `get_many` per row in row
order (each row's budget-0 drops and rescaling as today, next-layer predictions per row), every distinct expert run once on the
rows that chose it (MLX multi-row qmm), each row's expert outputs summed in its own route order, the shared expert through
`fp8_linear_rows`. Test: one reuse layer on synthetic weights at the real shapes with a fake all-resident store, against
`compressed_reuse_block_decode` per row: bit-identical except where MLX multi-row runs (a tolerance there, exact when each
expert has one row). Then the source and index-source layers.

### The verify forward, version 2, 2026-11-29 (0.93.0): the reuse layers multi-row

Hamed: "Yes, build V2". `src/cachalot/model/verify_rows_blocks.py`: `compressed_reuse_block_rows` and `moe_rows_forward`;
`TextDecodeRuntime._decode_reuse_rows` wraps the first with the layer's weights; `verify_rows(..., multi_row=True)` (the
default) runs the 30 reuse layers through it, the ten other layers (0, 1, sources 2/8/14/20, index-only 24/28/32/36) still
row by row. Built as designed, with these specifics:

* RoPE per row through a new rows kernel (`decode_rows_metal.rope_apply_rows`, the one-row kernel's arithmetic with the
  row's cos/sin); the FP8 KV round trip on the flattened rows (32-value blocks stay whole).
* Compressed KV: the kernel reads the last row's published cache, each row through its own top-k and `[:compress_len]` bound;
  compressed rows below a row's bound are final once written, so every earlier row sees the values its own step would have.
* Expert store: one `get_many` for all rows' experts when the miss budget is 0 or None (the drops then equal R one-row
  requests; budget 0 keeps exactly the resident and in-flight ones), per row in row order otherwise; each row's drops rescale
  its weights as the shipped path does. Each distinct expert runs once on its rows as a traced chain (`mx.compile`, one trace
  per row count); each row adds its experts in its own route order through a padded gather (an added +0.0 is exact on a sum
  that started at +0.0). The token trace is not emitted inside a verify.
* `row_exact=True` runs wo_a and every (row, expert) pair one row at a time.
* The store: `_advance_decode_pass_locked` read a layer requested again as a new token, so in the row-by-row layers each row's
  request expired every earlier row's finished predictions for the next layer. `ResidentExpertStore.same_layer_same_walk`
  (default off; the verify sets it for its duration and restores it) keeps such a repeat in the walk. Still open: in a
  row-by-row layer, the first row's request for layer L expires a later row's finished prediction aimed at L (its target layer
  has been requested). Budget-0 drops in those ten layers and the reuse layers after them can therefore exceed sequential
  decode's until those layers run all rows at once (P7; S1e measures drops against sequential).

**Tested (measured).** `tests/test_verify_rows_blocks.py`, 31 cases, DeepSeek's decode shapes with synthetic weights (random
E4M3 trunk, BF16 wo_a, 2-bit g128 affine experts in a fake store; under budget 0 every fourth expert is not resident):
`row_exact` bit-identical to `compressed_reuse_block_decode` (with the shipped compiled MoE) in every row's output, FFN
pre-mix, route and ring at starts 0, 5, 126 (ring wrap), 300, 777, 1000, R 1-8, ratios 2 and 1, budgets None and 0, with one
store request for the layer against R; the default bit-identical at one row; the per-row budget path, the runtime wrapper, one
prefetch list for all rows, RoPE rows bit-identical. `tests/test_verify_forward.py` (23) runs every orchestration and rollback
case on both versions; a control that hands every row the last row's shared state fails; the store flag is set during the
verify and restored.

**Default mode drift (measured, same cases, budget 0).** Most rows bit-identical; a row differs when its wo_a column or an
expert it shares with another row comes out differently from MLX's multi-row product. wo_a with R columns differs from one
column in 1-5 of 8,192 values a row; the next FP8 quantization absorbs most of it. Differing rows: median 1-3 bf16 ulps, max
|diff| within 2 % of the row's max |value|, every route unchanged.

**Priced (measured, synthetic, `benchmarks/micro_verify_rows_v2.py`).** One reuse layer at position 1000, six distinct layer
copies streamed, every expert resident with 24 live experts (so far more overlap between rows than the model's 384 will give),
clean windows only (a run whose version 1 rose 55-70 % mid-run is excluded at R 4-5):

| | per extra row, a layer | x30 reuse layers |
|---|---|---|
| version 1 (one-row blocks) | 1.18-1.28 ms | 35-38 ms |
| version 2, MLX multi-row | 0.23-0.35 ms | 7-10.6 ms |
| version 2, `row_exact` | 0.25-0.43 ms | 7.5-13 ms |

At one row version 2 costs 0.1-0.3 ms a layer more than the one-row block (host graph building: 0.44 ms a layer at R 1 and
1.04 at R 5 before the traced expert chain, which then saved 0.26 / 0.32 ms a layer, in-process ABBA). These are wall times
with the host included, but the overlap and the trunk cache behaviour are the synthetic ones: S1e prices the real `m`.

### The verify forward, version 2 complete, 2026-11-29 (0.94.0): every layer multi-row

Hamed: "Source layers first". The three attention block kinds share one skeleton (`verify_rows_blocks._block_rows`: hc,
projections, RoPE, window ring, sparse attention, wo_a, wo_b, hc post, MoE, all multi-row) with a per-kind middle step
between the projections and the attention:

* **reuse** (30 layers): nothing; each row's shared compressed KV and top-k.
* **source** (2, 8, 14 at ratio 2; 20 at ratio 1 with candidates): the compressor, the indexer (`indexer_decode_base`, or
  `indexer_decode_candidate_source` at layer 20) and the compressed-cache write, called once per row in row order exactly as
  the shipped one-row block calls them (their state, the compressor buffers and the indexer K cache, is sequential). Each
  row's compressed cache, shared tuple (cache, index K, top-k, candidates) and compressor copies come back for the next
  layers and for rollback; attention reads the last row's cache within each row's bound.
* **index-only source** (24, 28, 32, 36): the candidate-consumer indexer once per row (it holds a host sync of its own,
  `.item()` on the candidate count: R syncs a layer).
* **sliding** (0, 1): window attention only.

The head: each row's final norm, then the BF16 head read once for all rows (`_final_logits_rows`, through the 0.90.0 rows
kernel). Engram at layers 1 and 14 runs per row before stacking. With every layer multi-row the store gets one request a layer
for all rows, so 0.93.0's open prediction-expiry case is left only in version 1 and the per-row miss-budget path.

**Tested (measured).** `tests/test_verify_rows_blocks.py`, 53 cases at DeepSeek's shapes with synthetic weights, from
synthetic mid-sequence state: `row_exact` bit-identical to the shipped one-row blocks run in sequence for the source (layers
8 and 14 at ratio 2 from starts 0, 1, 127, 301, 1000 with R 3-8, including an odd start that finds a half-filled
compressor; layer 20 at ratio 1 with candidates from 0, 300, 999), the index-only source (0, 57, 300, 1000) and the sliding
layers (0 and 1, ring wrap at 126). That covers every row's output, FFN pre-mix and route, the compressed cache after each
row, top-k, candidates, final indexer K and compressor state. The four runtime wrappers and the rows head (both head paths)
are bit-identical too. `tests/test_verify_forward.py` (24): every orchestration and rollback case with all four kinds through
the stand-in hooks; a control that reports the last row's capture for every row breaks rollback.

**Priced (measured parts, derived total; `micro_verify_rows_v2.py --kind`, synthetic, clean windows).** Per extra verified
row, a layer: reuse 0.23-0.35 ms, source 0.63-0.76, index-only source 0.64-0.90, sliding 0.23-0.28 (one-row blocks
1.18-1.94). The source and index-only layers stay dearer because their compressor and indexer still run per row. Assembled
over 40 layers (layer 20 assumed at the source price) and the rows head: **~12.5-18 ms a verified row, host graph building
included**, against the 7.8-13.1 (central 10) derived from parts without the host. The synthetic store has 24 live experts, so
rows share experts far more than on the model; lower overlap adds expert reads (up to ~4.2-6.7 ms a row at overlap 0-0.5,
0.91.0).

**D2 at that m (derived):** `B / ((B + m d + draft) / T(d))`, B 89.8, draft 20-25 ms (unmeasured on 1017): m 12.5 1.55-1.60x
at d 3-4; m 15 1.46-1.53x; m 18 1.37-1.44x; m 21 1.29-1.37x. Still above the 10 % stop rule at every value; S1e measures m.

### S1e instrument, 2026-11-29 (0.94.1)

`benchmarks/s1e_verify.py` (not yet run). Per context (512, 25,000 tokens; DI-1 prefill above 4,096):
* **Exactness at budget None:** K = 4 greedy tokens through `decode_token` against verify version 1, version 2 `row_exact`
  and version 2 default. Version 1 and `row_exact` should be bit-identical on the real runtime; for the default it reports
  max |diff|, top-1 and KL.
* **P9 at budget None:** verify 5 rows with row a = 1 or 4 wrong, roll back to a, decode 24 more against plain decode,
  bit for bit.
* **Timing at budget 0:** K 1-5, four rounds alternating sequential / version 2 / `row_exact` from the same state (each arm
  undone with `rollback(..., 0)`), with the store's skipped experts per arm (P7) and the rows' expert overlap f by row
  (P3, P4).
* **`--draft`:** the DSpark head's block time on real hidden states.

The summary fits `wall = fixed + m K`, takes B from the sequential arm, and prices D2 with S1d's T(d). Prediction for
the run (from 0.94.0's synthetic assembly): m 12.5-21 ms a verified row at 512 tokens, a few ms more at 25k (the indexer
rows), version 1 and `row_exact` bit-identical, P9 exact.

### S1e results, 2026-12-01 (0.94.2): the verify on 1017

Hamed: "You start it". Two guarded runs, the 1017 checkpoint, internal bank, 16 GiB, DI-1 prefill. Run 1 was the full
harness at 512 and 25,000 tokens (237 s; peak wired 58.9 GiB, compressor 9.9 GiB, free memory touched 0, pressure 1). Run 2
reran the draft and P9 phases after two harness fixes, at 512 only (101 s, peak wired 42.1 GiB). Results in
`benchmarks/results/s1e_verify_run1_20261201.json` and `s1e_verify_p9_draft.json` (not in git).

**Exactness (measured, budget None, K 4).** Version 1 and version 2 `row_exact` are bit-identical to sequential decode in
every row's logits at both contexts, on the real runtime. Version 2 default: max |diff| 4.51 at 512 and 1.46 at 25k, top-1
agreeing on every row, KL at most 6.7e-5 and 0.0086. The 25k KL is near the 0.0116 noise level of earlier gates; S1f's
Pareto gate decides whether the default or `row_exact` serves.

**P9 held (measured).** Verify 5 rows with row 1 or row 4 wrong, roll back, decode 24 + more: the accepted rows and every
continuation step bit-identical to plain decode, with the row-exact verify. Run 1's check used the default verify and
failed at step 0 by construction: its rows differ in their last bits already (harness defect, fixed).

**Timing (measured, budget 0, median of 4 alternating rounds, ms):**

| K | seq 512 | v2 512 | row_exact 512 | seq 25k | v2 25k | row_exact 25k |
|---|---|---|---|---|---|---|
| 1 | 90.1 | 91.5 | 94.3 | 76.6 | 78.5 | 78.6 |
| 2 | 179.6 | 120.8 | 126.6 | 159.1 | 103.6 | 103.0 |
| 3 | 251.3 | 135.5 | 134.8 | 244.1 | 123.2 | 128.6 |
| 4 | 308.7 | 146.3 | 150.9 | 317.2 | 142.7 | 159.1 |
| 5 | 412.5 | 171.0 | 182.0 | 384.5 | 154.3 | 171.8 |

Fit: v2 77.7 + 18.4 K at 512, 63.2 + 19.1 K at 25k; `row_exact` 20.0 and 24.2 ms a row. Five rows cost 2.41x (512) and
2.49x (25k) less than five tokens. At 512, version 2's first calls at a new row count showed outliers up to 480 ms (the traced
expert chain compiling per row count); the medians exclude them, and a server needs a warm-up.

* **P3 missed high, kill rule not fired:** m 18.4 ms a verified row at a short context (prediction 9-16, kill over 22);
  19.1 at 25k. The synthetic assembly (12.5-18) was close.
* **P4 held:** a one-row verify costs +1.4 ms (512) and +1.9 ms (25k) over a decode token (prediction +0 to +8).
* **P7 held:** dropped experts at K 4, v2 against sequential: 220 against 219 (512), 121 against 116 (25k); -3 to +4 % at
  every K (prediction +0 to +30 %).
* **Expert overlap (measured):** each added row shares 20-52 % of its experts with earlier rows at 512 and 40-56 % at 25k.

**Draft (measured).** The draft packs each of its 384 experts (FP4 read from the X10Pro checkpoint, quantized to 2-bit) the
first time it routes to it; run 1 timed 12 blocks cold, median 421.6 ms. Packed at load (51.0 s, 3.56 GiB): **23.5 ms a
block** (22.6-26.8, 23 warm blocks).

**D2 price (derived, `B T(d) / (verify(d + 1) + draft)`, S1d's acceptance from 512-token prompts):**

| depth d | 512 v2 | 512 row_exact | 25k v2 | 25k row_exact |
|---|---|---|---|---|
| 1 | 1.11x | 1.07x | 1.07x | 1.08x |
| 2 | 1.30x | 1.31x | 1.20x | 1.16x |
| 3 | **1.40x** | 1.36x | 1.21x | 1.10x |
| 4 | 1.32x | 1.25x | **1.23x** | 1.12x |

Above the 10 % stop rule at depth 2-4 at both contexts. P8 (1.35-1.6x at the best K, W1 decode) is S1f's to score; this
derivation puts short contexts inside it and 25k below it. At 25k the sequential token is cheaper (76.6 ms: fewer drops after
the long prefill warmed the cache), which lowers the price, and acceptance at 25k is not measured.

### S1f record, 2026-12-01 (0.95.0): the speculation loop in the server, predictions before the build

Hamed: "Yes, start S1f". Written before any S1f code.

**Intervention.** `CACHALOT_DSPARK_DEPTH=d` (default 0 = off, 1-5) in `stream_tokens`, the loop behind the chat and
completions APIs. At load: the DSpark draft (dense tensors, then all 384 experts packed to 2-bit as S1d and S1e did), one
verify at every row count 1 .. d + 1 to compile version 2's traced chains, and `capture_main_hidden` on. Per round:

1. Draft d tokens from the main hidden state of the row that produced the pending token.
2. Verify the pending token and the d drafts in one forward of d + 1 rows. This is version 2 by default;
   `CACHALOT_DSPARK_ROW_EXACT=1` runs it row-exact.
3. Walk the rows in order and accept each draft or replace it:
   * **Greedy:** a draft is accepted when it equals the argmax of the same processed logits `sample_logits` would use
     (penalties included).
   * **Temperature above 0:** a draft is accepted with probability p(draft) under the same processed distribution
     (temperature, top-k, top-p). On a rejection the replacement is sampled from p with the draft's token removed. This
     is exact speculative sampling for a deterministic draft.
4. Roll back the rows after the last kept one.

The loop yields tokens one at a time and checks after each yield:

* **Cancel:** on a cancel the round ends early.
* **Tool-exact lift:** a lifted miss budget also ends the round early. Rows the verify computed after the opener
  under budget 0 are never emitted, so `CACHALOT_DECODE_TOOL_EXACT` keeps its meaning.

**The exact path stays plain.** While the miss budget is None (a tool-call block, or `CACHALOT_DECODE_MISS_BUDGET=off`), the
loop takes plain steps, because there every verified row reads its misses (the 18.56 closure). `exact_path_plain = False`
lifts this for the exactness checks (F3, F7).

Stop, length and cancel leave the same state as the plain loop: the stop token is not fed, the last emitted token is.

The draft's window sees every kept position:
* the prompt rows of each prefill call;
* the rows `finish_decoder` runs (DI-1), which now capture the main hidden state;
* the kept rows of each verify.

The window is reset only when a request reuses nothing from the prefix cache.

**Predictions (each with its falsifier).**

| id | quantity | prediction | falsified if |
|---|---|---|---|
| F1 | stand-in runtime (`test_verify_forward.StandIn`, real `verify_rows` and `rollback`), greedy, an oracle draft wrong at every index, depths 1-5, stops and length limits inside a round | emitted tokens and final state identical to the plain loop | any difference |
| F2 | stand-in, temperature 0.8, top-p 0.9 | the first emitted token's frequencies over 4,000 trials match the processed target distribution (chi-square p > 0.001) | p ≤ 0.001 |
| F3 | 1017, budget None, greedy, `row_exact`, 4 prompts x 48 tokens | token streams identical to plain decode | any divergence |
| P8 | W1 decode, `serve.sh` defaults, d 3, temperature 0.6, live A/B against the knob off | 1.35-1.6x tokens a second | under 1.15x |
| F4 | W6 decode (22-27k context) | 1.1-1.3x | under 1.0x |
| F5 | live acceptance at d 3, temperature 0.6 | 2.4-2.9 tokens a round (S1d 2.65 on 512-token prompts) | under 2.0 |
| F6 | wired memory with the knob on, against off | +4.0-4.6 GiB (draft dense ~0.67 GiB, packed experts 3.56 GiB) | over +5.5 GiB |
| F7 | Pareto gate, version 2 default against `row_exact` on the teacher-forced texts | inside the noise band on NLL and KL | outside it |

**Prices and limits known before the build.**
* **Load time:** draft loading takes ~51 s at every server start with the knob on, against an S1e warm block of 23.5 ms.
* **Traces:** the token trace and the routing tracer see only the plain steps of a speculative reply.
* **Default:** stays off; turning it on is Hamed's call after F7 and P8.

## 5-8. Explanation, generalization, bottleneck after, kind

After S1e.
