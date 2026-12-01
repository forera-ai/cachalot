# Research sweep, 2026-11-29: what changed outside since 2026-11-17, and which levers it reopens

Hamed, 2026-11-29: "It has been days from the last time we developed on this project. Do a deep research and check online
and available resources to see if there are any new technologies or projects which would help us to improve the cachalot by
speed/accuracy/or any other lever and if there was something accountable, start by planning and checking that levers. Since
currently I am working on some developments, maybe memory-heavy tasks on model actual tests won't be easily possible so,
prioritize them accordingly."

Runtime 0.85.6 (683e1b2), MLX 0.32.4 in the venv, macOS 27.3. Nothing in `src/` changed. Labels as in the charter: *measured*
(ours, with its source), *reported* (a third party's own number, not reproduced here), *derived* (arithmetic from measured or
reported inputs), *hypothesis*. Statements about papers come from abstracts and search snippets unless a section says it read
the source. Sources at the end.

## 0. The answer in five lines

1. **The largest new fact is Rapid-MLX's DeepSeek V4.1 decode on our exact chip and checkpoint** (section 2): a target-only
   step of 30.5-34.7 ms on an M3 Ultra with V4.1-Flash-1017 (reported), against our all-resident floor of 76.7-78.0 ms
   (DS1017-FLOOR-SRV, measured). On 2026-10-03 our research file recorded the same project at 9.58 tok/s; the gap opened
   since then and its engineering notes are public (Apache-2.0).
2. **D2 (DSpark speculative decoding) was held on constants from the exact path and was never re-priced under budget 0**
   (section 3). Budget 0 has been `serve.sh`'s default since 0.60.0; it drops misses instead of reading them, which removes
   the very term (28 misses a token paid at every verify width) that held D2 in 18.56. Re-priced from recorded constants plus
   Rapid-MLX's measured verify cost: 1.3-1.55x at acceptance 0.72 (derived), against 0.92-1.12x in 18.56.
3. Both levers start with kernel and arithmetic work that needs no model load: a multi-row decode attention kernel and a
   decode-shaped verify can be built and checked against the current path on synthetic tensors at the real shapes.
4. MLX 0.32.5 (released 2026-11-25) is what the 11-14 and 11-17 checks already screened, plus #4827 (affine `qmv_mma` on
   M3 Ultra, 3-16 rows, 4/8-bit only): no decode lever today, useful only once Cachalot verifies several rows (section 4).
5. Everything else found is either already in the record (MoE-CORE, REAP, residency-aware speculation, cache policy, PR 4775)
   or needs data that was deleted on 2026-11-15 (routing traces, server dumps) and so a model run (section 5).

## 1. What was checked

* MLX, mlx-lm and mlx-vlm releases since the 11-17 check (`gh release list`): MLX 0.32.5 (2026-11-25); mlx-lm still 0.32.2
  (2026-10-16); mlx-vlm 0.8.0 (2026-11-16) and 0.8.1 (2026-11-23).
* DeepSeek checkpoints: no V4.2 and no checkpoint after V4.1-Flash-1017 (2026-10-17) found.
* The 1017 checkpoint on the X10Pro: `model.safetensors.index.json` lists 2,401 `mtp.*` tensors in stages 0-2, so the DSpark
  draft ships with the checkpoint Cachalot serves (measured, this session).
* Rapid-MLX (raullenchai/Rapid-MLX, Apache-2.0): its DeepSeek V4.1 pull requests 4987, 5010, 5043 and its performance notes
  under `docs/engineering/performance/` (read through `gh`, nothing cloned or run).
* antirez/ds4, llama.cpp expert streaming (PR 25294 and forks), mlx-vlm DeepSeek DSpark support.
* arXiv, 2026-09 to 2026-11: Tideway (2611.14848), Bevy (2611.04794), SeqMoE (2609.12978), PDScope (2610.39216), FlashMoE
  (2601.17063, revised 2026-10), SSD-LLaMA (2609.18110), position-independent KV reuse (DARIC 2611.09109, CacheWeave
  2611.01735, ATTUNER 2609.36722, evaluation 2609.31415), 2-bit MoE quantization (BitsMoE 2606.00079, ProQuant 2610.30779,
  router-guided low-rank compensation 2512.17073), KV reuse across model updates on V4 Flash (2611.14051).
* What the repository already closed, so as not to propose it again: `docs/SPEED-RESEARCH-2026-10-03.md`, HANDOFF 18.55,
  18.56, 18.75, 18.76, 18.234, `docs/APPLE-FM-ANE-LEVERS.md`, `docs/DEEPINFER-LEVER-LANE.md`, LEDGER.

## 2. Rapid-MLX's DeepSeek V4.1 decode

Read through `gh` from the repository's pull requests and ten performance notes (2026-09-11 to 2026-10-21); nothing was cloned
or run. Every number here is *reported* by that project. Their machine is an M3 Ultra with **256 GB**, every target weight
resident (RSS ~204 GB), only the Engram tables offloaded; their checkpoints are V4.1-Flash-1017 re-quantized (a "GPTQ v2"
build: routed experts affine 2-bit, shared experts 8-bit, attention projections 4/8-bit, all group size 64; BF16 head).

| Fact (reported) | Value | Ours (measured) |
|---|---|---|
| target-only decode step | 30.4-37.0 ms (ablation baseline 35.5) | 76.7-78.0 all-resident, 89.8 budget 0 mixed (1017) |
| bytes a token (their bandwidth floor) | ~10.0 GB, 12.2 ms at 819 GB/s | 11.94 GB (18.152) |
| GPU busy / idle in a step | 33.0-37.6 / 5.3-6.5 ms | ~52-55 GPU, ~27 % idle (18.75) |
| host synchronisation | async eval every 2 layers, one batched argmax readback | 44 blocking `mx.eval` a token (the host addresses the expert store) |
| largest single lever | fused MoE for mixed bit widths: 57.9 to 36.6 ms (v1), 81.0 to 34.4 (v2); the stock fallback cost ~1.2 ms a layer | our MoE path is already fused (`moe_fused_metal.py`) |
| decode attention | one Metal dispatch for ~25 graph nodes a layer; keys read in place from the ring and the compressed rows; online softmax seeded by the sink; 1-8 query rows; each verify row bit-identical to the one-row kernel; within fp32-order tolerance of the graph path | a fused 1-row sparse kernel (`sparse_attention_decode_1d`) plus a graph of projections, RoPE, norms and two per-token concatenations |
| multi-row attention-projection GEMV | shelved: slower (target 30.4 to 34.0 ms, verify of 5 rows 79.6 to 89.4): "launch/occupancy limits" | not tried |
| verify cost by rows (40-token context) | 28.7 / 46.2 / 58.0 / 69.5 / 81.7 ms for 1-5 rows; "about 10 ms per extra row" (13.25 from the endpoints) | only the prefill path: 242.6 + 26.9 ms a row |
| speculation, server, greedy | depth 2: 32.6-44.9 tok/s against depth 0 27.6-28.1 (1.32-1.86x); accepted per block: code 2.88, reasoning 1.78, structured 1.37 | not built |
| speculation output | not token-identical to plain decode (first divergence at tokens 38 / 63 / 237); no sampled results | — |
| batched decode, 8 lanes | aggregate 22.9 to 26.2 tok/s; per stream 4.3 to 5.1 | single-flight |
| Engram offload with prefetch | -1.0 % decode, peak 218 to 157 GB | Cachalot's design already |

**What it means for Cachalot (derived and hypothesis).** The same chip runs the same checkpoint's dense work at less than
half our floor, with ~16 % fewer bytes. Bytes are not the gap (DS floor roofline, 18.152: doubling bandwidth buys ~11 ms);
GPU time (52 against 33-37 ms) and the 44 blocking synchronisations are. Their notes attribute their own gains to kernel
coverage (no stock fallback in the MoE), fusing attention into one dispatch, a fast hyper-connection path, and
synchronising every second layer. Two parts do not transfer as they are: they keep every expert resident (we stream, and
the host addresses the store, which is why we synchronise every MoE layer; D3 under budget 0 priced that at about +7 ms,
18.76), and their attention projections are affine 4/8-bit, a requantization of the FP8 trunk (output-changing). What
transfers directly is the multi-row decode attention kernel design (the basis of a decode-shaped verify) and the
speculation arithmetic in section 3.

**A small piece measured this session (LIGHT, synthetic tensors at the real shapes, `benchmarks/micro_attn_kv_concat.py`).**
Each of the 30 reuse layers builds `attention_kv = concatenate([window ring, compressed KV[:pos/2]])` every token, a copy
that grows with the context; reading the two buffers in place inside the sparse kernel removes it bit-identically. Median of
five chained runs on a busy desktop (two runs): the compressed concatenation 0.011-0.013 ms a layer at 2k, 0.030 at 25k,
0.075 at 64k, the ring-slot concatenation ~0.011 at every length; in the graph with the kernel the two together add 0.023 ms a
layer at 25k and 0.073 at 64k. **About 0.7-1.2 ms a token at 25k and 2.2-2.6 ms at 64k** (30 layers; the lower figure is the
in-graph difference, the upper the isolated sum; measured). Under the stop rule alone (under 1 % at 25k); it is folded into
the multi-row kernel of section 6 at no extra cost, not built as its own lever.

## 3. D2 under budget 0: the closure's constants expired

**What held D2 (18.56, 2026-10-03, exact path).** A verify block reads the union of its K tokens' experts, and on the exact
path that union missed 28.0 experts a token at every K, so speculation amortised only the floor; at the measured 26.9 ms a
verified position (the prefill path, DS-D2-VERIFY) the gain was 0.92-1.00x, and 1.08-1.12x even at Rapid-MLX's 8 ms.
18.234 (2026-10-30) repeated the verdict ("verify widens expert reads") without re-pricing it.

**What changed.** Since 0.60.0 `serve.sh` runs `CACHALOT_DECODE_MISS_BUDGET=0`: a non-resident expert is dropped, not read
(tool-call tokens excepted, 0.77.0). The budget-0 token on 1017 is 89.8 ms on the mixed workload (18.248, measured) with
78.3-80.1 ms all-resident; the miss term that made a verify block expensive is gone from the shipped path.

**Price (derived).** Per accepted token `(B + m x (K - 1) + d) / A`, with `B` = 89.8 ms (one budget-0 forward, including its
prediction and in-flight waits), `d` = 25.3 ms (a DSpark draft block on FP4, measured, 9.20), `A = 1 + p + ... + p^(K-1)`,
`m` the marginal cost of a verified position:

| m (ms a position) | p = 0.60, best K | p = 0.72, K = 3 / 4 / 5 | p = 0.78, K = 3 / 4 / 5 |
|---:|---|---|---|
| 8 | 1.41x (K 5) | 1.53 / 1.69 / 1.76x | 1.64 / 1.85 / 1.97x |
| 12 | 1.29x (K 4) | 1.45 / 1.55 / 1.59x | 1.54 / 1.70 / 1.78x |
| 16 | 1.20x (K 3-4) | 1.37 / 1.44 / 1.44x | 1.46 / 1.58 / 1.62x |
| 20 | 1.13x (K 3) | 1.30 / 1.34 / 1.33x | 1.38 / 1.47 / 1.49x |
| 27 | 1.04x (K 3) | 1.19 / 1.20 / 1.16x | 1.27 / 1.31 / 1.30x |

p = 0.72 is the measured 2.85 tokens a round at width 5 (FP4, greedy, four short prompts; 9.20). Rapid-MLX measures about
10-11 ms a verified row on the same chip and checkpoint (PR 5043: 1 row 51.5 ms, 5 rows 92-95 ms, 8 rows 125.6 ms at a
40-token context; 133.7-136.0 ms for 8 rows at 7k), which puts the realistic row between m = 8 and m = 12: **about 1.45-1.6x
at p = 0.72 (derived)**, against the 10 % stop rule. The reopen line in LEDGER DS-D2-VERIFY ("under ~8 ms") was set for the
exact path; under budget 0 the lever clears 10 % up to m of about 30 ms at p = 0.72.

**What the price assumes, each a falsifier for the record in section 6:**
* a decode-shaped verify whose fixed part is one budget-0 forward (today's only multi-row path is prefill, 242.6 ms fixed);
* acceptance on 1017 under budget 0 near the FP4 greedy figure; `serve.sh` samples at temperature 0.6, and sampled
  acceptance is usually lower than greedy (hypothesis, unmeasured here);
* drops per accepted token not much above sequential budget 0: in a block, residency is frozen for K positions, so later
  positions lose prediction loads that would have landed between tokens (hypothesis; the routing traces that could price
  it offline were deleted on 2026-11-15, so it needs a fresh trace);
* KV rollback of the 128-row window ring and the compressed state: Rapid-MLX found and fixed exactly this defect (PR 4987:
  rejected verify rows overwrote ring slots still inside the next query's window; greedy speculative output diverged).

**Output.** With greedy-exact acceptance the emitted tokens are the target's own; a batched verify rounds differently from a
one-row forward unless each row is computed exactly as the one-row kernel would (Rapid-MLX's PR 5043 design: row outputs
bit-identical to the one-row kernel). Under budget 0 the target itself is approximate, so the frontier question is the
Pareto harness's, and the default is Hamed's call.

## 4. MLX 0.32.5

Released 2026-11-25. Against the 11-14/11-17 screen of main: #4827 (affine `qmv_mma` on M3 Ultra, 4-16 rows, N and K at
least 4096, 4/8-bit) merged 2026-11-23 and is in the release; #4852 (reuse in-flight Metal buffers, the one PR aimed at
memory headroom) is still open; #4826 and #4891 were closed unmerged. #4728 (8-row `qmv_wide`) and #4568 (custom-kernel source
hash cache) are in, as screened. No decode lever on today's one-row decode; #4827 matters only for a multi-row verify of 4- or
8-bit matrices, which DeepSeek's FP8 trunk does not use (its GEMVs are Cachalot's own kernels). An upgrade still changes
numerics (#4769 addmm accumulation) and needs the Pareto gate and a `NUMERICS_VERSION` bump: no reason to upgrade now.

## 5. Everything else, and why it is not first

| Item | What it is | Status here |
|---|---|---|
| Position-independent KV reuse (DARIC, CacheWeave, ATTUNER) | reuse a chunk's KV at a new position with selective recomputation | DI-4 found 56 % of a real session's prefill is post-compression re-prefill and summary calls; PIC targets exactly that, but DeepSeek's compressed and window KV, Engram and hyper-connections make reuse approximate (output-changing) and the dumps to price it were deleted on 2026-11-15. Pricing needs one new Hermes session with `CACHALOT_SERVER_DUMP` (ordinary use, not a test). |
| Bevy (runahead over concurrent requests) | interleave requests so a stalled one does not stall the GPU | Cachalot is single-flight (W7 gap); `batch_union.py` priced batched decode at 1.27-1.42x at B = 4 from the floor alone (18.72). Same economics as D2 for Hermes side requests; after D2. |
| Tideway, PDScope, SeqMoE, SSD-LLaMA | phase-aware tiering, prefill streaming layout, graph-compatible prefetch | Cachalot's prefill is already scan-resistant and read-ahead is tuned per model (0.83-0.84 for GLM); nothing new to port without reading the code. |
| FlashMoE (ML cache replacement) | learned eviction | the CUDA N0a policy table put any policy at 3-5 % over LRU on our traces; closed. |
| Router-guided low-rank compensation (2512.17073), BitsMoE, ProQuant | recover 2-bit quality | DS quantization curve: no bank above 2-bit paid and the weighted 2-bit fit was null on the NLL gate (0.66.7-0.66.8). A compensator costs extra reads per expert; under budget 0 those reads are free only for resident experts. An offline spectrum check of `W - Q(W)` per expert is possible but low-yield. |
| KV reuse across model updates (2611.14051) | reuse a V4-Flash checkpoint's KV for its update | snapshots are keyed per checkpoint and rebuilt; nothing to gain. |
| llama.cpp expert streaming (PR 25294, forks) | SSD streaming with one-layer look-ahead | the approach Cachalot already runs. |
| ds4 MTP | `--mtp` and a DSpark support GGUF | reported as at most a slight gain (and -4.2 % on a DGX Spark); its design has misses on the verify path, as ours did in 18.56. |
| mlx-vlm 0.8.0 DSpark, DeepSeek DSML tool parser | native DSpark in mlx-vlm; official encoder | a second reference implementation of the draft; Cachalot already uses the official encoder. |

## 6. The plan, ordered by what can run while Hamed's machine is busy

LIGHT = no model load (synthetic tensors at the real shapes, arithmetic, code); MODEL = a server or in-process model run
at a 48 GiB budget (heavy, needs Hamed's go and an estimate first).

**Lever S1: D2 under budget 0 (DSpark speculation with a decode-shaped verify), DeepSeek.** Priced 1.45-1.6x (derived,
section 3). Record with predictions: `docs/D2-BUDGET0-RECORD.md` (fields 1-3 written before any build). Steps:

| step | what | class | estimate | decides |
|---|---|---|---|---|
| S1a | multi-row (1-8) decode sparse-attention kernel: reads the ring and the compressed rows in place, takes the pre-write snapshot of ring slots a later row overwrites (Rapid-MLX's contract), each row bit-identical to today's one-row kernel at its position; tests on synthetic tensors | LIGHT | one session | kernel exactness and its time per extra row |
| S1b | the rest of a verify forward run row by row through today's one-row kernels (exact by construction), batched only where a multi-row kernel is bit-identical; synthetic-weight timing of the projections, shared expert and hyper-connections at K = 1-5 | LIGHT | one session | the LIGHT part of `m` (ms a verified row) |
| S1c | ring and compressed-state rollback with a regression test that injects a rejection at every index (Rapid-MLX PR 4987's failure, reproduced on a fake cache first) | LIGHT | half a session | rollback correctness |
| S1d | acceptance on 1017 under budget 0 at temperature 0.6 and greedy (`benchmarks/dspark_acceptance.py`, 1017 paths) | MODEL, ~25-35 GiB wired | ~45-60 min | `p`; kills the lever if p < ~0.55 |
| S1e | the decode-shaped verify in-process at K = 1-5, short and 25k contexts, budget 0; plus a fresh routing trace for drops per accepted token | MODEL, 48 GiB | ~1-1.5 h | `m` and the drop increase; the go/no-go for a server knob |
| S1f | server knob off by default, live W1/W6 A/B and the Pareto harness; default is Hamed's call | MODEL | 1-2 sessions | ship or not |

**Lever S2: floor anatomy against Rapid-MLX (DeepSeek, bit-identical candidates).** Their GPU busy time is 33-37 ms on the
same chip against our ~52; bytes explain little. LIGHT now: read their `deepseek_v41_native` decode path (Apache-2.0) and
map it against our 18.75 per-kernel rows; list each candidate with its predicted ms. MODEL later: one
`profile_decode_gpu.py` run (~10 min, 48 GiB) to refresh the per-kernel rows on 1017 and MLX 0.32.4 before any build.
Candidates already visible: the per-token concatenations (measured above, 0.7-1.2 ms at 25k, folded into S1a); how many of
our 44 synchronisations under budget 0 could be every second layer (D3's +7 ms, 18.76, was priced with a rewind; Rapid-MLX
runs without one because nothing is ever missing).

**Lever S3: W6 data for position-independent KV reuse.** Needs one ordinary Hermes session on `serve.sh` with
`CACHALOT_SERVER_DUMP` (and `CACHALOT_ROUTING_TRACE` for S1e's drops); then LIGHT offline pricing of how many re-prefill tokens
sit in chunks seen earlier at another position. Output-changing if built; after S1.

**Not planned now:** MLX 0.32.5 (no decode lever, numerics gate), low-rank compensators (null 2-bit fits), Bevy-style
interleaving (after S1, same verify machinery), Tideway/PDScope/SeqMoE (nothing to port without a code read).

**Progress.** S1a done in 0.86.0: the kernel is bit-identical row by row and costs ~0.032 ms a layer per extra row (~1.3 ms a verified row over 40 layers); `docs/D2-BUDGET0-RECORD.md` section 4.

S1c done in 0.87.0: rollback after a verify, bit-identical continuation against plain decode on a stand-in runtime at every rejection index (24 cases), ~0.9 ms a round.

S1b part 1 done in 0.88.0: a row-exact R-row FP8 GEMV (fp16 activations, exact for E4M3 values), 49 bit-identity cases; the attention projections add ~1.9-2.4 ms a verified row. Design fork for Hamed: MLX's multi-row kernels for wo_a and the routed experts are cheaper but not row-exact.

S1e measured in 0.94.2 (2026-12-01): verify 77.7 + 18.4 ms a row at 512 tokens (63.2 + 19.1 at 25k), exact where it should be, P7 and P9 held, warm draft 23.5 ms; D2 ~1.40x short, ~1.21-1.23x at 25k (derived). Next: S1f.

Verify forward version 2 complete in 0.94.0: every layer and the head multi-row; `row_exact` bit-identical to the shipped blocks; synthetic assembled ~12.5-18 ms a verified row (host included), D2 ~1.37-1.60x at d 3-4 with a 20-25 ms draft; S1e next.

Verify forward version 2 in 0.93.0: the 30 reuse layers run all rows in one call (`verify_rows_blocks`); an extra row ~0.23-0.35 ms a layer against ~1.2 for a one-row block (synthetic); `row_exact` bit-identical to the shipped block; the store keeps one walk during a verify.

Verify forward version 1 in 0.92.0: the layer-major K-row orchestration (per-row shared state, Engram prefetch, rollback capture), bit-identical to the shipped sequential decode on a stand-in runtime (11 cases); not faster by design. Version 2 (multi-row reuse layers and MoE) is designed in the record.

S1d done in 0.91.1: DSpark on 1017 under budget 0 accepts 2.85 tokens a round at depth 4 greedy and 2.89 at 0.6 (P5 held, P6 beaten, kill rule not fired); priced 1.61-1.69x at m 10.5 before the host.

S1b part 3 done in 0.91.0 (Hamed: "Use MLX multi-row" for the routed experts and wo_a): rows kernels for the remaining glue (bit-identical, +0.06-0.07 ms a verified row); `m` ~7.8-13.1 ms, central ~10.5; D2 ~1.45-1.69x at p 0.72 before the host.

S1b part 2 done in 0.90.0: rows kernels for the head and hc mixes (bit-identical); `m` assembled at ~15-17 ms a verified row today, ~12-14 with rows glue, routed experts the largest term (5.5-7.2 row-exact); D2 still ~1.37-1.55x at p 0.72 before the host's graph cost, which only S1e can measure.

**Lever F1: closed in 0.89.0.** On the real 1017 model (ABBA x3, one process) it was bit-identical and not faster (on - off +0.5 to +5.3 ms); streamed synthetic weights shrink its kernel gain to ~-0.65 ms a token, and the wiring adds a dispatch per GEMV. The cached chain below over-stated it. Original entry: **the fp16-activation FP8 GEMV in ordinary one-row decode.** Bit-identical at kernel level (49 cases); -2.5 ms a token over the 223 decode FP8 GEMVs on synthetic chained launches (10.8-11.1 against 8.2-8.6 ms, -13 to -32 % a launch). Wiring it is a small bit-identical change; the claim needs a real-token A/B (MODEL, ~20-30 min with `guarded_run.sh` and a bit-identity check of the decoded ids).

**Order while the machine is busy:** S1a, S1c, S1b, then the S2 code read; the MODEL steps wait for Hamed's go with an
estimate, in the order S1d, S1e, S2's profile.

## Sources

[MLX releases](https://github.com/ml-explore/mlx/releases) ·
[MLX #4827](https://github.com/ml-explore/mlx/pull/4827) ·
[MLX #4852](https://github.com/ml-explore/mlx/pull/4852) ·
[MLX #4775](https://github.com/ml-explore/mlx/pull/4775) ·
[mlx-vlm releases](https://github.com/Blaizzy/mlx-vlm/releases) ·
[Rapid-MLX](https://github.com/raullenchai/Rapid-MLX) ·
[Rapid-MLX PR 5043, fused verify attention](https://github.com/raullenchai/Rapid-MLX/pull/5043) ·
[Rapid-MLX PR 4987, ring rollback](https://github.com/raullenchai/Rapid-MLX/pull/4987) ·
[Rapid-MLX PR 5010, draft numerics](https://github.com/raullenchai/Rapid-MLX/pull/5010) ·
[DSpark, arXiv 2607.05147](https://arxiv.org/abs/2607.05147) ·
[antirez/ds4](https://github.com/antirez/ds4) ·
[ds4 MTP on DGX Spark](https://note.com/ngc_shj/n/n505c3ea0f3f9?hl=en) ·
[llama.cpp PR 25294](https://github.com/ggml-org/llama.cpp/pull/25294) ·
[Tideway 2611.14848](https://arxiv.org/pdf/2611.14848) ·
[Bevy 2611.04794](https://arxiv.org/pdf/2611.04794) ·
[SeqMoE 2609.12978](https://arxiv.org/pdf/2609.12978) ·
[PDScope 2610.39216](https://arxiv.org/pdf/2610.39216) ·
[FlashMoE 2601.17063](https://arxiv.org/abs/2601.17063) ·
[SSD-LLaMA 2609.18110](https://arxiv.org/html/2609.18110v1) ·
[MoE-CORE 2610.01950](https://arxiv.org/pdf/2610.01950) ·
[DARIC 2611.09109](https://arxiv.org/html/2611.09109) ·
[CacheWeave 2611.01735](https://arxiv.org/pdf/2611.01735) ·
[ATTUNER 2609.36722](https://arxiv.org/pdf/2609.36722) ·
[KV reuse accuracy 2609.31415](https://arxiv.org/pdf/2609.31415) ·
[KV reuse across model updates 2611.14051](https://arxiv.org/pdf/2611.14051) ·
[BitsMoE 2606.00079](https://arxiv.org/html/2606.00079) ·
[ProQuant 2610.30779](https://arxiv.org/pdf/2610.30779) ·
[Low-rank compensation 2512.17073](https://arxiv.org/pdf/2512.17073) ·
[DeepSeek V4.1 Flash 1017 note](https://techjacksolutions.com/ai-brief/deepseek-v4-1-flash-1017-checkpoint-search-fetch-api/)
