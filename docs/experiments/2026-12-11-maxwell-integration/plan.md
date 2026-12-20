# M40-LLM — Stable Maxwell Integration and Qualification

## 1. Objective and current state

Build a production-quality integration branch from current `main`, incorporating the successful November research in dependency order. Execute the remaining experiments on the Tesla M40 and accumulate every qualifying enhancement on **`feature/maxwell-integration`**, keeping experimental runtime flags disabled by default.

Push qualified branches to `origin`. Preserve `main`, historical research branches, existing defaults and model semantics. Leave merging and pull request creation for separate authorization.

### Authoritative references

- [November research consolidation](https://github.com/GuyPaddock/m40-llm/blob/412eb56f0fe2a598ef66e77d2190bc9ccf9090b4/docs/experiments/2026-11-22-research-consolidation/README.md)
- [Dependency-ordered rebuild plan](https://github.com/GuyPaddock/m40-llm/blob/412eb56f0fe2a598ef66e77d2190bc9ccf9090b4/docs/experiments/2026-11-21-main-dependencies/README.md)
- [53-candidate disposition matrix](https://github.com/GuyPaddock/m40-llm/blob/412eb56f0fe2a598ef66e77d2190bc9ccf9090b4/docs/experiments/2026-11-21-integration/candidates.tsv)
- [Frozen measurement protocol](https://github.com/GuyPaddock/m40-llm/blob/412eb56f0fe2a598ef66e77d2190bc9ccf9090b4/docs/experiments/2026-11-21-protocol/README.md)

The November plan targeted `e1403e0`. The verified December 11 integration base is `fc67a2f705208a8e0515852b39ab11763c081657`, including the subsequent CUDA upload, F16 fallback and Gemma 4 changes.

### Work already performed

Resume the existing worktree at `maxwell-integration/`. Preserve its commits and staged changes.

| Component | Current state | Remaining qualification |
|---|---|---|
| GGUF checked tensor layouts | Committed `bceb1cd`. Five tests passed in debug and release. Validation moved ahead of device allocation. | Combined regression suite |
| Q8 history-scale barriers | Committed `490d06d`. Guarded eviction and all ten attention tests passed with cuBLAS on and off. | Combined regression suite |
| Graph dispatch repair | Staged across eight files. Both M40 builds passed 96 short and 56 boundary comparisons each. | Commit and combined qualification |
| TinyLlama graph session | Eight actual cuBLAS replays with exact logits and KV. Expected no-cuBLAS fallback also exact, with successful cleanup. | Preserve distinct replay and fallback assertions |
| Build matrix | 123 non-CUDA tests passed, one ignored. CUDA/server Clippy passed in both modes. | Full CUDA execution, real-model checks and existing CPU Clippy warning |
| Baseline | Current-main release control built in `integration-1211/control/`. | Matched CLI and HTTP measurements |

The graph qualification launched before planning mode has finished successfully. No benchmark process from that run remains active.

The November assembly example omitted the barrier commit by stopping at `a898ac2`. The existing integration work correctly includes `75ed22f`. Retain that correction.

## 2. Branch structure and execution discipline

Use the following branch structure throughout the program.

| Branch | Purpose |
|---|---|
| `feature/maxwell-integration` | Cumulative, qualified implementation |
| `research/1211-long-context` | Exact dense attention above 8,192 positions |
| `research/1211-q8-preparation` | Prepared down and vocabulary projections |
| `research/1211-q8-compound` | Compound FFN, ownership and packed projection dependencies |
| `research/1211-verification` | Transactional verification and shared-weight small-N execution |
| `research/1211-copy-speculation` | Live copy-oriented CLI qualification |
| `research/1211-prefill-fairness` | Independent dense HTTP scheduling experiment |

Create each experimental branch from the latest qualified integration revision containing its prerequisites. Use independent worktrees and Cargo target directories.

Before timing each experiment, commit its hypothesis, implementation boundary, controls, workload, success criteria and stopping conditions.

For successful experiments, port the minimum qualifying changes through individually reviewable commits into the integration branch. Preserve source attribution and full source hashes in commit bodies. Requalify the cumulative result after each promotion.

Preserve failed and inconclusive experiments, including their source and evidence, on their research branches. A failed dependency blocks its consumers unless a separately justified alternative satisfies the same requirements.

Push passing integration milestones and qualified research branches to `origin`, verifying remote hashes after publication. Preserve negative findings in the published integration documentation. Do not force-push, rewrite published history, merge historical branches wholesale or modify `main`.

The first implementation action after approval will be to persist this plan outside `/tmp` as `m40-llm-integration-plan-2026-12-11.md` in the workspace root.

### MemPalace continuity across sessions

Apply this protocol throughout Phases A–H. On resuming work or recovering from context compaction, read the latest project diary entry and consult the relevant knowledge graph relationships and drawers. Check the recorded state against Git, the experiment reports, raw measurements and any running jobs before continuing. Resolve discrepancies using the repository and original evidence.

| Storage | What to record | When to update |
|---|---|---|
| Diary | Current phase, branch and revision, completed work, decisions, surprises, blockers, active jobs, outstanding work and the next concrete step | After each meaningful milestone, before planned pauses and before context compaction when possible |
| Knowledge graph | Relationships among branches, commits, experiments, dependencies, qualification results and architectural decisions | Whenever a durable relationship is established, changes or is superseded |
| Drawers | Technical findings, benchmark summaries, limitations, reproduction instructions, negative results and reopening criteria | After each completed experiment or significant technical discovery |

Reference full Git commit hashes and exact report and raw evidence locations. Identify staged or uncommitted work explicitly. Keep Git-tracked reports and raw measurements authoritative. Summarize findings in MemPalace and omit routine command output and full benchmark logs.

Document `PASS`, `FAIL` and `INCONCLUSIVE` outcomes with equal care. Preserve superseded findings and link them to the newer evidence, explaining what changed and why.

**At the end of every phase**, read back the relevant entries in all three stores. Verify that they reflect the phase's decisions, dependencies, evidence and remaining work. Correct omissions and record the verification in the diary. If MemPalace is unavailable, record pending updates in the phase report and reconcile them when access returns.

## 3. Implementation sequence and atomic commits

**Every commit plan in Phases A–H is tentative. Every actual commit must be atomic under `$atomic-commits`.** The proposed boundaries, order, count and messages are drafts. Entries marked “Already committed” record completed work.

- Split, combine or reorder proposed commits as the actual diff warrants. Preserve dependency order and qualification gates. There is no target commit count.
- Give each commit one independently reviewable purpose. Keep the implementation, tests and documentation for that purpose together. Separate independently useful changes, even within one phase or file.
- Review the staged diff, run the relevant checks and commit each coherent change before staging the next. Record any unavailable checks or baseline failures.
- Use a Conventional Commit summary and separate body paragraphs explaining what changed and why. Record the actual sequence and source hashes in the commit ledger.

### Phase A — Complete the correctness foundation

Finish the three independent November fixes and establish a clean, reproducible baseline.

| Order | Completed or tentative commit | Work |
|---:|---|---|
| A1 | `fix(gguf): validate tensor sizes before upload` | Already committed. Preserve checked shape products, strides, bounds and binding after upload. |
| A2 | `fix(cuda): synchronize Q8 history scales` | Already committed. Preserve both shared-memory barriers and guarded eviction fixture. |
| A3 | `fix(cuda): align graph attention dispatch` | Commit the staged `63ea66a` implementation and adapted `5877729` fixtures, including cancellation and explicit fallback assertions. |
| A4 | `refactor(generate): iterate Q8 embedding output` | Address the existing CPU Clippy warning independently, preserving arithmetic and indexing. |
| A5 | `test(infer): cover integrated Maxwell regressions` | Add any missing behavioral coverage identified by combined qualification. |
| A6 | `docs(perf): record Maxwell foundation baseline` | Record exact revisions, executed tests, model controls, serving measurements and limitations. |

Require the complete locked non-CUDA suite, formatting, strict Clippy, CUDA/server builds and serial CUDA tests with cuBLAS enabled and disabled.

Explicitly execute hardware-gated graph, Q8, TinyLlama and Gemma fixtures. Cover the December GGUF upload and F16 allocation-failure regressions. Check both available Gemma 4 12B formats, short greedy generation, sliding-window behavior and context-limit rejection.

Compare current `main` against the integration foundation using TinyLlama F16, the frozen 46-token prompt and 128 greedy outputs. Run separate default-cache and explicit dense cohorts through CLI, buffered HTTP and streaming HTTP.

Require identical work, outputs and valid state. Investigate reproducible performance or memory regressions before proceeding.

Keep `M40LLM_DECODE_GRAPH` opt-in. No graph speed claim follows from its corrected arithmetic.

### Phase B — Native Q8_0 model support

Establish native Qwen2.5-3B Q8_0 execution before introducing prepared representations.

| Order | Tentative commit | Source and purpose |
|---:|---|---|
| B1 | `feat(cuda): add native Q8 projection kernels` | Adapt `6f9e573` CUDA kernels, FFI, stubs and FP32 accumulation. Include numerical and allocation-guard tests. |
| B2 | `feat(infer): dispatch native Q8 layer weights` | Add dtype-aware synchronous and asynchronous projection dispatch and checked layer mapping. |
| B3 | `feat(infer): support Q8 output heads` | Adapt `616d628` for dedicated and tied heads, including consistent host-side dequantization. |
| B4 | `test(infer): qualify native Qwen Q8 generation` | Adapt `2f7b89a` and the subsequent canary for the actual main-based runtime. |
| B5 | `docs(perf): establish native Q8 baseline` | Freeze model admission, numerical results, real request timings and device residency. |

Validate Q8 block strides, alignment, rank, dimensions, byte extents, overflow and partial tiles before execution. Test zero scales, zero activations, padding and unsupported formats.

Preserve dedicated-head precedence. An unsupported dedicated output must produce a meaningful error even when compatible tied embeddings exist.

Use the exact Qwen checkpoint with SHA-256 `4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d`.

Require all 36 transformer layers, real Q8 projection launches, finite full logits, deterministic sampled IDs, correct model selection and measured memory. Validate both dense and default compressed KV.

Preserve current prompt preparation. November observed an extra BOS on main, producing 66/2,061/8,198 IDs against the historical 65/2,060/8,197 fixtures. Recheck actual IDs and maintain independent cohorts whenever they differ. Use explicit benchmark fixtures to reproduce historical token sequences without changing normal prompt semantics.

Native Q8 admission is a model-support capability. Existing supported models retain their current execution behavior. Prepared-weight and specialized execution remain opt-in.

### Phase C — Exact long-context attention

**Highest-priority new performance experiment.**

November measured a head128 attention event span increasing from 7.921 ms at 8,192 positions to 9,045.630 ms at 8,193. The dense 8,197-token Qwen request exceeded one hour before producing its first token.

Investigate a bounded replacement for that scalar fallback.

1. Reproduce the boundary on the integrated native-Q8 baseline.
2. Freeze the initial upper limit at 8,448 positions, covering the historical long workload and output budget.
3. Prototype an exact head128 kernel that parallelizes score construction across positions while retaining the scalar path's FP32 dot-product and accumulation order where bitwise equivalence is required.
4. Compare with the existing head128 reduction and the split/merge architecture from `a07d1ec`. Account for shared-memory limits, partial buffers and workspace lifetime.
5. Integrate the qualified implementation behind a new `M40LLM_LONG_CONTEXT_ATTENTION` control, disabled by default.

#### Tentative commit plan

- `test(cuda): reproduce the dense attention cliff`
- `perf(cuda): share long-context attention scores`
- `feat(infer): gate extended dense attention`
- `test(cuda): verify extended attention state`
- `docs(perf): qualify long-context attention`

Test 8,191, 8,192, 8,193, 8,197, 8,448 and 8,449 positions. Require FP64-reference agreement, exact requested logits, greedy outputs and valid FP16 KV against compatible ordinary execution. Verify graph replay, dynamic-length guards, unsupported shapes and fallback above the new limit.

Require the frozen 8,197-token dense request to complete within 3,600 seconds. Retain matched short and medium controls. Stop on numerical failure, invalid memory access, insufficient resources or failure to materially remove the boundary cost.

If the control times out, report the candidate's demonstrated completion and the censored baseline separately. Require complete paired measurements before making a percentage speedup claim. Keep automatic routing unchanged.

### Phase D — Prepared Q8 projections and memory economics

Rebuild only the execution-weight components needed by the previously promising projection families.

November measured an 11.776% short-request improvement from prepared down and vocabulary weights, accompanied by approximately 1,139 MiB additional sampled peak VRAM and 11.1 seconds additional startup.

| Order | Tentative commit | Implementation |
|---:|---|---|
| D1 | `feat(infer): pack lossless Q8 execution weights` | Checked source identities, split scale/payload planes and round-trip tests from `a48d87b`. |
| D2 | `feat(cuda): own prepared Q8 device buffers` | Model-scoped lifetime, clone accounting and complete cleanup from `33891e8`, `11f2fb6` and `81948df`. |
| D3 | `feat(infer): budget prepared Q8 families` | Load-time admission and family selection from `3d176fe`. |
| D4 | `perf(cuda): prepare single-row Q8 down weights` | Preserve compatible reduction order and native multirow fallback. |
| D5 | `perf(cuda): prepare Q8 vocabulary weights` | Add prepared vocabulary matmul with full-logit validation. |
| D6 | `perf(infer): accelerate prepared greedy sampling` | Separately evaluate the device argmax and token-readback path from `6629f75` and `b76177d`. |
| D7 | `docs(perf): qualify selective Q8 preparation` | Report individual and combined economics. |

Retain the existing research controls for `M40LLM_Q8_EXECUTION_WEIGHTS`, `M40LLM_Q8_EXECUTION_BUDGET_MB` and `M40LLM_Q8_EXECUTION_FAMILIES`. Default preparation to off.

Test native fallback, budget rejection, partial allocation failure, invalid tensor identity, multiple model lifetimes, actual teardown, nongreedy sampling, stable ties, stop tokens and prefill.

Benchmark native, down-only, vocabulary-only and combined execution against the strongest qualified native implementation. Measure actual process residency, original GGUF storage, prepared copies, host memory, packing time, launch-to-health, complete FFN, prefill and HTTP.

Promote individual consumers only when their complete workload passes the applicable gate. Keep correct supporting infrastructure private to an admitted consumer.

### Phase E — Compound FFN and packed projection dependencies

Advance this phase only after native Q8 and execution-weight ownership are sound.

The previous joint-only configuration removed 1,647 MiB of duplicate gate/up storage. That result applies inside an already functioning compound engine.

#### Tentative commit plan

- `feat(infer): pack lossless Q8 gate-up pairs` from `8881763`.
- `perf(cuda): execute shared-scale Q8 gate-up` from `c629471` and `38e14a0`.
- `feat(infer): admit budgeted compound Q8 FFN` from `e5a06ac` and the necessary configuration portions of `c3a5122`.
- `perf(infer): eliminate duplicate gate-up owners` from `e83e172` and `a37cedc`.
- `perf(cuda): add packed Q8 attention projections` from `8b7b20c` and `c264c89`.
- `test(infer): guard compound Q8 execution`.
- `docs(perf): qualify compound Q8 ownership`.

Preserve the original FP16 scale bits, checked source-pair identity, 128-thread shared-scale reduction order, complete Q8 blocks and supported K limits.

Keep `M40LLM_Q8_FFN_KERNEL`, `M40LLM_Q8_FFN_OWNERSHIP` and `M40LLM_Q8_ATTN_PROJECTIONS` opt-in. Compare `retain-split` against `joint-only` with identical kernels and outputs.

Require all 36 real gate/up pairs, full-logit agreement, correct allocation accounting, bounded load failures and matched whole requests.

Evaluate performance and ownership separately. A necessary verifier dependency may remain confined to the verifier experiment until that combined path qualifies.

### Phase F — Transactional verification and small-N execution

Rebuild the exact verifier in dependency order. Establish transactional correctness before timing any speculative path.

| Order | Tentative commit | Scope |
|---:|---|---|
| F1 | `feat(infer): add transactional dense verification` | Adapt causal packed forward, private workspace and KV transaction handling from `0b7992b`. |
| F2 | `test(infer): enforce exact verification rollback` | Port the batch-invariance, near-tie and rejection fixtures from `9d55c9a`, `fc487e8` and `081cc65`. |
| F3 | `perf(cuda): share four-row Q8 gate-up weights` | Add `cac4c29` and explicit supported-shape guards. |
| F4 | `feat(infer): add guarded direct verification` | Port the required direct-session functionality from `9aff60a`, retaining serial and existing multirow controls. |
| F5 | `perf(cuda): reuse Q8 weights across four rows` | Adapt `0676570`, including build tracking, FFI, stubs and guarded execution. |
| F6 | `test(infer): qualify shared-weight verification` | Exercise the matched three-arm transaction runner from `5a2966b` and `b0afd1b`. |
| F7 | `docs(perf): record verifier qualification` | Publish correctness, residency, kernel resources and complete transaction results. |

Initially constrain direct verification to the measured Qwen architecture, exclusive dense KV, 36 layers, D=2,048, FFN=11,008, 16 query heads and two head128 KV heads.

Test input-row counts 1, 2, 3, 4, 8 and 16 against independent GEMV, the existing multirow kernel, supported GEMM controls and the shared-weight kernel.

Require:

- Exact comparison of all 511 full-logit row digests and final valid KV.
- Greedy agreement, including near-tied logits.
- Accepted prefixes of zero through four positions.
- Rollback of rejected drafts, ordinary correction and subsequent reuse.
- No stale metadata, invalid reads, nonfinite values or leaked allocations.
- The original 127 four-row transactions and three ordinary tails for the fixed 512-output request.
- All 60 rejection/correction observations across the three schedules.

The admission gate is at least 5% lower complete begin-through-commit latency against the fastest correct control, exceeding twice observed variation with a positive paired lower confidence bound.

November's 5.876% result establishes the hypothesis. Reproduce it on the new integration base before promotion.

### Phase G — Copy-oriented CLI speculation

Proceed only after Phase F passes its correctness and complete-target gates.

Adapt the existing causal prompt-copy implementation and the frozen three-arm workload from `0890799`, `16b29d0` and `e1fcebb`.

Compare ordinary sequential generation, copy drafting with the existing multirow verifier and copy drafting with the shared-weight verifier.

Retain all 21 correctness cases, including natural rejection, prose, code and extraction. Time the original paragraph-copy and configuration-copy workloads with their 128-token budgets.

Charge prompt preparation, CPU draft construction, lookup misses, acceptance length, verification, rollback, correction and teardown.

#### Tentative commit plan

- `feat(infer): add opt-in prompt-copy drafting`
- `test(infer): verify live copy speculation`
- `docs(perf): qualify copy-oriented decoding`

Require the original specialized 3% complete-request improvement over ordinary decoding with a positive lower bound. Credit the new verifier's incremental advantage only when it exceeds twice observed variation and has a positive lower bound against the existing multirow copy arm.

Keep this capability explicitly workload-specific and opt-in. Leave generic adaptive drafting and speculative HTTP dispatch excluded.

### Phase H — Independent HTTP prefill fairness

Conduct this experiment independently of verifier success, after the prerequisite native model and scheduler paths are available.

Adapt the 16-position scheduling policy from `092dcc4` to the current main-based dense scheduler.

Advance one pending prompt by at most 16 positions during a mixed prefill/decode tick. Retain absolute session cursors, sample only after complete prefill, prevent partial requests from entering whole-prefix packed prefill, and preserve queue order.

#### Tentative commit plan

- `test(server): reproduce dense prefill starvation`
- `feat(server): bound mixed dense prefill ticks`
- `test(server): cover partial prefill lifecycle`
- `docs(perf): qualify dense scheduling fairness`

Keep `M40LLM_RESEARCH_DENSE_PREFILL_CHUNKS` disabled by default. Preserve compressed and streaming routing.

Start with the supported F16 head64 scheduler. Validate the prerequisite head128 scheduling path separately before reproducing Qwen-specific results.

Test one-token prompts, exact and uneven chunks, additional arrivals, multiple active decodes, cancellation, sequence-slot reuse and exact valid KV.

Run one-, two- and four-client buffered controls and the original mixed short/medium workload. Retain instrumented and instrumentation-off companions.

Require the historical fairness gate:

- At least 80% reduction in maximum short-client inter-token latency in four of five valid pairs.
- Positive paired confidence bound.
- Identical generated IDs and stops.
- No more than 5% regression in medium TTFT or group makespan.
- Unchanged model and KV owners, with actual process peak recorded.

Report median and P95 token gaps, throughput and starvation independently. Preserve the November finding that reducing the longest stall can worsen ordinary token cadence.

## 4. Common qualification and promotion contract

### Hardware and reproducibility

Use the actual Tesla M40 24 GB, CUDA 12.x and verified `sm_52` device code.

All GPU activity must use the existing shared lock at `research-1121/raw/m40-benchmark.lock`, including tests, warmups, inference oracles, timing and teardown. Check the actual GPU process list before and throughout each cohort.

Record source commit, dirty state, executable and model SHA-256, compiler and build flags, GPU UUID, driver, temperature, clocks, memory, active processes, input IDs, generation settings and selected dispatch.

Use release builds, isolated Cargo targets and exact benchmark inputs. Monitor host CPU pressure, I/O, compiler activity and QEMU utilization. Preserve the user's VM and background system configuration. Keep any later clean-host rerun as a separate cohort.

Account for the current CLI context-limit option and the server's model-declared capacity. Use matched capacities within comparisons and document any differences across endpoints. Preserve the public HTTP contract.

### Statistical gates

| Decision | Required evidence |
|---|---|
| Correctness repair | Applicable exact tests and regression compatibility |
| Native model admission | Successful real-model forward, valid logits, deterministic generation and resource accounting |
| General performance | At least 5% complete-request improvement, exceeding twice the larger measured variation, with positive lower 95% paired confidence bound |
| Memory improvement | At least 10% lower actual whole-process peak, no lost reference passes and at most 3% request slowdown |
| Specialized improvement | The predeclared verifier, copy or fairness gate |
| Inconclusive | Missing controls, unequal work, unstable measurements or insufficient correctness evidence |

Warm each arm and begin with five alternating pairs. Use MAD divided by median for variation. Extend once to ten pairs when variation exceeds 5%. Use 10,000 paired bootstrap resamples with seed zero.

Run a separate twenty-pair confirmation when the measured gain is within one percentage point of its threshold or exceeds the threshold with a confidence interval crossing zero. Preserve screen and confirmation populations separately.

Stop immediately on correctness failures. Preserve failed attempts. Avoid additional parameter sweeps after a frozen hypothesis fails.

### Regression matrix

For every promoted stage, run applicable targeted tests first, followed by:

- `cargo fmt --all -- --check`
- Locked non-CUDA builds and tests with warnings denied.
- Strict non-CUDA and CUDA/server all-target Clippy.
- Release CUDA and CUDA/server tests with cuBLAS enabled and disabled.
- Explicit hardware and real-model fixtures, including otherwise ignored cases.
- Original F16, Gemma 4, compressed-KV, dense-KV, CLI and server regression controls.
- Feature-off execution against the preceding qualified revision.

Record actual executed counts, skipped cases and unsupported configurations separately. Preserve exact arithmetic for exact optimizations. Any proposed approximation requires its own quality program and remains outside this integration sequence.

## 5. Evidence, final integration and completion

Maintain an integration package under `docs/experiments/2026-12-11-maxwell-integration/`, with durable raw evidence under the existing workspace's `integration-1211/` directory.

Include the following deliverables:

1. Execution plan, dependency graph and atomic commit ledger.
2. Current-main and integrated baseline measurements.
3. One frozen protocol and completed result per experiment.
4. Reproduction commands, raw timing archives, checksums and hardware manifests.
5. Correctness, resource, model-quality and compatibility audits.
6. Per-feature `PASS`, `FAIL` or `INCONCLUSIVE` decisions.
7. Complete flag documentation, supported combinations and fallback behavior.
8. Cumulative comparison against current main and the strongest qualified predecessor.
9. Remote branch verification and final recommendation.

Update `AGENTS.md` and relevant runtime documentation as milestones complete. At final handoff, verify the Section 2 MemPalace checks for every phase and disclose any outstanding updates.

Document the integrated qualification results and supported opt-in controls. Give documentation its own commit only when it serves an independent purpose.

The final integration branch must contain only independently justified changes and the minimum dependencies of passing features. Retain the existing direct FP16-K/Q4-V consumer and existing production defaults. Keep closed research directions closed, including failed channel predictors, ShiftAdd, generic fusion sweeps, lossless KV compression, generic adaptive drafting, DualPace and the rejected sparse-Q4 layouts.

**Completion requires every planned stage to reach an evidence-backed disposition, every promoted change to pass cumulative qualification, all work to be committed, and all qualified branches to be verified on `origin`.** No merge into `main` is included.
