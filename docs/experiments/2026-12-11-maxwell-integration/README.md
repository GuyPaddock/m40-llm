# Maxwell integration qualification

The integration branch starts at fc67a2f705208a8e0515852b39ab11763c081657.
The [November dependency study](https://github.com/GuyPaddock/m40-llm/blob/412eb56f0fe2a598ef66e77d2190bc9ccf9090b4/docs/experiments/2026-11-21-main-dependencies/README.md)
provides the original evidence. The [approved December plan](plan.md)
is archived from the parent workspace. All commit boundaries are
tentative. Keep actual changes atomic, preserve attribution, and requalify
the cumulative implementation after each passing stage.

The [final qualification](final/README.md) records the M40 regression
matrix, matched current-main and Phase E comparisons, and raw evidence.

## Dependencies and decisions

| Stage | Required input | Decision |
| --- | --- | --- |
| A | Current main | Checked GGUF views, Q8 history barriers and graph arithmetic |
| B | A | Native Q8 projection and head admission on all 36 Qwen layers |
| C | B | Opt-in exact head128 dense attention for positions 8193–8448 |
| D | B and best qualified attention | [Prepared down and guarded readback](prepared-q8/results.md) opt-in. Reject vocabulary copy. [Upload repair](prepared-q8/uploads.md) always active. |
| E | B and validated D ownership | [Joint-only Q8 FFN](compound-q8/results.md) opt-in. Reject duplicate storage and packed attention. |
| F | B and required validated D/E internals | [Exact verifier parity passed](verification/results.md). The target missed the 5% gate and stays on research. |
| G | F clears correctness and verification latency | Deferred. The complete-target prerequisite failed. |
| H | A for F16, B plus separate scheduler coverage for head128 | [Dense buffered fairness](prefill-fairness/results.md) passes as a default-off opt-in. |

Keep experiments on separate research/1211-* branches. Port passing changes
individually, with their tests. Document failures with links to retained
source and evidence. Leave every new acceleration off by default. Publish
qualified revisions without merging. Record decisions and outstanding work
in the project diary, dependencies in the knowledge graph and results in
drawers. Verify all three after each phase.

See [qualified runtime controls](runtime-selection.md) for flags, supported paths and memory costs.
The [packed prefill](prefill-fairness/packed-parity.md) and
[cache initialization](prefill-fairness/kv-initialization.md) fixes
address independent correctness defects reproduced on `main`.

## Foundation evidence

See the [qualification report](foundation/results.md) and
[commit ledger](ledger.md) for the measured baseline and source history.
Keep graph execution opt-in. The correctness checks qualify graph
arithmetic on the supported path. They establish no speed benefit.

The November 20 brief highlighted am17an's direct KV row reads for
llama.cpp's unified cache. It motivated the separate M40-LLM idle
compressed KV study. On that operator fixture, adding idle tokens to
a second slot added no work to the active row, so the study closed
the indexing proposal. [llama.cpp #32520](https://github.com/ggml-org/llama.cpp/pull/32520),
[merged upstream revision](https://github.com/ggml-org/llama.cpp/commit/5b1ba66b59ef0e53d614ef525e6c1541855d3ca2),
[November M40 results](https://github.com/GuyPaddock/m40-llm/blob/377bec468d51844a917648ab3700baa0ad8b4258/docs/experiments/2026-11-21-active-row-result/README.md).

## Native Q8 evidence

The [Phase B results](native/results.md) qualify Qwen2.5-3B Q8_0
model support on the specified checkpoint. They include the dense
rerun, the separate 20-pair Qwen confirmation, a [main regression
audit](native/negative-controls.md) and an offline replay. Preserve
the existing KV defaults. Use the native branch as the control for
the bounded head128 attention study.

## Frozen Phase A protocol

The hypothesis is that the foundation repairs preserve ordinary inference
and resource requirements. Compare the base above with
155d1f9fa90d5f1c2f165889db53f39af3d97d83. Record any documentation-only
HEAD separately and check runtime source identity. Use locked release
CUDA 12.x sm_52 builds with server and cuBLAS for serving. Include both
CUDA feature combinations with cuBLAS enabled and disabled in the serial
test matrix. Run ignored fixtures and identify runtime skips separately.
Require exact attention and valid KV, actual TinyLlama graph replay with
cuBLAS and explicit ordinary fallback without it. Check upload readiness,
allocation failure, Q8 scale reuse, both Gemma 4 checkpoint metadata and
short generation, ring wrap and rejection above the context limit.

Reuse the [November serving harness](https://github.com/GuyPaddock/m40-llm/tree/412eb56f0fe2a598ef66e77d2190bc9ccf9090b4/docs/experiments/2026-11-21-serving-baseline)
and its TinyLlama F16 SHA-256
`76bd2d476450b35a43d294470b091e21d81624a4f3d70d2542c07bd8fbefad93`.
Require the 46 raw input IDs, seed zero, top-k one, 128 sampled IDs,
length stop and identical output within each cache cohort. Keep default
compression separate from explicit dense. Use full model capacity in
CLI and server, one server at a time. Keep graph execution off. Hold the
workspace lock `research-1121/raw/m40-benchmark.lock` through teardown.
Check executable and model hashes, GPU ownership, host load, clocks,
temperature and sampled process memory. Leave background configuration
unchanged.

The primary comparison is warmed buffered HTTP. Also collect paired
whole-process CLI and warmed streaming observations, separating stream
record arrival from sampled-token timestamps. Use independent ID traces
for accounting because neither buffered endpoint exposes timing metrics.
Compare raw response text with the traced control on every repetition.
Start each arm with a warmup. Alternate order for five pairs. Extend once
to ten for MAD/median above 5%. Use the November paired bootstrap with
10,000 resamples and seed zero. Keep twenty fresh confirmation pairs
separate for borderline gains within one percentage point of the gate
or qualifying gains with an interval crossing zero.

Stop on invalid state or unequal work. Investigate reproducible slowdowns
or peak growth before advancing. Missing or unstable evidence remains
inconclusive. These changes qualify on correctness and compatibility.
Any general speed claim also requires at least 5% end-to-end gain, more
than twice the larger variation and a positive lower paired 95% bound.
A memory claim needs at least 10% lower actual process peak, no lost
reference passes and at most 3% slowdown. No graph speed claim is planned.

### Reproduction

Use sibling worktrees under the project workspace. Set aside the original
raw directory and use a fresh location for each reproduction. Check out
the pinned November consolidation in `../research-1121/consolidation` and
its main-baseline sibling at dd81f0501e099eb94fff5353ec0b62c03cb3ac9c. Build
`research_http_load` and `research_http_pairs` as release examples in the
consolidation checkout with locked dependencies and no default features.
Keep the shared lock at the same physical path across all worktrees.
The runner assumes the local CUDA 12.x installation, pinned M40 UUID,
two Gemma files in the workspace root and TinyLlama in the model cache.

Run the commands below in a clean checkout of this protocol. The original
matrix used the test revision above. Documentation commits change HEAD
without changing runtime sources. Build all release test binaries first
and verify their hashes again before executing them. The independent
server and CUDA builds share a per-cuBLAS target within one revision.
Each feature combination retains a separate copy of the release binary.
The four suites execute serially and include the ignored tests. Record
the retrieval harness without a configured model as a skip, then use a
separate explicit retrieval run for that fixture.

```bash
source scripts/dev-env.sh
export RAW="$PWD/../integration-1211-reproduction" RUSTFLAGS=-Dwarnings CARGO_BUILD_JOBS=12
h=docs/experiments/2026-12-11-maxwell-integration/foundation
mkdir -p "$RAW/a"
git worktree add --detach "$RAW/control" fc67a2f705208a8e0515852b39ab11763c081657
(cd "$RAW/control" && M40LLM_ENABLE_NVCC=1 M40LLM_ENABLE_CUBLAS=1 \
    cargo build --release --locked --features cuda,server --bin m40-llm)
sha256sum "$RAW/control/target/release/m40-llm" > "$RAW/a/control.sha256"
bash "$h/build-matrix.sh" a/combined
bash "$h/test-matrix.sh" a/combined cuda,server-1 cuda,server-0 cuda-1 cuda-0
bash "$h/audit-matrix.sh" "$RAW/a/combined"
bash "$h/qualify.sh" "$RAW/a/serving"
```

The separate retrieval check uses TinyLlama at target 64 for old and recent
needles with dense and block-select-exact caches. Record reference misses
as inconclusive for answer preservation. This smoke is outside the serving
comparison and provides no evidence for changing compressed defaults.

The test runner invokes each Cargo-listed test executable with
`--include-ignored --nocapture --test-threads=1`. The serving runner
replays the original November checks from the pinned checkout. Compare
the resulting `replay.json` files with each cohort's `timings.jsonl`,
`processes.csv`, CLI logs, streaming records and host timeline.

## Long-context evidence

[Phase C](long-context/results.md) passed exact opt-in completion on
the historical dense Qwen workload. Both research and cumulative
requests completed within one hour with little margin. The timed
control was censored and general performance remains inconclusive.
The flag is off by default.
