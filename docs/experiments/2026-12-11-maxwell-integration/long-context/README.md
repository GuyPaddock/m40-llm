# Dense head128 attention above 8,192 positions

## Working hypothesis

The generic scalar GQA fallback on Maxwell recomputes each 128-element
dot product for the maximum, again for normalization and once per output
component. Computing dots once, in parallel across positions, should
remove most of the 8,193-position cost while retaining the scalar order
inside each dot, the denominator and each output accumulator.

Use one 128-thread block per query head. A thread owns successive complete
dots spaced by 128 positions. Keep unscaled FP32 dots in shared memory
to preserve contraction of the scale and maximum subtraction. Keep the
scalar comparison and denominator order. Compute the exponentials in
parallel and let each output lane accumulate values in ascending position
order. Cap the extra shared score array at 8,448 floats (33,792 bytes).
No model or session allocation is needed. Compare the shared memory
requirement to 33,280 bytes for the existing 8,192-score kernel.
Check the actual kernel resources and launch success on sm_52.

The existing short kernel reduces the dot across lanes. Reusing it
above 8,192 changes addition order. The split implementation at
a07d1ecb22af18bd3b18a58a96b26a787b3e95a1 merges partial softmax
statistics with reusable scratch and also changes addition order.
Use the original ordinary kernel as the bitwise oracle. Do not trade
away exactness to match a historical performance number.

## Scope and controls

Restrict the new path to dense head128 GQA and the inclusive range
8,193–8,448. Leave the default disabled. For dynamic-length capture
the specialized node must skip lengths above 8,192. The extended
node must return on short, invalid, out-of-capacity or above-limit
lengths. A scalar node handles larger supported lengths. Use the same
selector for host and graph execution. A captured graph fixes its
policy at capture. No host copy of the device length is allowed.

Adapt the FP64 reference and boundary probe at
86e15affca6975a44689156cb584f2ff8918e9d1. Measure CUDA event spans
on the decode stream separately from wall time, after warmup. Record
a fixed 16:2 query-to-KV head geometry with head width 128, FP16 KV,
and at least five alternating pairs. Exclude fixture creation and
readback. Start with the original off-path 8,192 and 8,193 controls.
Verify all outputs at 8,191, 8,192, 8,193, 8,197, 8,448 and 8,449.
Require the original absolute tolerance 0.001 plus 0.0001 times the
FP64 reference magnitude and exact output bits against normal dispatch.
Test dynamic lengths in both directions, nonzero sequence slots,
out-of-range lengths, head64 and sentinel regions. Check device bytes
after teardown. Test both cuBLAS configurations.

## Dispatch and review notes for the native baseline

Baseline 7cc4647876f223da184801e37c09bdd69ed128e6 contains the native
runtime built at 3595748693ef93d48492db7c43d72aa038021678.
In `cuda/kernels.cu`, the device-length wrapper passes the smaller of
cache capacity and 8,192 to `launch_gqa_attention`. That value sizes
the short node. It cannot tell the launcher whether to capture an
extended node. Use the actual cache capacity for that decision. Leave
the short node's allocation unchanged. Use the live length inside each
captured kernel before accessing Q, K, V, shared storage or output.

| Dense layout and policy | Short node | Extended node | Scalar node |
| --- | --- | --- | --- |
| head128 enabled | 1 through 8,192 | 8,193 through 8,448 | 8,449 and above |
| head128 disabled or head64 | 1 through 8,192 | none | 8,193 and above |
| Other supported dimensions | none | none | 1 and above |

Intersect each range with the valid cache before capturing nodes.
For host lengths retain the existing zero, capacity, head grouping and
sequence-slot errors. A device length of zero or above capacity must
leave output untouched. The current scalar kernel already has a
minimum-length parameter. Raise its lower bound only when the new node
is present. Check launch errors after each enqueue. A skipped node can
mask a second writer if both write identical bits. Include an isolated
guard check for each new boundary alongside complete graph replay.

The scalar oracle computes `expf(dot * inv_sqrt - max_score) / denom`
before the value product. Preserve that division and the multiply-add
order. Inspect generated instructions if a constant-width reciprocal
square root, fused operation or compiler setting changes rounding.
Reject any mismatched bit even if the FP64 tolerance passes. Count any
static shared scalars in addition to the 33,792-byte array and record
the actual compiled registers, spills and shared bytes.

## Request cohorts

Read `performance-contexts.json` from the November protocol at
412eb56f0fe2a598ef66e77d2190bc9ccf9090b4. Its SHA-256 is
`a3d3b51c9ce58eb893a74d0efece48f49a112e0a290ce457ddbcdf00530288c1`.
The historical ID fixture and ordinary raw prompt have distinct inputs.
Use the same model, capacities within a pair, seed zero and top-k one.

| Case | Historical IDs | Raw IDs with BOS | Output cap | Largest raw prompt plus budget |
| --- | ---: | ---: | ---: | ---: |
| Short | 65 | 66 | 512 | 578 |
| Medium | 2,060 | 2,061 | 128 | 2,189 |
| Long | 8,197 | 8,198 | 128 | 8,326 |

Both long budgets fit below 8,448. Check each input ID against its
own manifest. Keep the historical long control under the 3,600-second
deadline, including prompt processing. Record the last completed
position, first-token status, elapsed time and teardown separately
on timeout. A censored observation carries no paired throughput ratio.
Collect an ordinary reference at the first extended position from
the same valid prefix for exact logits, greedy ID and valid FP16 K/V.
This bounded check covers one transition. If a full ordinary trace is
missing, label full-trace equivalence inconclusive. Never infer it from
the transition, a synthetic fixture or matching decoded text alone.

## Frozen decision rules

First run the unchanged baseline. A median 8,193 event span at least
ten times the 8,192 median in both builds establishes a cliff worth
addressing. Stop otherwise. Compare off and on at 8,193 with identical
inputs and require at least a tenfold reduction in median event span
in each build before the model experiment. Record the CPU enqueue
interval and synchronized wall interval separately. Neither the CUDA
event interval nor the enqueue interval measures pure kernel service
time. Retain all warmups and trials. Stop on any execution, resource,
reference or bitwise failure. Do not tune around a failed gate.

Use Qwen2.5-3B Q8_0 SHA-256
`4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d`
with dense FP16 KV. Use historical capacities 1,024, 2,304 and 8,448
respectively. Evaluate the historical 8,197-ID request against the
3,600-second limit, separately from any raw prompt measurement.
Require completion and exact requested outputs and state. A timeout
ends that control cohort. Report completion as a feasibility result
only if full paired evidence is missing. A full scalar trace outside
the timed cohort can supply correctness evidence independently.

For paired measurements warm both arms and alternate order for five
pairs. Use median paired improvements and 10,000 paired bootstrap
resamples with seed zero for 95% bounds. Extend once to ten pairs
if either MAD/median exceeds 5%. For a performance promotion require
at least 5% complete-request improvement, greater than twice the
larger variation with a positive lower bound. Confirm on a separate
20 pairs when within one percentage point of the threshold or above
it with bounds crossing zero. Never pool a confirmation with a screen.
Incomplete evidence is INCONCLUSIVE. Retain negative results.
No default change is eligible.

## Reproduce the boundary diagnostic

Run from the research worktree with the November consolidation
checkout alongside the other workspace artifacts. Use a fresh output
directory each time.

```bash
source scripts/dev-env.sh
export RAW="$PWD/../integration-1211"
bash docs/experiments/2026-12-11-maxwell-integration/long-context/boundary.sh "$RAW/c/baseline-01"
```

The fixture constructs a deterministic query and dense FP16 cache
without a model, sampling or a tokenizer. Slot zero supplies the
timed input. A distinct third slot and a NaN tail guard against
unintended reads. The test checks all 2,048 outputs on every trial
against the FP64 reference and the exact warmed bits for that length.

## Opt-in experiment

Only `M40LLM_LONG_CONTEXT_ATTENTION=1` enables the new kernel.
Ordinary calls read the setting when eligible. Graph replay uses the
setting at capture. Release any captured graph before changing policy.
Use the same environment as for the initial diagnostic and run serially.

```bash
runner=docs/experiments/2026-12-11-maxwell-integration/long-context/boundary.sh
TEST_NAME=extended_head128_matches_scalar_and_reference bash "$runner" "$RAW/c/reference-01"
TEST_NAME=test_graph_extended_attention_dispatch bash "$runner" "$RAW/c/graph-01"
TEST_NAME=benchmark_extended_head128 bash "$runner" "$RAW/c/paired-01"
```

The last command keeps the query, physical cache, capacity and length
fixed at both settings. Each sample must match its own warmed bits and
both warmups must match each other. The first two commands are separate
correctness checks. Stop on any error. A trailing `0` or `1` selects
just the corresponding cuBLAS build.

## Historical model requests

Use the native cuBLAS build for model economics after both operator
builds pass. Run with the frozen November reader built in its pinned
checkout. Each invocation below requires a fresh destination.

```bash
runner=docs/experiments/2026-12-11-maxwell-integration/long-context/qwen.sh
bash "$runner" "$RAW/c/short-01" short
bash "$runner" "$RAW/c/medium-01" medium
bash "$runner" "$RAW/c/long-01" long
```

Each arm loads the same model, checks the input manifest SHA-256 and
warms eight positions at its own capacity. Reset all positions. Time
historical prompt encoding without automatic BOS, exact ID comparison,
session setup, dense sequential forward, top-k one sampling, session
teardown and text decoding. The engine computes a full row of logits
per processed position. Request one new position at a time to record
progress and enforce a monotonic deadline. Log prompt checkpoints at
multiples of 256 and through the transition. Retain output arrivals
and IDs. The instrumented request includes finite checks, retaining
sampled rows and a transition copy. Report model load, final state
readback, hashing and model teardown outside request timing. This is
an engine test and does not measure the HTTP or CLI endpoint.

At 3,600 seconds, censor the observation. Allow one in-flight step
to drain. If necessary, continue the already computed prefix only for
the separate correctness check through position 8,193. Log work beyond
the deadline separately. A process timeout of 7,200 seconds protects
against hangs including diagnostic readback. It never extends the
request deadline. Finish both arms of the first long pair in case of
censoring, then stop that series without calculating a paired gain.
A candidate that misses the request deadline fails the completion
gate even if its transition check passes.

Use SHA-256 over all little-endian FP32 logits for requested output
rows and all valid FP16 KV in position, layer, key then value order.
Check per-layer lengths before readback. For the transition, independently
hash the 8,193rd row and first 8,193 positions of KV, and compare the
greedy token. When both requests finish, require equal IDs, decoded
bytes, complete logit and KV hashes and stop behavior. Short and
medium are feature-off compatibility controls because neither reaches
the new path. Keep the ordinary public tokenizer behavior intact.

The November paired reader takes a field named `http_seconds`. For
these records it contains in-process request seconds. Use the reader's
ratio of median rates, resampling complete pairs. The operator replay
in `operator.sh` uses one call per CUDA event interval with this same
reader. Report operator results in calls per second or milliseconds.

## Untimed long-output reference

The first timed control hit the deadline before generation, leaving
full-output equality undecided. Run one separate scalar oracle with
the same input and ordinary device dispatch. Keep the original
censoring and exclude the oracle from all paired estimates. Its
18-hour process watchdog accommodates the observed scalar cost at
every long position. Stop on any mismatch, device or allocation
failure. Record the result as inconclusive if interrupted.

```bash
bash docs/experiments/2026-12-11-maxwell-integration/long-context/oracle.sh "$RAW/c" "$RAW/c/oracle-01"
```

The reference generates independently. Check every output ID, decoded
bytes, SHA-256 over all 128 complete logit rows and SHA-256 over
8,324 valid positions across 36 layers. Also check the transition
independently of the final state. This can establish parity for the
single request even when the one-hour control fails. It cannot
establish the general five-pair performance gate.
