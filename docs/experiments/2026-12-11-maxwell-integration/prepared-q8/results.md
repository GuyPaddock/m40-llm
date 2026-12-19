# Selective Q8 results on Tesla M40

**Carry forward down preparation and guarded device token readback
as independent opt-ins. Leave prepared vocabulary weights in research.**
All three paths passed the [numerical checks](correctness.md).
The extra vocabulary copy missed the [incremental gate](incremental.md)
in all three settings. Keep native vocabulary GEMV, multirow dispatch,
prompt handling and existing KV defaults.

## What changes for a user

* With no space for another weight copy, token readback alone gave
  6.02% more buffered tokens/s with no measured peak increase. It
  applies to untraced greedy Q8 decoding in ordinary generation.
  The separate streaming and batch schedulers keep their sampler.
* With room for another 823 MiB, preparing down projections improved
  sustained throughput by 44.14%. Adding the readback switch gave
  another 8.72% against the down-only control, reaching 9.16 tokens/s.
  The two figures come from separate paired populations. Do not
  multiply them to infer a paired speedup over native.
* Allow about nine to ten seconds of extra startup on this host when
  preparing weights. The full-file SHA-256 dominates the extra cost.
  Short cold requests can lose. No claim extends to all checkpoints,
  long requests, concurrent serving or model quality beyond exact
  agreement on the tested paths.

## Paired buffered HTTP

Use [the frozen protocol](README.md). Ordinary Qwen2.5-3B Q8_0 raw
requests used the checked 66 IDs and 512 greedy outputs with the
default direct FP16-K/Q4-V policy, 32,768 server positions and
912,010,896 allocated KV bytes. Each pair alternated order, launched
one fresh server per arm and paid for a complete warmup before the
timed request. All ten cohorts reproduced the same IDs, text and
length stop in separate CLI and buffered checks. Timed requests
verified the exact response with counts from those companions.
The public server did not supply per-token metrics.

The decision population is the fresh confirmation where present.
Intervals use the 10,000 paired seed-zero bootstrap draws. Variation
is the larger arm MAD divided by its median, in percent. Every
passing gain exceeds twice that variation. Peak is sampled process
MiB. Times in this table exclude server launch and warmup.

| Control → candidate | Pairs | Median tokens/s | Gain % [95% interval] | Variation % | Peak MiB | Decision |
| --- | ---: | --- | --- | ---: | --- | --- |
| Phase C → disabled | 5 | 5.832 → 5.844 | 0.20 [−0.09, 0.48] | 0.222 | 4110 → 4110 | PASS compatibility, speed inconclusive |
| Native → down | 5 | 5.843 → 8.422 | 44.14 [41.44, 44.41] | 0.266 | 4110 → 4933 | PASS |
| Native → vocabulary | 20 | 5.850 → 6.037 | 3.20 [3.02, 3.32] | 0.122 | 4110 → 4425 | FAIL |
| Native → both families | 5 | 5.859 → 8.800 | 50.20 [48.79, 50.48] | 0.045 | 4110 → 5249 | PASS against native only |
| Native → token | 20 | 5.851 → 6.204 | 6.02 [5.95, 6.25] | 0.167 | 4110 → 4110 | PASS |
| Both → both + token | 5 | 8.794 → 9.594 | 9.10 [9.01, 9.82] | 0.076 | 5249 → 5249 | PASS for token |
| Down → both | 20 | 8.421 → 8.789 | 4.37 [4.27, 4.51] | 0.135 | 4933 → 5249 | FAIL for vocabulary |
| Down → down + token | 5 | 8.425 → 9.159 | 8.72 [8.42, 8.78] | 0.057 | 4933 → 4933 | PASS |
| Token → down + token | 5 | 6.200 → 9.157 | 47.68 [47.42, 47.83] | 0.060 | 4110 → 4933 | PASS |
| Down + token → both + token | 20 | 9.155 → 9.582 | 4.67 [4.60, 4.73] | 0.072 | 4933 → 5249 | FAIL for vocabulary |

Four independent five-pair screens triggered confirmation. Vocabulary
alone measured 3.12% [2.80, 3.61], token alone 5.95% [5.73, 6.44],
vocabulary added to down 4.26% [4.16, 4.96] and vocabulary added
to down plus token 4.61% [4.59, 4.64]. The first activated the
reader's inherited 3% check. The effective gate remained 5%.
No variation extension was needed. Preserve all 130 timed pairs
and their warmups. There was no parameter search.

## Cost and mechanism

In the native/down comparison, median launch-to-health increased
from 6.24 to 15.54 s. The single CLI diagnostics, including startup
and ID logging, took 93.68 and 76.47 s with peak RSS 6,677,664 and
6,701,208 KiB. The measured stream companions took 87.58 and 61.06 s
to finish with first nonterminal records at 9.10 and 5.69 s.
Vocabulary alone took 100.35 s cold against 93.58 s native and
reached 7,000,208 KiB host RSS. Down plus token took 71.68 s
cold in the down comparison with 6,701,232 KiB RSS. Token alone
had median launch-to-health 6.25 s in both arms. Its separate
streaming traces took 87.58 and 87.72 s, consistent with bypassing
the ordinary generation sampler. These are single diagnostics.
Client record arrival measures transport as well as model work.

A second set of in-process companions used actual generation on
the raw inputs, warmed with a two-output request. The prompt and
decode spans include logits evaluation. Host sampling and additional
runtime costs are included in total. All per-row attempts used the
intended kernels. Each token arm issued 511 device top-one calls,
reducing total D2H from 351,923,840 to 41,368,700 bytes in these runs.
The similar forward spans with lower total time are consistent with
avoiding the host probability sort. This test cannot apportion the
improvement precisely between sampling and copies.

| Arm | Split launches | Prefill s | Decode s | Generation s |
| --- | ---: | ---: | ---: | ---: |
| Native | 0 | 7.828 | 74.467 | 87.387 |
| Down | 20772 | 4.765 | 50.924 | 60.728 |
| Vocabulary | 577 | 7.510 | 72.184 | 84.675 |
| Both | 21349 | 4.486 | 48.752 | 58.245 |
| Token | 0 | 7.817 | 74.482 | 82.406 |
| Down + token | 20772 | 4.767 | 50.869 | 55.752 |
| Both + token | 21349 | 4.489 | 48.702 | 53.306 |

The [operator measurements](operators.json) used one resident model
per selection and checked all output bits. The FFN includes two
gate/up projections, both stream waits, SwiGLU and down. It excludes
normalization and residual addition. Median microseconds per call
over five pairs of 32 calls follow. Event spans may include idle
gaps and dependencies. Submission is host elapsed through enqueueing
the stop event. Wall includes its synchronization.

| Operation | Event native → prepared | Submission | Wall |
| --- | --- | --- | --- |
| Layer 0 down | 1804.75 → 287.61 | 3.92 → 4.80 | 1805.11 → 287.94 |
| Layer 0 FFN | 2684.05 → 1356.79 | 17.29 → 17.91 | 2684.74 → 1357.24 |
| Tied vocabulary | 7239.18 → 2942.81 | 4.43 → 4.64 | 7240.03 → 2943.94 |

## Reproduction

The [archive](evidence.tar.gz) contains 5,127 files. Its [checksum](evidence.sha256)
covers raw data, development failures, build manifests, host and GPU
timelines, process attribution, CLI traces and cold-start records.
Run from this worktree with the November checkout at
412eb56f0fe2a598ef66e77d2190bc9ccf9090b4 and its release readers
built. The offline replay independently matches the two state digests,
operator data, paired reader summaries, output traces and process owners.

```bash
q8=docs/experiments/2026-12-11-maxwell-integration/prepared-q8
bash "$q8/replay.sh" ../research-1121/consolidation
```

For a fresh serial run use a new RAW workspace containing the Phase A
and C controls, including the original main checkout in RAW/control.
Keep the same sibling research worktrees, input manifest, model and
shared lock. Never overwrite earlier evidence. Source scripts/dev-env.sh
first, export RAW, RUSTFLAGS=-Dwarnings and CARGO_BUILD_JOBS=12.
Use commit db825c5ab63da63580427379027a79df01a2acfc for the complete
runner. The source and build inputs are identical to the measured
binary built at 029a2f4da6d56ee17caa7da8d187f636ad80d201.

```bash
bash "$q8/parity.sh" "$RAW/d/parity-01"
bash "$q8/diagnostics.sh" "$RAW/d/diagnostics-01"
bash "$q8/serve.sh" build
bash "$q8/serve.sh" predecessor
for arm in down head both token; do
    bash "$q8/serve.sh" "http-$arm" native "$arm"
done
bash "$q8/serve.sh" http-both-token both both-token
out="$RAW/d/diagnostics-01/companion-down-token"
bash "$q8/run-test.sh" "$out" q8_companion q8_raw_companion down-token 1
grep '^{' "$out/log" | jq -es 'map(select(.kind=="companion"))|select(length==1)|.[0]' > "$out/record.json"
jq .ids "$out/record.json" | cmp - "$RAW/c/qwen-default/ids-1.json"
bash "$q8/serve.sh" http-add-head down both
bash "$q8/serve.sh" http-add-token down down-token
bash "$q8/serve.sh" http-add-down token down-token
bash "$q8/serve.sh" http-add-head-token down-token both-token
```

The measured Tesla M40 24 GB UUID was GPU-e590a24b-e805-dbcd-2e8b-b991dfe1f852,
driver 580.196.07, CUDA 12.9.86, sm_52 and Rust 1.95.0. The candidate
SHA-256 was `776af2065efcfd2b27a71649559c10a87cc3ab25de13f136df635eb67026f8ac`.
The Phase C binary was `5418c414f9ab346ab11efe2df4114361b5e08d22dab3d4386daf823f0eeb4460`.
Only the explicit predecessor comparison crosses binaries.
The background VM and host configuration were left alone.

## Research commit ledger

| Revision | Purpose |
| --- | --- |
| 204330aea851bb6fb2fc920fb044f1118c74ecf1 | feat(infer): split Q8 scale and code planes |
| 664b21941df3402f2741c0b58e8758a64c098df0 | feat(cuda): own prepared Q8 device planes |
| d6d64a987c1a55415cfb4b7a8add2b34615f1554 | feat(infer): budget model-owned Q8 planes |
| 1975e9da1000776ec7e3e3b5cfae9260b020bfa7 | perf(cuda): preserve Q8 split row order |
| f44673485c1d0dd3fad0bd205dc6d6586eb5846d | perf(infer): route prepared Q8 single rows |
| 2bf98f69f1cb308da6c064fc39685b89e15ffda8 | perf(cuda): read back guarded Q8 greedy IDs |
| 4a2d7718756ff75b069f9a1c325f846f74aefc0e | feat(generate): gate Q8 greedy token readback |
| d387d31eeaea950f6a777a1659679eee467c5e25 | docs(perf): freeze prepared Q8 comparisons |
| 053cc22d10fc0c31f366760a0ed20974bb37423c | test(infer): verify prepared Q8 request state |
| 5f5773fd36733bb53fbb403532a2ce8e68810dc9 | test(perf): pair Q8 FFN and projection spans |
| e0b0512d537025947c0f481af7217e78f6f1490d | test(perf): check Qwen serving inputs and work |
| 029a2f4da6d56ee17caa7da8d187f636ad80d201 | test(perf): pair Q8 serving configurations |
| db825c5ab63da63580427379027a79df01a2acfc | test(perf): isolate the cost of the Q8 head |
