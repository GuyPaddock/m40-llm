# Phase D cumulative qualification

The [research report](https://github.com/GuyPaddock/m40-llm/blob/dca4948104aaea0c307e8a731c9ed799fe81fb04/docs/experiments/2026-12-11-maxwell-integration/prepared-q8/results.md)
qualified independent opt-ins for prepared down projections and guarded
greedy readback. The vocabulary copy missed its incremental gate. The
integration omits both that copy and the incompatible eight-product
control. No default or sampling policy changes.

## Frozen comparison

We expect the restricted pair to retain an end-to-end advantage on
the same resident Qwen request, with no regression when disabled.
Use [the original research protocol](https://github.com/GuyPaddock/m40-llm/blob/dca4948104aaea0c307e8a731c9ed799fe81fb04/docs/experiments/2026-12-11-maxwell-integration/prepared-q8/README.md)
and [Phase C regression controls](../long-context/README.md).
The two questions use different controls.

* Compare native and down plus token in one cumulative release binary
  with default compressed KV. Measure the combination directly.
  Require identical 66 raw prompt IDs, 512 output IDs, stop and text.
  Require at least 5% higher warmed buffered HTTP throughput, more
  than twice the larger relative MAD and a positive lower 95% paired
  bound. Report process peak and cold start separately. Retain the
  ordinary 32,768 server capacity and record CLI capacity.
* With flags off, compare the Phase C build at
  8cd79fd6b2ca3be308963f97b687e94f2f4541fd with the new build on
  TinyLlama 46/128 and Qwen 66/512. Keep default and dense KV
  separate. Investigate reproducible slowdowns or higher residency.
  These regression controls do not need to demonstrate a speedup.

Run the CLI ID trace, streamed companion and buffered checks under
the single workspace lock. Start with five alternating warm pairs,
extend once to ten for relative MAD above 5%, and use 10,000 paired
bootstrap resamples with seed zero. Use a fresh 20-pair confirmation
within one point of the threshold or for gains above it whose interval
includes zero. Keep screening and confirmation data separate.

Stop on incorrect output, affected valid state, concurrent device use
or incomplete work. Require the 65-ID historical dense Qwen fixture
to match all 512 native rows and 576 valid positions. Require exactly
36 prepared matrices, 862,322,688 bytes and 21,024 launches including
eight warm tokens. Check generation with both cache policies and both
cuBLAS builds. Keep the separate TinyLlama retrieval diagnostics at
16 and 32 generated tokens. Recheck both Gemma formats.

## Reproduction

Use the sibling worktrees, hardware, models and host setup described in
[Phase C](../long-context/results.md). Set RAW to the evidence workspace
containing the prior controls. Use a fresh d/cumulative directory.
Run from this checkout with the pinned November readers built.

```bash
source scripts/dev-env.sh
export RUSTFLAGS=-Dwarnings CARGO_BUILD_JOBS=12
q8=docs/experiments/2026-12-11-maxwell-integration/prepared-q8
for step in parity build matrix retrieval gemma tiny-default tiny-dense qwen-default qwen-dense qwen-enabled; do
    bash "$q8/qualify.sh" "$step" || break
done
```

## Transfer correction and fresh run

The first matrix at 19a4407d1e55c749d24a2132ab942452bc1113ad
stopped on a device tie fixture returning 3 instead of 511. No serving
cohort ran on that build. The immediate-consumer regression reproduced
a stale read after a 151,936-float upload on unmodified main runtime
sources and the integration runtime. Both cuBLAS settings failed on
both revisions. The Phase 4 correction at
ad217af2add49e09287b54a7e30464616faa65af addresses the missing
completion wait on the general host copy.

Keep the first run intact. Recreate the full workflow above under
a fresh d/cumulative/recheck directory on the corrected build, with
the same Phase C predecessor, predeclared workloads and thresholds.
Require the original tie fixture and the transfer regression on all
four CUDA configurations. Check the throughput impact of the added
wait with both options disabled. No measurements are pooled across
the source change.
