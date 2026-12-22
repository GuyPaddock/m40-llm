# Cumulative joint Q8 qualification

The [isolated study](https://github.com/GuyPaddock/m40-llm/blob/c8afd7078a13754a12a8140bc2b03a43ab0e9ace/docs/experiments/2026-12-11-maxwell-integration/compound-q8/results.md)
qualified joint FFN and rejected packed attention. Carry forward only
the single-row joint path using model-owned pairs. Reject retain-split.
The [predecessor](../prepared-q8/results.md) already has native and
prepared down, opt-in token readback and the general upload repair.

## Protocol

Test whether joint gate, up and SwiGLU still improve warmed buffered
HTTP throughput by at least 5% with identical work after removal of the
duplicate storage control. Compare down-token with joint-token in the
same new binary. Keep seed zero, top-k one, default compressed KV,
32,768 server capacity, 66 raw prompt IDs and 512 generated tokens.
Require the same length stop, all sampled IDs and text. Compare CLI
and streaming companions as well. Record startup, sampled process
peak, CPU cost, host RSS and device allocation bytes. Peak is expected
to increase relative to down alone. No memory reduction claim applies
to that comparison.

Keep preparation disabled unless explicitly selected. Compare the
previous release at 18895a778036dd9fca3f45572866da8f9b216c6c against
the cumulative build with optional features off for TinyLlama 46/128
and Qwen 66/512 in separate default and dense cohorts. Investigate any
material regression in timing or memory.

Follow the same [pairing rules and device lock](../README.md).
Start with five alternating warm pairs and use 10,000 seed-zero paired
bootstrap draws. Extend once to ten pairs if MAD/median exceeds 5%.
Use twenty fresh confirmation pairs within one percentage point of the
gate or if a gain above it crosses zero in the interval. Require a
positive lower 95% bound and gain above twice the larger relative MAD.
Missing controls or persistent noise are inconclusive.

Stop on a correctness failure. Require exact intermediate bits in all
36 layers, budget rejection and cleanup, the historical dense 65-input
signature for all 512 logit rows and 576 valid KV positions, plus
21,024 launches for each selected consumer. Check both cuBLAS settings,
both KV policies and the existing tie, trace, stop and sampling
fallbacks. Run the cumulative matrix and separate TinyLlama retrieval
and Gemma checks. Preserve the existing 16-token truncation diagnostic
separately from the 32-token control.

Use the existing Phase D workspace and pinned readers. Keep RAW outside
the worktree with an empty e/cumulative directory for new measurements.
Each step stops on failure and creates fresh output.

```bash
source scripts/dev-env.sh
export RAW="$PWD/../integration-1211" RUSTFLAGS=-Dwarnings CARGO_BUILD_JOBS=12
e=docs/experiments/2026-12-11-maxwell-integration/compound-q8
for step in parity build matrix retrieval gemma tiny-default tiny-dense qwen-default qwen-dense qwen-enabled; do
    bash "$e/qualify.sh" "$step" || exit 1
done
```
