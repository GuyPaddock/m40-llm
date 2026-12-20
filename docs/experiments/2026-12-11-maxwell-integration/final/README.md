# Maxwell integration qualification

The cumulative branch rebuilds qualified changes from `main`
`fc67a2f705208a8e0515852b39ab11763c081657`. The final matrix uses
runtime revision `39c23cd0c02a048792e7ea979942945ee6738076`. The
[execution plan](../plan.md) and [commit ledger](../ledger.md) describe
the dependency order and the source of each port. See the [runtime
controls](../runtime-selection.md) for supported combinations.

## Decisions and scope

| Phase | Decision | Evidence |
| --- | --- | --- |
| A | PASS for GGUF validation, Q8 cache-scale synchronization, and graph dispatch parity. Graphs remain opt-in. | Exact graph and ordinary paths at the 8,192/8,193 boundary, cuBLAS replay and ordinary fallback. Graph performance is unqualified. [Foundation](../foundation/results.md) |
| B | PASS for native Q8_0 model admission. | Tested Qwen2.5-3B Q8_0 mapped all 36 layers and used the original 3,279,519,744 bytes of device weights. Dedicated and tied heads are checked. [Native generation](../native/results.md) |
| C | PASS for exact opt-in long-context completion at the measured geometry. INCONCLUSIVE for general speed. | Real Qwen continuation and an independent scalar oracle agreed on full logits and valid K/V. The ordinary request was censored by its deadline. [Long-context attention](../long-context/results.md) |
| D | PASS for the synchronized upload repair and optional prepared-down and guarded greedy readback. FAIL for prepared vocabulary copies. | Prepared down and guarded readback reached +56.94% combined in their matched Qwen request. Actual sampled peak increased from 4,110 to 4,933 MiB. [Prepared Q8](../prepared-q8/results.md) |
| E | PASS for optional joint gate/up/SwiGLU. FAIL for duplicate storage and the tested packed Q8 attention layout. | The joint-only path added +23.66% buffered throughput over the prior prepared-down and guarded-readback path, increasing peak from 4,933 to 6,580 MiB. The distinct packed weight-read path lost 25.08% throughput. [Joint FFN](../compound-q8/results.md) |
| F | PASS for isolated transactional verifier correctness. FAIL for target-verification speed. | Exact results and state, including 12 real continuation tasks. Shared weights gained 1.54% against the fastest exact control, below the 5% complete-target gate. [Verification](../verification/results.md) |
| G | Deferred behind F. | The gate for a copy-only live CLI study was unmet. The [verifier disposition](../verification/results.md) records the reopening requirement. |
| H | PASS for opt-in dense buffered prefill fairness. | Worst short-client gap fell from 400.656 s to 4.415 s. Median gap rose from 136 ms to 3.144 s. Medium TTFT rose 4.16% and timing-off completion rose 0.019%, with exact work and equal 7,848 MiB peaks. [Fairness](../prefill-fairness/results.md) |

The separate packed-prefill softmax repair applies to the existing
varlen kernel. It fixes a correctness defect reproduced on `main`.
The F16 serving probe and both cuBLAS unit-test runs qualified the
repair. [Focused evidence](../prefill-fairness/packed-parity.md)

The first cumulative run exposed a separate cache creation race on the
reference path. The first dense append regressed on pinned `main` and
the unmodified December runtime. The port of the historical KV setup
fix waits for initialization before publishing dense or compressed
cache storage. The immediate first-append regression and all scheduler
lifecycle tests passed with both cuBLAS settings.
[KV initialization evidence](../prefill-fairness/kv-initialization.md)

All performance claims apply to the measured model, settings and
checkpoint. The prepared and joint Q8 results use different controls.
KV quality remains bounded by the model-specific reference tasks and
token budgets. The project retains the direct FP16-K/Q4-V consumer
and its existing default cache policy. The December [dependency
protocol](../plan.md) retains the November closed directions.

## Final cumulative validation

Formatting, locked builds and strict all-target Clippy passed on the
host and in all four CUDA combinations. CUDA 12.9.86 emitted `sm_52`
for each release build. The measured CUDA/server executable with
cuBLAS had SHA-256
`32a5d6e50c3512cf81a080b3169e03b24bf41a1ac18ff6456d0dfe0299ce5d02`.

| Configuration | Executed passes | Failed |
| --- | ---: | ---: |
| Host without CUDA | 142 | 0 |
| CUDA/server, cuBLAS on | 249 | 0 |
| CUDA/server, cuBLAS off | 239 | 0 |
| CUDA, cuBLAS on | 229 | 0 |
| CUDA, cuBLAS off | 219 | 0 |

Each device total excludes one retrieval fixture invoked without a
model. The configured TinyLlama retrieval ran separately in both
cuBLAS modes. At 16 generated tokens all four cases failed their
answer check. At 32 generated tokens all four passed in
each mode. This matched the preceding qualification. Both Gemma 4
formats matched the short generation control and rejected prompts
over the context limit in all three arms. Decoder tests exercised
graph replay and ordinary fallback, exact boundary attention,
allocation and cleanup, the packed softmax fix, 32 immediate
first-append cases per device build and the four scheduler lifecycle
checks in both server builds. The historical Qwen signature retained
all 512 logit rows and 576 valid KV positions.

## Matched serving comparisons

Run the releases on the same M40 with driver 580.196.07 under the
common lock. Each row uses five alternating warmed pairs. Rates are
generated tokens per second over the complete buffered HTTP request.
Intervals resample pairs 10,000 times with seed zero. CLI and traced
HTTP IDs, decoded text, and stop reasons matched within each row.
The stream companions returned the same text. Peak is the sampled
process memory in the timed buffered runs.

| Control and workload | Control → final tok/s | Change | 95% interval | Peak both |
| --- | ---: | ---: | ---: | ---: |
| Main, TinyLlama default | 24.653 → 24.666 | +0.054% | +0.006 to +1.111% | 6,208 MiB |
| Main, TinyLlama dense | 25.910 → 26.004 | +0.362% | −0.064 to +0.804% | 6,200 MiB |
| Phase E, TinyLlama default | 24.661 → 24.672 | +0.041% | −1.024 to +0.150% | 6,208 MiB |
| Phase E, TinyLlama dense | 25.661 → 25.663 | +0.010% | −0.325 to +0.109% | 6,200 MiB |
| Phase E, native Qwen default | 5.858 → 5.855 | −0.054% | −0.273 to +0.011% | 4,110 MiB |
| Phase E, native Qwen dense | 6.127 → 6.118 | −0.153% | −0.889 to −0.018% | 4,391 MiB |
| Phase E, Qwen with joint Q8 | 11.346 → 11.347 | +0.010% | −0.025 to +0.086% | 6,580 MiB |

The comparisons found no material warmed throughput regression.
The native dense Qwen interval is below zero. The measured decline
is 0.153%. The comparisons also qualify neither a new general speed
gain nor a memory reduction. The strongest predecessor is the
[Phase E build](../compound-q8/results.md) at
`3e5b850f3bbcad3c66dc305301206b6731b0294c`, whose runtime sources match
the published Phase E base. Both joint Q8 arms used prepared down,
guarded greedy readback, joint-only ownership and a 2,468 MiB plane
budget. All other rows disabled the new optional paths. Phase E
supplies the matched native-Qwen comparison.

Median launch-to-health time was effectively equal for the Phase E
comparisons. The main dense TinyLlama comparison recorded 5.729 s
and 5.986 s. Health polling and model load are included. The raw
files retain the CLI and stream companions, server CPU observations,
host load and readiness. The matrix audit saw 4,044 GPU process
samples and 11 with no process name. The serving replays attributed
31,474 samples to 152 launch or CLI windows across seven cohorts.
The sample audits found no concurrent compute processes.

## Evidence and reproduction

The [archive](evidence.tar.gz) and [checksum](evidence.sha256) contain
the final run's source and build manifests, test logs, raw trials,
launch flags, hardware and process samples, and runner scripts. The
model and executable hashes are recorded separately from the raw
bytes. The workstation VM remained active. The first failed run
and its targeted reproduction are preserved in the [KV initialization
archive](../prefill-fairness/kv-initialization-evidence.tar.gz).

Replay the final data without a CUDA device. Use the pinned November
consolidation checkout at `412eb56f0fe2a598ef66e77d2190bc9ccf9090b4`
for its HTTP evidence reader. Run from the integration checkout with
a fresh extraction directory.

```sh
docs=docs/experiments/2026-12-11-maxwell-integration
archive=$(realpath "$docs/final")
(cd "$archive" && sha256sum -c evidence.sha256)
raw=$(mktemp -d ../integration-1211/final/replay-release.XXXXXX)
tar -xzf "$archive/evidence.tar.gz" -C "$raw"
bash "$raw/verify-release.sh" "$raw/release-02" \
    ../research-1121/consolidation "$docs"
```

To re-run hardware qualification, check out the recorded runtime
revision and use the same workspace layout and pinned model files.
Prepare the [main build receipt](../foundation/results.md),
[Phase E build](../compound-q8/README.md) and the [fairness inputs](../prefill-fairness/replay.md).
The archive contains the `qualify.sh` and `compare-main.sh` scripts
used in the raw `integration-1211/final` directory. Choose a new cohort
name and run the stages in order from the clean integration worktree.

```sh
source scripts/dev-env.sh
export RAW="$PWD/../integration-1211" RUSTFLAGS=-Dwarnings CARGO_BUILD_JOBS=12
cohort=release-reproduction
for step in build matrix retrieval gemma main tiny-default tiny-dense qwen-default qwen-dense qwen-joint; do
    bash "$RAW/final/qualify.sh" "$step" "$cohort" || exit 1
done
```

## Release recommendation

Publish the cumulative branch with the correctness repairs and native
Q8 path. Retain the bounded long-context, prepared Q8, joint FFN,
guarded readback and fairness controls as documented opt-ins. Keep the
existing cache defaults. Preserve the verifier and copy prerequisites
as research findings. The verified branch names and source commits
are in the [ledger](../ledger.md) and the [phase reports](../README.md).
