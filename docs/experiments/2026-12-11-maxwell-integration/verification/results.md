# Phase F · Transactional verifier result

**PASS for exact state on the measured Qwen checkpoint. FAIL for the
5% complete-target admission gate.** The shared-weight schedule reduced
four-row verify-through-commit latency by **1.54%** against the fastest
exact control. Preserve the verifier on `research/1211-verification`.
Phase G requires a verifier that passes the complete-target gate.
Record Phase G as **deferred by prerequisite**, with no copy benchmark
or CLI wiring in this phase.

## Research provenance

The November 6 brief highlighted Qualcomm's OpenCL multi-column Q6_K
vocabulary-head GEMV for verifying two to four tokens, contributed by
Li He and Shangqing Gu. It motivated the shared-weight comparison for
small verification batches. Leviathan, Kalman and Matias provide the
algorithmic background for speculative decoding. [llama.cpp #31758](https://github.com/ggml-org/llama.cpp/pull/31758),
[merged revision](https://github.com/ggml-org/llama.cpp/commit/4b77dee0524c64b8471869232e2958bd9589607d),
[Leviathan et al., Fast Inference from Transformers via Speculative Decoding (ICML 2023)](https://proceedings.mlr.press/v202/leviathan23a.html).

Phase F uses M40-LLM's CUDA Q8_0 layer-major verifier, prepared FFN
layouts and dense KV transaction code. The measured result covers
target verification through commit. Its research revisions and
disposition are in the [integration ledger](../ledger.md#research-dispositions).

## Exact arithmetic and rollback

The test at f86221ce807e01719c194597ada78e29345a44d2 used the 65-input
historical prompt, Qwen2.5-3B Q8_0 and 512 greedy outputs. Each candidate
executed 127 four-token transactions and three serial tails. In both
cuBLAS builds the three schedules matched the ordinary reference
for the initial logits and all 511 continuation row digests, all
generated IDs, all 36 slot lengths and the FP16 KV across 576 live
positions. The aggregate logits and KV digests matched the qualified
Phase E reference. Replay the proof with [the evidence checks](replay.md).

The transactional tests cover widths of one through four accepted
positions, total rejection, cancellation, forgotten attempts,
interleaved sessions and correction by an ordinary step. They check
exclusive ownership, context, dense shape, capacity, cleared rejected
bytes and exact live KV. All six rollback fixtures passed in both
cuBLAS builds. The real four-row Qwen rollback test also passed in
each build. The first real-Qwen run remains archived. It failed the
device guard because Rust's `-1` auto-selection argument differs from
CUDA's resolved device index. The implemented guard checks the
device selected by the context.

## Real task continuations

The test at 40807f2b9dbd0e431ed4b3b3f7b100700c979526 also compared
12 original prompts with ordinary decode in each cuBLAS build.
Every schedule matched all 284 logit rows, output IDs and stop
behavior. All 36 live slot lengths and the valid KV digests agreed
for each task. Eight cases exercised direct four-row verification,
totalling 64 four-row transactions per schedule. Four short cases
used serial tails. This is a relative exactness check against the
December runtime on the pinned checkpoint and prompts.

## Operator result

The cuBLAS-on operator matrix at
6e24a09ae0b57030bee75f3baa9b0fa649f48841 retained 540 timed samples
across six arms, three layers and six row counts. The cuBLAS-off
matrix retained 360 across four arms. The prepared schedules had
exact parity in every cell. Native multirow and SGEMM changed the
FP32 reduction order and serve as numerical comparators.

| Qwen down layer | Four independent rows | Shared weights | Reduction |
| --- | ---: | ---: | ---: |
| 0 | 952.53 µs | 820.87 µs | 13.82% |
| 17 | 955.46 µs | 820.21 µs | 14.15% |
| 35 | 956.98 µs | 821.84 µs | 14.12% |

These are cuBLAS-on median wall times from the isolated down
projection. For the four-row cases, cached SGEMM took roughly 425 µs
with an additional 90,177,536-byte FP32 matrix. Including dequantization
raised it to roughly 1,151 µs. Channel reduction remains FP32. The
Maxwell cubin uses 128 registers per thread and 4 KiB dynamic shared
memory for the shared four-row down kernel. Independent rows use 56
registers. The four-row gate/up kernel uses 32 registers and 4 KiB
static shared memory. These entries reported zero local memory.

## Complete target

Five alternating rounds started after one warmup per arm on CUDA
12.9 with cuBLAS. All arms used the exact same loaded model, joint
gate/up, QKV, attention, native vocabulary and dispatch policy beyond
down projection. This is a resident perfect-draft control. It
includes target verification and transaction commit. It excludes
draft generation, transport and model load. In the separate
rejection observations, it includes an ordinary corrective step.

| Median across five requests | Serial down | Independent multirow down | Shared down |
| --- | ---: | ---: | ---: |
| Mean verify-through-commit per four rows | 316.665 ms | 310.287 ms | 305.505 ms |
| Target wall time for 511 continuation rows | 40.503 s | 39.693 s | 39.086 s |
| Full resident request wall time | 43.942 s | 43.134 s | 42.525 s |
| Prompt evaluation | 3,441.919 ms | 3,439.983 ms | 3,440.399 ms |
| Setup | 0.595 ms | 0.630 ms | 0.624 ms |
| Teardown | 0.107 ms | 0.125 ms | 0.116 ms |
| Target kernel launches | 227,289 | 213,573 | 213,573 |
| Median rejection through correction | 299.598 ms | 293.301 ms | 288.464 ms |

Shared weights improved median transaction latency by **3.524%**
against serial, with paired 95% interval **3.414–3.532%**. Against
independent multirow, the reduction was **1.541%**, interval
**1.424–1.547%**. The larger relative MAD was 0.046% against serial
and 0.028% against multirow. Neither comparison triggered the
predeclared extension or confirmation conditions. All 60 rejection
observations were retained with distinct commit and correction times.

Each arm had the same tracked 5,868,216,876 bytes after target
execution, including 1,521,188 bytes of verifier scratch. The resident
model kept 3,279,519,744 original weight bytes, 2,586,968,064 bytes of
prepared weights and 37,748,736 bytes of dense KV. Across the complete
timing cohort NVML sampled **5,747 MiB** peak with one compute process.
CUDA event spans remain separate from the wall-clock gate. They
contain ordered work across the participating streams and submission
gaps as well as device execution.

The shared down projection achieved its operator-level objective
while the rest of the unchanged target limited the overall gain.
Keep the code and evidence for future work with different target
economics. The current integration needs no verifier dependency or
new runtime flag.

## Evidence archive

The [archive](evidence.tar.gz) and [checksum](evidence.sha256)
retain the rejected and completed runs, owner traces, precision
checks, paired timing records and the independently replayed gates.
The [replay guide](replay.md) names the tested source and how to
recompute the results. Exact binary digests are retained with the
raw workspace evidence. The archived manifests report the model,
toolchain, GPU, executable, host and input settings on each run.
