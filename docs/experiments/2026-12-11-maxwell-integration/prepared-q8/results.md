# Phase D cumulative results on Tesla M40

**PASS for two independent opt-ins and the general upload fix.**
With both options enabled, the warmed buffered Qwen request fell
from 87.88 to 56.00 seconds. Keep both disabled by default. Preparing
down weights requires additional memory and startup time. Token
readback alone requires a specific sampler. **FAIL for promoting
the vocabulary copy** under the original [research comparison](https://github.com/GuyPaddock/m40-llm/blob/dca4948104aaea0c307e8a731c9ed799fe81fb04/docs/experiments/2026-12-11-maxwell-integration/prepared-q8/results.md).
It remains outside integration. Its exact post-fix gain is unknown.

## Was earlier evidence invalidated?

The original failed tie comparison could not isolate kernel behavior.
A generic upload regression reproduced stale values in both builds
on main and on the first integration attempt. Preserve those failures.
[The exposure audit](uploads.md) distinguishes code paths and pins
all 13 October branches and 26 November branches. The earlier December
timings characterize binaries without the completion wait. Use the
fresh results below for decisions. No wrong generated sequence was
found in the matched rechecks. The checks cannot certify every older
execution, model or driver.

## Complete buffered request

Each row is a separate five-pair comparison at fixed default cache
policy and server capacity 32,768. Use the [frozen protocol](README.md)
and [additional checks](uploads.md). The baseline in each row is the
same corrected binary with both switches off. Rates use 512 generated
tokens over total warmed HTTP wall time with 66 input IDs, seed zero,
top-k one and length stop. Intervals use 10,000 seed-zero paired
resamples. The variation column is the larger relative MAD across arms.
All three comparisons cleared 5%, twice variation and a positive lower
bound. No screen required extension or confirmation.

| Enabled | Native → enabled tok/s | Gain | 95% interval | Variation | Peak MiB | Median launch to health s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Token | 5.827 → 6.190 | +6.22% | +6.02 to +6.66% | 0.124% | 4110 → 4110 | 6.51 → 6.52 |
| Down | 5.799 → 8.296 | +43.05% | +42.22 to +43.30% | 0.286% | 4110 → 4933 | 6.51 → 17.33 |
| Down and token | 5.826 → 9.143 | +56.94% | +56.69 to +57.48% | 0.134% | 4110 → 4933 | 6.50 → 16.31 |

These measurements supersede the original integration estimates for
this workload. The combined gain is directly measured. The earlier
research comparisons of adding one switch to the other are separate
populations. No incremental estimate follows by subtracting rows.

CLI companion wall times including load were 94.04 → 89.18 seconds
for token, 94.50 → 78.32 for down and 94.12 → 72.83 for both. The
last pair used 6,677,828 → 6,701,552 KiB peak host RSS. These are
single companion observations. CLI and server ID traces, buffered
outputs and stream bytes agreed. Streaming uses its own sampler.
No claim extends to streaming throughput, cold short requests,
other models, concurrent service or answer quality beyond exact
agreement on the checked paths.

## Resources and correctness

The 65-ID historical dense request is separate from the raw request.
Both corrected builds matched every one of 512 full-logit rows, all
generated IDs and all 576 valid FP16 KV positions with and without
preparation. The prepared runs used 36 down matrices, 21,024 launches
including warmup and 862,322,688 additional device bytes. The original
3,279,519,744-byte GGUF upload remained resident. The largest temporary
host planes took 23,953,408 bytes. With cuBLAS on, setup used 9.400 s,
including 9.114 s for hashing and 0.186 s for packing. The split kernel
used 55 registers and up to 4096 dynamic shared bytes. The greedy
kernel used 11 registers and 2048 shared bytes. Neither reported local
memory. Process sampling can miss transient peaks.

A close earlier token can win after FP32 probability rounding.
The M40 checks cover stable ties, fallback, nonfinite logits, stop,
tracing, seeded sampling, both KV policies and a four-byte read in
place of 607,744 bytes for the eligible step. Allocation, teardown,
partial failure, wrong model identity, stale views, incomplete tiles
and native multirow fallback passed. See [runtime controls](../../../minimal_forward.md#optional-q8-execution).

The [Phase C](../long-context/results.md) extended dense request ran
again with both Q8 options off. It matched the independent scalar
oracle at position 8,193 and on all 128 outputs and 8,324 valid KV
positions. First output arrived after 3,564.290 s. The resident request
took **3,599.604 s** and peaked at 3,536 MiB. PASS by only 0.396 s.
This is a feasibility observation. A dependable one-hour service
target and general percentage speedup remain INCONCLUSIVE.

## Feature-off regression against Phase C

| Model and cache | Previous → corrected tok/s | Change | 95% interval | Peak MiB both |
| --- | ---: | ---: | ---: | ---: |
| TinyLlama default | 24.473 → 24.569 | +0.391% | +0.008 to +0.491% | 6208 |
| TinyLlama dense | 25.636 → 25.792 | +0.608% | −0.002 to +0.885% | 6200 |
| Qwen default | 5.825 → 5.833 | +0.127% | −0.190 to +0.140% | 4110 |
| Qwen dense | 6.110 → 6.122 | +0.189% | +0.007 to +0.683% | 4391 |

Each row used five alternating pairs, unchanged outputs and the
same token counts as Phase C. TinyLlama used 46 inputs and 128 outputs.
No material regression was observed. The control was built at
8cd79fd6b2ca3be308963f97b687e94f2f4541fd.

The corrected matrix passed formatting, strict Clippy and 139 host
tests. CUDA/server executed 234 and 224 tests and CUDA alone 221 and
211, in cuBLAS on/off order. Each count excludes one unconfigured
retrieval test. The configured TinyLlama check again lost all four
cases at 16 tokens including dense and passed all four at 32 in each
build. Keep both outcomes. Both Gemma formats passed generation and
limit checks. The matrix audit found no concurrent compute owners
in 3,771 samples, including 13 without a process name.

## Provenance and replay

The implementation at c54342409d26f9345efbaa89ffecd04ba98b6e25
was built for CUDA 12.9.86 sm_52 at
18895a778036dd9fca3f45572866da8f9b216c6c. Serving and the long
recheck used identical runtime sources at
6b8f0dc35982dac17dfb0c806514c4e1556593f0. The CUDA/server cuBLAS
executable SHA-256 was
`6d447bc3f4b9a3efe8bbf6fc09f658e616ad58b7e89a4971ea090a660e049fae`.
The GPU UUID was GPU-e590a24b-e805-dbcd-2e8b-b991dfe1f852, driver
580.196.07. Keep the VM and recorded host load in scope.

The [archive](evidence.tar.gz) and [checksum](evidence.sha256)
cover 2,396 files from integration-1211/d/cumulative, excluding
binaries. The first attempt is at the root, the corrected matrix
and all timing cohorts under recheck. The archive includes negative
controls, source patches, model hashes, builds, resource logs,
timelines, IDs, state digests and raw HTTP timings. Run this offline
with the pinned November checkout and compiled readers.

```bash
q8=docs/experiments/2026-12-11-maxwell-integration/prepared-q8
bash "$q8/replay.sh" ../research-1121/consolidation
```
