# Phase E cumulative results on Tesla M40

**PASS for the opt-in joint Q8 FFN.** The warmed buffered Qwen
request took 45.26 seconds with the joint kernel and 55.97 seconds
with prepared down alone. Both arms used guarded token readback.
Throughput rose **23.66%** from 9.148 to 11.313 generated tokens/s.
The process used **1,647 MiB more GPU memory**. Leave this choice
to the operator. Keep native inference as the default.

## Decision and scope

The [protocol](README.md) uses identical work in five alternating
pairs per comparison. The incremental throughput gain had a paired
95% interval of +23.54% to +23.83% with 10,000 seed-zero resamples.
It exceeded 5% and twice the larger relative MAD of 0.0683%.
No comparison triggered extension or confirmation. CLI and server
traces agreed on 66 input IDs and 512 generated IDs with length stop.
The streamed and buffered companions returned the same text. These
measurements cover Qwen2.5-3B Q8_0 with the default compressed cache,
one request and top-k one. They give no general batch, long-context
or graph speed estimate.

| Down and guarded readback | Without joint | With joint |
| --- | ---: | ---: |
| Buffered HTTP median s | 55.967 | 45.258 |
| Server CPU median s | 55.98 | 45.26 |
| Launch to health median s | 17.35 | 17.86 |
| Sampled server process peak MiB | 4,933 | 6,580 |
| Diagnostic CLI wall s | 71.76 | 63.35 |
| Diagnostic CLI peak RSS KiB | 6,701,720 | 6,745,452 |
| Additional device plane bytes | 862,322,688 | 2,586,968,064 |

Each CLI time is one cold traced invocation. GPU sampling at 250 ms
may miss brief spikes. Both arms keep the original 3,279,519,744
GGUF device bytes. The 36 joint pairs cost 1,724,645,376 bytes, and
the largest transient host pair is 47,906,816 bytes. In the separate
cuBLAS-on dense correctness run, file hashing took 9.54 seconds and
packing took 1.36 seconds for the joint case. The 128-thread joint
kernel used 32 registers per thread, 2,048 bytes of static shared
memory and zero local or stack bytes in the targeted build.

The [original comparison](https://github.com/GuyPaddock/m40-llm/blob/c8afd7078a13754a12a8140bc2b03a43ab0e9ace/docs/experiments/2026-12-11-maxwell-integration/compound-q8/results.md)
found a 20.02% peak saving **against redundant split gate/up copies**
at essentially equal speed. The cumulative branch excludes those
copies. Packed attention lost 25.08% throughput at unchanged peak.
It failed independently, so the combined experiment was ineligible.
Reopen that path only for a different execution structure with exact
arithmetic and a credible whole-request budget.

## Feature-off compatibility

All four comparisons with the [corrected Phase D release](../prepared-q8/results.md)
preserved output, stops and peak memory. All intervals include zero.
TinyLlama used 46 input IDs and 128 outputs. The two Qwen comparisons
used 66 and 512. The controls within each row used the same KV format.

| Model and policy | Previous → current tokens/s | Change | 95% interval | Peak MiB both |
| --- | ---: | ---: | ---: | ---: |
| TinyLlama default | 24.512 → 24.502 | −0.042% | −0.232 to +0.362% | 6,208 |
| TinyLlama dense | 25.771 → 25.756 | −0.059% | −0.822 to +0.532% | 6,200 |
| Qwen default | 5.823 → 5.823 | −0.006% | −0.467 to +0.787% | 4,110 |
| Qwen dense | 6.079 → 6.108 | +0.478% | −0.236 to +1.004% | 4,391 |

## Correctness

Both cuBLAS modes matched the Phase D signature for all 512 full-logit
rows, greedy IDs, text and all 576 valid FP16 KV positions in the
historical 65-input dense fixture. The eight warm tokens bring the
down and joint counts to 21,024 each when enabled. Down-only recorded
zero joint launches. Tracing and nongreedy sampling fell back correctly.
Both cache modes produced the expected answer and stop. Every real
layer matched the original gate, up and SwiGLU bits. The tests cover
cancellation, invalid geometry, insufficient budget, swapped and stale
pairs, partial upload failure, guard words and complete teardown.

Formatting, strict Clippy, 142 host tests, 240 and 230 CUDA/server
tests and 227 and 217 CUDA-only tests passed in cuBLAS on/off order.
The counts exclude one unconfigured retrieval case per device build.
In the configured TinyLlama tests all four 16-token answers still
failed, including dense, and all four 32-token answers passed in
each build. Both Gemma 4 formats matched previous generation and
rejected the over-limit request. The matrix audit saw 3,971 process
samples including 12 unnamed samples and no concurrent compute owners.
The very short standalone synthetic test has sparse process samples.
Keep the shared lock and its full matrix reruns as additional controls.

## Provenance

Shazeer defines the SwiGLU operation. Anujj's fused gate/up and GLU
MMQ work in llama.cpp is the engineering precedent highlighted in the
October 30 brief. The MoE extension builds on the earlier dense MMQ
implementation. The brief used that precedent to investigate what
additional fusion work remained in M40-LLM. [Shazeer, GLU Variants Improve Transformer (2020)](https://arxiv.org/abs/2002.05202v1),
[dense MMQ #29948](https://github.com/ggml-org/llama.cpp/pull/29948),
[MoE MMQ #31188](https://github.com/ggml-org/llama.cpp/pull/31188),
[merged MoE revision](https://github.com/ggml-org/llama.cpp/commit/f5222f25c18da062ab2b8a2dbbfbf4feae398566).

Phase E ports M40-LLM's single-row, dense Q8_0 implementation for
Maxwell. The shared-scale kernel, joint packing, native accumulation
order and joint-only ownership come from the local research revisions.
[Packing](https://github.com/GuyPaddock/m40-llm/commit/4644d561d0c9c19bab322cb53276c2f5c96eb874),
[kernel and arithmetic](https://github.com/GuyPaddock/m40-llm/commit/8a27df39f991bd9e07c6111a866907c43f0b3996),
[joint-only ownership](https://github.com/GuyPaddock/m40-llm/commit/3e5221e73d47d69ed9cd8c1ae2b4591e5536a872).

The [ledger](../ledger.md) pins the narrow ports. All serving and
matrix runs used 3e5b850f3bbcad3c66dc305301206b6731b0294c with
CUDA 12.9.86 sm_52, driver 580.196.07 and device
GPU-e590a24b-e805-dbcd-2e8b-b991dfe1f852. CUDA/server with cuBLAS
had SHA-256 `d360ba916ceab30abb377b82bac39b55cba01f02d29fa667ce210df79bb3ee12`.
The earlier targeted checks retain source diffs and executable hashes.
The VM and recorded host activity remain part of this environment.

The [archive](evidence.tar.gz) contains 1,762 files from
integration-1211/e/cumulative excluding binaries. Verify the
[checksum](evidence.sha256), signatures, fixture counts, process
owners, flag selections, tokens, stops and statistics with the pinned
November readers from the integration checkout.

```bash
e=docs/experiments/2026-12-11-maxwell-integration/compound-q8
bash "$e/replay.sh" ../research-1121/consolidation
```
