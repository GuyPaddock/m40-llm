# Phase E results on Tesla M40

**PASS for joint gate/up with joint-only storage.** Keep this opt-in.
On the [fixed request](README.md) it saved 10.79 seconds per warmed
buffered request relative to the strongest Phase D control. It cost
1,647 MiB more peak GPU memory. **FAIL for packed attention** with
a 25.08% throughput loss and unchanged peak. The combined comparison
was ineligible. Do not carry the packed kernels or retained copies
into integration.

## Serving

Each row used five fresh alternating pairs with a full warm request
per process. The control and candidate used prepared down, guarded
token readback, 32,768 server capacity and default compressed KV.
The 66 raw input IDs, all 512 greedy outputs, length stop and text
matched. CLI and streamed companions also matched. Prompt work and
sampling are included in buffered time. Startup is separate.

| Control → candidate | Wall s | Tokens/s | Change and paired 95% interval | Larger relative MAD | Peak MiB | Launch to health s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Down → joint | 56.030 → 45.240 | 9.138 → 11.317 | +23.850% [+23.531, +23.912] | 0.049% | 4933 → 6580 | 16.31 → 17.60 |
| Retained → joint | 45.217 → 45.222 | 11.323 → 11.322 | −0.012% [−0.108, +0.148] | 0.046% | 8227 → 6580 | 18.11 → 18.12 |
| Down → packed | 56.080 → 74.857 | 9.130 → 6.840 | −25.083% [−25.204, −25.018] | 0.032% | 4933 → 4933 | 16.56 → 16.57 |

**PASS for removing duplicates inside the joint engine.** The 20.019%
process peak reduction and 0.012% longer median wall time clear the
10% and 3% ownership limits. Neither arm used the duplicate planes
for execution. This comparison establishes no separate speed gain.
None of the three screens needed extension or confirmation.

Process peaks are sampled at 250 ms. CLI peak RSS in KiB was
6,700,216 → 6,744,648, 6,745,716 → 6,745,732 and
6,700,768 → 6,700,772 respectively. These are individual diagnostic
runs. The VM remained in scope. The result covers a single Qwen
checkpoint and request with seed zero and top-k one. No claim about
batched serving, other shapes, graph replay or other samplers follows.

## Correctness and resources

All eight dense runs at eb12c4d02311e57b7d4f838bae44f380cf9ed873
matched the corrected Phase D signature in both cuBLAS builds.
The separate 65-input fixture exercises all 512 full-logit rows,
generated IDs and text, and every valid FP16 KV byte at length 576.
Including eight warm tokens gave 21,024 down launches in every arm,
21,024 joint launches only in Joint and Retained, and 21,024 each
of packed QKV and output only in Packed. No token readback was used
in this fixture.

All 36 layers matched the native gate, up, SwiGLU, QKV before and
after bias, and attention output bits in the respective operator
checks. The three targeted M40 runs executed 1, 5 and 1 tests per
build with some overlapping fixtures. The tests cover cancellation,
guards, stale or mismatched sources, budgets, interrupted upload and
teardown. The source patches recorded before committing match the
Git diffs to the corresponding commits below. Nine host execution
weight tests and strict CUDA/server Clippy passed. The short synthetic
test has only two process samples including one unnamed sample.
Treat those samples as limited evidence of isolation. The shared
device lock, before/after snapshots and continuous serving records
are retained.

The original GGUF device blob stayed at 3,279,519,744 bytes. Extra
planes occupied 862,322,688 bytes for Down and Packed, 2,586,968,064
for Joint and 4,311,613,440 for Retained. The largest pair packing
buffer was 47,906,816 bytes. In the cuBLAS-on dense runs, packing
alone took 0.19, 0.22, 1.56 and 1.76 seconds respectively. The
per-load file hash took 9.22–10.41 seconds separately. All three
new kernels compiled to 32 registers per thread with zero local or
stack bytes. Static shared memory was 2,048 bytes for joint and
output and 512 bytes for QKV. These resource counts do not measure
occupancy or explain the packed slowdown by themselves.

## Ledger and replay

| Revision | Change |
| --- | --- |
| 6f16b0221aac3478a667f21aac2fa1cada96823b | Frozen protocol, historical source IDs and gates |
| 4644d561d0c9c19bab322cb53276c2f5c96eb874 | Checked pair packing |
| 8a27df39f991bd9e07c6111a866907c43f0b3996 | Joint CUDA, device owner and cancellation fixture |
| a4a62927eee4e09b9fe194d718a6202c16839a02 | Budget, ownership and single-row execution |
| bace1b1c0da4f2c92a68702e194fa381449e8bd6 | Packed attention and real projections |
| eb12c4d02311e57b7d4f838bae44f380cf9ed873 | Exact request and dispatch checks |
| c4f2a3fb1412aa7226aabd1066488f4756821f4f | Paired serving protocol and measured tree |

The CUDA 12.9.86 sm_52 release binary SHA-256 was
`43aea0d72758eb89ac78ca28eefc26f3354b4616ea3926c767c27c19409470e7`.
The M40 UUID was GPU-e590a24b-e805-dbcd-2e8b-b991dfe1f852 with
driver 580.196.07. [Evidence](evidence.tar.gz) contains 883 files
from integration-1211/e excluding the binary. The [checksum](evidence.sha256)
and independent replay cover the owner audit, arm settings, raw log
signatures, CLI, streaming and buffered comparisons and paired statistics.

Use the same sibling worktrees and compiled November readers as
[Phase D](../prepared-q8/results.md). Replay needs no GPU. For a
fresh run use an empty e directory under RAW alongside the corrected
Phase D controls. Keep the two builds and all comparisons serial.

```bash
source scripts/dev-env.sh
export RAW="$PWD/../integration-1211" RUSTFLAGS=-Dwarnings CARGO_BUILD_JOBS=12
e=docs/experiments/2026-12-11-maxwell-integration/compound-q8
bash "$e/replay.sh" ../research-1121/consolidation
# Fresh measurements only
bash "$e/parity.sh" down joint retained packed
for step in build joint ownership packed; do bash "$e/serve.sh" "$step" || exit 1; done
```
