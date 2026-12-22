# Foundation qualification on Tesla M40

The control is fc67a2f705208a8e0515852b39ab11763c081657. The final
matrix was built and launched from clean 155d1f9fa90d5f1c2f165889db53f39af3d97d83.
The serving binary SHA-256 values appear in `a/control.sha256` and
`a/combined/cuda,server-{0,1}.sha256`. The test snapshots use separate
target directories for each cuBLAS mode.
The [protocol](../README.md) and serving scripts were committed at
b4ce24a9825457f8d39118b6251ce11ff0b831f4 before serving measurements.
No runtime source changed between these commits. See the [ledger](../ledger.md)
for full provenance. Raw paths below are relative to the workspace directory
`integration-1211/`.

The checked tensor validation uses the GGUF spec for container alignment
and tensor offsets and ggml's `block_q8_0` definition for the encoded
weight layout. NVIDIA's CUDA 12.9 Runtime API is the reference for
stream and transfer ordering. [GGUF specification](https://github.com/ggml-org/ggml/blob/cd6d2b75f5d3e4b2f3fe8e8fbc6c8b84ac80e74a/docs/gguf.md),
[ggml Q8_0 block definition](https://github.com/ggml-org/llama.cpp/blob/775593b4b5dd531f7c80b028a4197d08a851a9a7/ggml/src/ggml-common.h),
[CUDA API synchronization behavior](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-runtime-api/api-sync-behavior.html),
[CUDA stream synchronization behavior](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-runtime-api/stream-sync-behavior.html).

## Compatibility

**PASS for the combined test matrix.** CUDA 12.9.86 emitted sm_52 cubins.
The driver was 580.196.07 on GPU-e590a24b-e805-dbcd-2e8b-b991dfe1f852.
Formatting, locked CPU build and strict all-target Clippy passed on the CPU
and on all four CUDA configurations. NVCC warns that a future toolkit
will remove offline compilation for older GPUs. Continue using CUDA 12.x.

| Configuration | Reported passes | Executed cases after excluding unconfigured retrieval | Exact TinyLlama replays |
| --- | ---: | ---: | ---: |
| No default features | 124 | 124 | Inapplicable |
| CUDA + server, cuBLAS | 209 | 208 | 8 |
| CUDA + server, native F16 | 199 | 198 | 0 |
| CUDA, cuBLAS | 196 | 195 | 8 |
| CUDA, native F16 | 186 | 185 | 0 |

Each CUDA configuration ran all 57 Cargo-listed binaries serially with
ignored cases included. Counts overlap between configurations. The
retrieval test returned early in the matrix and ran separately below.
The legacy MLP stub checks no real math. The projection and forward
fixtures provide the numerical evidence. Of 736 half-second compute
process samples, 14 had a PID and unavailable name. All named processes
matched test executables and no sample showed simultaneous owners.
A sampled trace alone cannot exclude activity between polls. The shared
advisory lock covered the entire run.

Reconcile `a/combined/*.tests` with the actual invocations, exit summaries,
TinyLlama dispatch, fixture presence and GPU samples with
`bash audit-matrix.sh RAW/a/combined` from this directory. Retained
`a/combined.audit` is the output. Each build has its own SHA-256 list
and feature log. The matrix script written into this package uses a
relative helper path and opens the existing lock for append. The executed
scripts are retained as `build-matrix.sh`, `test-matrix.sh` and `device.sh`
at the root of the raw directory.

### Checked layouts and Q8 scale reuse

**PASS** for checked GGUF shape products, offsets, bounds and pointer
binding. The invalid-size fixture ran in both build profiles
(`gguf-final.log`, `gguf-release.log`). Combined runs covered repeated
GGUF upload followed by F16 projection, native fallback after allocation
failure and actual cache eviction. **PASS** for guarded Q8 incremental
eviction and attention parity. Both shared-memory barriers compiled.
Bulk dense-to-Q8 history conversion still lacks a fixture allocating its
two required stores together. Keep its execution unqualified. November
main also passed eviction before repair, so this run alone cannot
demonstrate the original race.

### Graph arithmetic

**PASS** for the opt-in correctness repair. Each build had zero differences
in 96 short and 56 boundary comparisons, including 8192/8193, invalid
length guards, cancelled capture and cleanup. For eight prefixes, the
full 32,000 logits per prefix and every valid FP16 cache word matched.
The cuBLAS builds performed all eight replays. Without cuBLAS the native
F16 Q projection attempted an unsupported stream synchronization during
capture, returned -3 and disabled the graph. Ordinary fallback preserved
the same state. In both cases tracked device bytes returned to their
pre-session value. This is a lifetime check. It does not measure process
peak. Leave `M40LLM_DECODE_GRAPH` off by default. No speed conclusion.

The October 30 brief pointed to theIvanR's legacy cuBLAS and graph
compatibility proposal, which reported tests on Kepler K40c GPUs.
It motivated measuring graphs on legacy hardware. The Maxwell parity
repair came from M40-LLM's October 31 dispatch follow-up and aligns
attention arithmetic and fallback. [llama.cpp #30727](https://github.com/ggml-org/llama.cpp/pull/30727),
[M40-LLM parity port](https://github.com/GuyPaddock/m40-llm/commit/fce893cd272b0e040071772839ae54ae0da7f889).

Joel Agnel's shape-keyed graph cache, building on Lisiyuan233's
proposal, is related work for workloads that repeatedly recapture
graphs of different shapes. Phase A validated dispatch parity with
the existing graph lifecycle. A shape-keyed cache would need its own
recapture profile and qualification. [llama.cpp #31004](https://github.com/ggml-org/llama.cpp/pull/31004),
[original proposal #28666](https://github.com/ggml-org/llama.cpp/pull/28666).

### Regression investigation

The first combined attempt stopped at `forward_one_token_minimal_smoke`
(`a/matrix/cuda,server-1.log`). A clean main control reproduced three
head-width failures across minimal and toy tests. In contrast, the
layer suite passed all 17 cases in its usual order. Running tests alone
then reproduced a fourth head-width failure and two direct-attention
errors on dense storage (`a/control-forward.log`, `a/isolated.log`).
Earlier compressed fixtures had left global policy set to dense.
Scoped guards fix both directions of contamination. Explicit stream
completion protects host readback. The layer smoke now checks the final
output instead of a newly loaded embedding. Both builds passed the
grouped and isolated checks in `a/readback-{0,1}.log`. Original numerical
tolerances and production defaults are unchanged.

### Retrieval smoke

The model paper identifies the TinyLlama family. The validation fixtures
and evidence identify the exact F16 artifact. [Zhang et al., TinyLlama (2024)](https://arxiv.org/abs/2401.02385).

**INCONCLUSIVE for quality.** The two explicit TinyLlama runs in
`a/serving-01/retrieval/{0,1}.log` executed both dense and direct
FP16-K/Q4-V configurations with top-16 at target 64. Both nominal
placements had 52 input IDs and the same needle positions. Every arm
hit the 16-token cap at `Important secret code: ZXQ-NEEDLE-417` before
the final two digits of `ZXQ-NEEDLE-41729`. No dense answer passed.
All positions were recent. This smoke exercises setup and generation,
without testing historical block selection or supporting quality claims.
The compressed allocation was 54,791,000 bytes against a dense 46,137,344.
These are tracked KV bytes for this particular allocation.

### Gemma 4 text inference

See the model report for the Gemma 4 architecture. The checks below
cover the text-inference fixture. [Gemma 4 Technical Report (2026)](https://arxiv.org/abs/2607.02770).

**PASS** for short greedy generation, limit rejection, metadata and the
synthetic sliding-window test. In `a/serving-01/gemma`, both Q8_0
(`acaed337ee49878a1037d6f5bb5ddaa2d18fa7e75b3e5d307cdefd7d405c4a40`)
and UD-Q8_K_XL
(`612de114da757231e1bc9383722b971be97aa29eb1c4c35ef836d6b3c7ed5ad0`)
returned `Hello! Yes, I am here.` for the 19-token auto prompt with
an eight-token budget. The base with cuBLAS and both integration
configurations agreed byte for byte. All six rejected 32,767 raw IDs
plus a budget of two against the 32,768 limit with empty stdout.
The chunked sliding-window fixture exercised retention independently.
The short live prompt never wrapped a real 12B window. These checks
do not qualify long Gemma requests or the separate Qwen path.

The highest sampled process use across the two files was 13,345 MiB
for both cuBLAS executables and 13,112 MiB for the native integration
build. Four half-second samples lacked a process name. None had two
owners. The native build has no native main timing control here.

### TinyLlama F16 serving

The release server used one sequence, all 22 layers, the model capacity
of 2,048 positions, greedy top-k one, seed zero and graph execution off.
The 46 input IDs matched the pinned fixture. The diagnostic tokenizer
printed a 32-token head and 16-token tail with two overlapping IDs.
Separate CLI and buffered HTTP traces supplied the sampled IDs.
Timed requests used uninstrumented decoding. Validate response bytes
on every request, including warmups. The entire default request fits
in the 1,024-token recent window, so the direct historical consumer
is configured but has no historical work here.

Each column gives the median across five warmed, alternating pairs
except for maximum sampled server memory and pooled streaming gaps.
CLI wall time includes process startup. Each timed server starts fresh.
The HTTP results exclude startup and warmup. CPU time is the process
user plus system delta around one buffered request. A streaming record
can contain empty text. Gaps are between arrivals of client records,
not timestamps of GPU computation. Neither HTTP build exposes prompt
or decode timing fields. The companion traces provide indirect work
accounting. No kernel service time or internal TTFT is inferred.

| Cohort and metric | Main | Integration |
| --- | ---: | ---: |
| Default buffered seconds | 5.2284 | 5.2231 |
| Default output tokens/s | 24.482 | 24.507 |
| Default MAD / median | 0.072% | 0.144% |
| Default server CPU seconds | 5.24 | 5.23 |
| Default launch to health seconds | 6.504 | 6.503 |
| Default server peak MiB | 6,208 | 6,208 |
| Default CLI wall seconds | 12.20 | 12.15 |
| Default stream seconds | 5.234 | 5.231 |
| Default first record ms | 1,397.6 | 1,393.6 |
| Default record gaps median / P95 ms | 31.33 / 34.78 | 31.41 / 34.82 |
| Dense buffered seconds | 4.9817 | 4.9976 |
| Dense output tokens/s | 25.694 | 25.612 |
| Dense MAD / median | 0.599% | 0.140% |
| Dense server CPU seconds | 4.98 | 5.00 |
| Dense launch to health seconds | 6.508 | 6.786 |
| Dense server peak MiB | 6,200 | 6,200 |
| Dense CLI wall seconds | 12.29 | 12.22 |
| Dense stream seconds | 4.988 | 5.004 |
| Dense first record ms | 1,339.9 | 1,347.1 |
| Dense record gaps median / P95 ms | 29.91 / 32.87 | 29.96 / 32.75 |

**PASS for serving compatibility. FAIL for a speed or memory claim.**
Each mode preserved all 128 sampled IDs through the length stop,
on both traced endpoints. All output bytes matched within each mode
and every measured stream had 128 records. In `a/serving-01`, see
`tiny-default/replay.json` for +0.101% buffered throughput
(95% paired interval −0.095% to +0.431%) and `tiny-dense/replay.json`
for −0.319% (−0.836% to +0.595%). Neither cleared the 5% threshold.
Neither required extension or confirmation. The dense CLI median
improved 0.57% with a positive lower bound. This secondary change is
too small to qualify. Sampled process peaks were identical within each
cache cohort. The default sidecar increased tracked KV allocation by
8,653,656 bytes. There is no basis here to change cache defaults.

### Startup investigation

The [separate health protocol](health.md) was committed at
7400938a070cfb288e4275001c40bfbe6585ccff. It isolates the dense
readiness difference using 25 ms polling after the first screen used
250 ms polling. The two populations remain separate.

**PASS for the diagnostic.** All twelve launches became healthy.
After warmup, the medians were 6.264 s and 6.236 s. The relative
slowdown was −0.449%, with a paired bootstrap interval of −4.863%
to +1.829% and MAD/median of 0.689% and 0.737%. The one-poll increase
did not reproduce. See `a/health-01/ns.tsv` and `health.awk` for the
ten measurements, warmups and 10,000 paired resamples with seed zero.
This diagnostic provides no evidence of faster startup.

### Disposition

Advance the checked layouts, Q8 barriers, graph dispatch correction and
fixture repairs. Preserve all existing defaults. The short TinyLlama
checks and Gemma smokes leave long-context quality open. Native Qwen
projection admission is the next independent gate.

### Evidence and independent replay

Run from this directory with the November release tools from the
[protocol](../README.md#reproduction). The archive excludes executables
and model weights. It includes the initial failed suite, selected
individual probes, model and binary digests, the final matrix and all
serving records. Paths in the logs describe the original machine.
The host ran its existing VM. This is one host cohort. The raw
`host-load.log` files retain CPU and I/O pressure samples and VM
tick counters. A clean-host rerun would form a new cohort.

```bash
set -euo pipefail
export TZ=America/New_York
sha256sum -c evidence.sha256
archive=$(mktemp -d)
tar -xzf evidence.tar.gz -C "$archive"
gawk -f health.awk "$archive/a/health-01/ns.tsv"
bash audit-matrix.sh "$archive/a/combined" | diff "$archive/a/combined.audit" -
november=../../../../../research-1121/consolidation
tools="$november/target/release/examples"
serving="$november/docs/experiments/2026-11-21-serving-baseline"
for mode in tiny-default tiny-dense; do
    run="$archive/a/serving-01/$mode"
    bash "$serving/replay.sh" "$run" | diff "$run/replay.json" -
    "$tools/research_http_pairs" "$run/timings.jsonl" | diff "$run/screen.json" -
    bash companions.sh "$run" "$tools/research_http_pairs" | diff "$archive/a/$mode-companions.json" -
done
```

The companion audit reconciles server PIDs with the launch logs and
requires a single sampled GPU owner inside each CLI wall interval.
Those CLI PIDs are inferred by time. It also verifies stream responses,
arrival order, byte identity and accounting. The 250 ms sample period
can miss shorter peaks. Use the original host timezone
(`TZ=America/New_York`) for local GPU timestamps. Recreate the archive
from the preserved workspace with `bash archive.sh "$RAW" "$PWD"`.
