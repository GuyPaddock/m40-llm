# Native Q8_0 admission

## Hypothesis and scope

The native projection kernels from the October feature branch can run
the exact Qwen2.5-3B Q8_0 checkpoint on all 36 layers with the main-based
runtime. Run the strongest original-storage dispatch for the model.
Select the single-row kernel with 128 threads for up to 128 blocks and
256 above, the 8 by 16 shared-activation kernel for at least four rows,
64 inputs and 16 outputs, and the block loop otherwise. Do not repack,
duplicate or materialize Q8 weights. Keep graph execution disabled.
Maintain the F16 and Gemma controls from the [foundation](../foundation/results.md).

This is model admission. The base has no qualified Qwen Q8_0 path, so
there is no legitimate percentage speed comparison to the F16-only
projection path. Separate the default cache from dense FP16 KV. No
speed, quality or memory recommendation follows from admitting a model.

## Controls and stop rules

Use the [November inputs](https://github.com/GuyPaddock/m40-llm/blob/412eb56f0fe2a598ef66e77d2190bc9ccf9090b4/docs/experiments/2026-11-21-protocol/performance-contexts.json)
and the Qwen blob whose SHA-256 is
`4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d`.
Verify the file externally before invoking the ignored canary. Reject
different weights, unsupported heads, invalid extents or partial GGUF
blocks. Raw primitive padding tests must supply complete final blocks.
Cover zero scales, zero inputs, odd output dimensions, 2-byte-only weight
alignment, untouched guard bytes, invalid grid dimensions and both FFI
entry points. Require exact products for dyadic inputs and signed bytes.
Verify both metadata orientations for embeddings, dedicated head priority,
tied Q8 output and finite full logits. Test malformed real layouts through
mapping, independently of the raw CUDA buffer contract.

The technical report describes the model family. The Ollama blob
identifies this Q8_0 fixture. [Qwen2.5 Technical Report (2024)](https://arxiv.org/abs/2412.15115),
[Ollama Qwen2.5-3B Instruct Q8_0 blob](https://ollama.com/library/qwen2.5:3b-instruct-q8_0/blobs/4420ccb0f1d9).

Require 252 Q8 projections and the tied head. Run the arithmetic prompt
from 616d628cf3f01cec84987bac5f9a2e7ac5bf06e1 with an eight-token cap,
automatic formatting, seed zero, top-k one, and a 2,048-position cache.
Run twice per cache mode in each CUDA configuration. Require the decoded
answer 4, real projection launches covering every layer and emitted row,
finite full-vocabulary logits at every step, greedy agreement, identical
repeated token IDs and FP32 bits within the mode, nonempty KV allocation
and return to the initial tracked device bytes. This small smoke checks
execution and determinism. It cannot establish long-context quality.

Check all input IDs for short, medium and long. Preserve normal raw prompt
handling. Inspect 2f4d7ca7944b7f204c024a109455f5a2ddc9629c separately.
That change would suppress a leading BOS in the product. Only the explicit
fixture uses the historical encoding without an added BOS. Require the
historical 65, 2,060 and 8,197 IDs and verify that the main-based requests
contain precisely one extra leading BOS. Never pool these populations.

## Measurement

Run the full regression matrix with strict warnings and the common shared
M40 lock. Include host-only server Clippy. Qualify supported F16 and Gemma
workloads against the preceding foundation. Use release builds, CUDA 12.x,
sm_52, one GPU owner and the same background configuration throughout.
Record failures and resolve any compatibility regression before promotion.

Establish the native short baseline using the frozen raw text, 512-token
limit, seed zero and top-k one. Use full model capacity on both endpoints.
Trace fresh CLI and buffered HTTP requests separately. Require identical
input and greedy IDs within each mode and identical response bytes throughout.
Keep cross-mode divergences separate. Warm both cache modes and alternate
five buffered pairs with tracing disabled, applying the original extension,
confirmation and variation rules. Record process peak, CLI wall time,
launch-to-health, CPU seconds and complete HTTP latency. Describe process
sampling gaps. Treat counts from the companion trace as indirect. Use the
long-context experiment for the bounded long request and matched controls.
Stop on invalid state, nonfinite values or unequal repeated work. A failed
admission blocks dependent acceleration experiments.

## Reproduction

Use the workspace, pinned worktrees, CUDA environment, paired tools and
original Phase A controls from the [foundation protocol](../README.md).
Keep its archived outputs in place. Set `RAW` to the directory containing
the existing control worktree and combined foundation build. The
following commands assume a new `b/combined` and fresh output paths.

```bash
source scripts/dev-env.sh
export RAW="$PWD/../integration-1211" RUSTFLAGS=-Dwarnings CARGO_BUILD_JOBS=12
d=docs/experiments/2026-12-11-maxwell-integration
mkdir -p "$RAW/b"
cargo clippy --locked --features server --all-targets -- -D warnings
bash "$d/foundation/build-matrix.sh" b/combined
bash "$d/native/test-native.sh"
bash "$d/native/regress.sh" "$RAW/b/regression-01"
bash "$d/native/qwen.sh" "$RAW/b/short-01"
```

The native server uses the original 32,768-position model capacity.
This differs from the 1,024-position short configuration in November.
For the historical comparison, inspect the explicit no-BOS input IDs
independently. The November replay tool reads the file named
`phase4-prompt-ids.json`. In this study it is a copy of the verified
main-based `main-prompt-ids.json`. Historical IDs remain in `case.json`.
CLI wall time includes tracing in the native short diagnostic.
Streaming timing measures a separate warmed companion. Only buffered
timing uses the paired screen. Compare each measured response against
the matching diagnostic before using the serving replay.

The Qwen run writes `owners.tsv` after stopping the monitors. Reconstruct
it from the original host timezone with the command below. The same
reader covers TinyLlama. Server attribution uses the launch PID. CLI
attribution infers one sampled PID per timed process window. A missing
owner, simultaneous samples, or an unknown process outside a CLI window
invalidates the report. Sampling at 250 ms can miss short overlaps and
transient peaks. Keep the shared lock through teardown.

```bash
TZ=America/New_York bash "$d/foundation/gpu-owners.sh" "$RAW/b/short-01"
```
