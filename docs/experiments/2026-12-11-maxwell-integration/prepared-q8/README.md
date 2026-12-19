# Phase D — Selective Q8 execution

## Decision to make

Can a lossless split of GGUF Q8_0 scale and code planes improve
complete Qwen2.5-3B short requests enough to pay for a second copy
of the selected weights? Can a separate device top-one readback
improve requests without any new weight copies? Start from the
[qualified Phase C tree](https://github.com/GuyPaddock/m40-llm/tree/9ef774e5edd88c28d38462da1dc7a8ec25be6cc3).
Preserve ordinary dense and compressed KV dispatch. November's
11.776% observation used a different reduction order and engine.

## Fixed comparisons

Use the same release build with options off as the experimental
control and compare it with the preceding qualified native binary.
Use Qwen SHA-256
`4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d`.
Every arm retains the original 3,279,519,744 weight bytes. Extra
payload figures below are predictions. Measure owners and sampled
process peaks separately.

| Arm | Families | Budget MiB | Extra device payload | Device top-one |
| --- | --- | ---: | ---: | --- |
| Native | none | 0 | 0 | off |
| Down | down | 823 | 862,322,688 | off |
| Head | vocabulary | 316 | 330,612,736 | off |
| Both | down,vocabulary | 1,138 | 1,192,935,424 | off |
| Token | none | 0 | 0 | on |
| Both + token | down,vocabulary | 1,138 | 1,192,935,424 | on |

Set `M40LLM_Q8_EXECUTION_WEIGHTS=split` only in the three prepared
layouts. Select `M40LLM_Q8_EXECUTION_FAMILIES` and set
`M40LLM_Q8_EXECUTION_BUDGET_MB` as above. The two token arms set
`M40LLM_CUDA_GREEDY_ARGMAX=1`. Off is the default for both options.
Use the 32-product version exclusively. Do not tune the launch width.
Test the token option separately from preparation. Do not credit
a combined gain to both components without the corresponding
incremental comparison.

## Correctness precedes timing

Verify sm_52 code, device identity, clock, owner and load logs,
exact input and model hashes. Use the shared physical lock in
`research-1121/raw/m40-benchmark.lock` for all GPU work. Preserve
staged test builds with their source patches. Commit the measured
implementation before trial collection.

* Check complete planes, original FP16 bits, signed payloads, shape,
  aliases, family admission, failed partial allocations and model
  lifetime on both cuBLAS builds. The historical eight-product
  arithmetic is an intentional negative control. Compare native and
  prepared outputs bitwise for both thread counts and launch APIs.
  Include incomplete output tiles, guards, zeros and near ties.
* Compare the real tied head, one down and an unselected up matrix
  with native. Require actual split launches only for selected
  single rows. Require original multirow output and launch counts.
* Compare dense and default-cache generation with and without
  device readback. Check stop IDs and the complete prompt path.
  Trace, sampling and ambiguous softmax decisions must still
  retrieve the original logits. Require zero bytes left on teardown.
* Reuse the Phase C dense historical short fixture with 65 input
  IDs, capacity 1,024 and 512 outputs. Check all logit bits and
  valid K/V through position 576 against the archived native digests.
  This is a correctness oracle. Its explicit no-BOS prompt and row
  callbacks are separate from the normal CLI and HTTP workloads.
* Stop on any unexplained output, state, allocation or ownership
  failure. Retain failed attempts. Correct implementation faults
  before establishing a new clean cohort.

## Measurements and decisions

Use the November short raw prompt and current 66 IDs, 512 greedy
outputs, seed zero and stop IDs 151643 and 151645. Use the existing
Phase B CLI, streaming companion and buffered HTTP protocol. The
primary workload is the ordinary single-client buffered server on
the default cache, cuBLAS enabled. Keep batching, graph replay and
extended attention disabled. The CLI includes load. The server uses
model capacity. Verify IDs, output and stopping before collecting
each paired series. Streaming uses its own sampler, so token-only
readback cannot be credited there.

Record the original upload, extra planes, largest temporary host
planes, model load, hash and pack times, peak host RSS, client wall,
server health, prefill and decode timing. Report sampled GPU memory
including server and KV. Use the full gate/up, SwiGLU, down sequence
with both stream dependencies as a separate FFN diagnostic. Report
CUDA event spans, CPU submission and wall times independently.
The operator study cannot authorize runtime promotion.

Warm each arm and run five alternating complete request pairs.
Use the November paired reader with 10,000 seed-zero bootstrap
draws. Require at least 5% throughput gain, greater than twice
the larger MAD/median and a strictly positive lower 95% paired
bound. Extend once to ten for variation above 5%. Run a separate
twenty-pair confirmation for gains within one percentage point
of the threshold or a passing point estimate with an interval
crossing zero. Preserve both populations. Apply the same gate
to any claimed incremental gain. Correct, stable results below
threshold fail. Missing or unstable controls are inconclusive.

If both prepared families qualify together, require evidence for
the extra cost against any cheaper passing subset. Compare the
token option with native and its prepared counterpart with both.
Do not promote a more expensive variant on indistinguishable
throughput. No default change. A successful arm still requires
cumulative regression qualification before publication.

### Trial schedule

1. Compare native with down, head and both on the explicit 65-ID
   dense oracle. Repeat the combined trace without cuBLAS. Then
   use the two-build native and combined generation test to check
   the token option on ordinary prompts.
2. On one down-prepared resident model compare layer zero gate/up
   through down, plus its separate down operation, and on a
   head-prepared model compare vocabulary projections. Feed fixed
   finite, nonconstant values. Toggle only the model-local lookup
   between runs. Keep device buffers resident for both arms.
   Compare every output bit, then use two warmups per arm and
   five alternating pairs of 32 calls per sample. Extend to ten
   pairs if event or wall variation exceeds 5%. These controls
   carry no production performance gate.
3. Run the preceding binary against native-off. For independently
   evaluated serving pairs compare native-off with down, head,
   both and token. Compare both against both + token. Compare
   any proposed combined winner directly with the best qualifying
   cheaper arm before promotion. If no cheaper arm passes, require
   the combined nominee to beat native directly. Use matched
   server policies within every pair. Charge launch-to-health and
   one-shot CLI separately from resident HTTP. Require identical
   stop and token IDs. No operator or isolated setting substitutes
   for a missing serving comparison.

The [incremental protocol](incremental.md) fixes the smaller combined
control. See [results](results.md) and [correctness](correctness.md)
for the completed decisions, scope and reproduction.
