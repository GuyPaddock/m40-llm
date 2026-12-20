# Phase H · Dense buffered HTTP prefill fairness

## Frozen comparison

Start from the qualified [Phase E runtime](https://github.com/GuyPaddock/m40-llm/tree/097792435090291038d47c31b7f64dac12ca15d2).
During a mixed scheduler tick, can one pending prompt advance by at
most 16 positions before servicing ready decodes? Compare the existing
scheduler and the fixed 16-position policy on the same binary.
Test this independently of the Phase F admission decision.

Reproduce the baseline stall on F16 head64 first. Use the existing
TinyLlama F16 checkpoint with SHA-256
`76bd2d476450b35a43d294470b091e21d81624a4f3d70d2542c07bd8fbefad93`.
Use the November short browser request and the first half of the
medium prompt's whitespace-delimited words on this 2,048-position
model. Freeze the resulting prompt bytes and token IDs before
timing. Run one, two and four short buffered requests and one
staggered mixed pair. Require observed overlap and a largest
short-client sample gap during medium prefill exceeding both
500 ms and five times the short client's median gap. If head64
lacks a representative stall, document it and inspect head128
admission independently.

Validate scheduling and deterministic outputs on the original Qwen
Q8_0 checkpoint with SHA-256
`4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d`.
Use the unmodified November short and medium prompt strings and
generation options with budgets of 128 and 32. Record actual HTTP
tokenization and the supported cache capacity. Use identical
capacities, output budgets and model flags within each comparison.
Retain native attention and the currently qualified scheduler's
fallback on unsupported batched geometry. Avoid extra projection
planes. Use the standard dense buffered routing with four sequence
slots and independent tests for the existing compressed and streaming
routes.

## State and compatibility gates

Adapt the 16-position change at
`092dcc4b5cccdb6afe5f525f26e9a0303dd8f7d0` and check the
[November qualification](https://github.com/GuyPaddock/m40-llm/tree/8133884f04fb5024a3223281a8a0220debe0680d/docs/experiments/2026-11-21-prefill-fairness).
Retain absolute session cursors and the position and order of every
accepted sample. A partial prompt cannot join whole-prefix packed
prefill. It can run to completion when no decode is ready. Require
one-token, exact and uneven chunks, a second arriving request,
multiple ready decodes, cancellation and reuse of retired sequence
slots. Verify valid FP16 KV and output samples before any performance
claim, with cuBLAS enabled and disabled.

Reuse request-owned sample clocks and the checked same-host client
clock in the November report. Adapt the minimum necessary diagnostic
fields from `d73f2144529d3850e57a056c579fd44e4f99db60`,
`3f8db897772204da4f9a36331dfac26255e083df` and
`29d1c32625b6d9bcd0716d3a38fe54ed2326ea41`. Keep diagnostics
off in the ordinary response. Keep the chunking control off by
default. Match observed samples and stops in the diagnostic runs.
Compare output text, counts, stop reasons and request completion in
timing-off companions with sample clocks disabled.

## Timing and decision

Use the common M40 lock and the reproducibility checks in
[the integration protocol](../README.md). Keep the same warm
request and the calibration delay in both arms. Run five fresh,
alternating mixed pairs with tracing on and five with tracing off.
Retain one-, two- and four-client controls. Log actual arrival
during decode, per-request TTFT and median, P95 and maximum
inter-token gaps. Measure buffered wall time, aggregate throughput,
group makespan, fairness and NVML process peak. Measure the
additional median token gap and any change in medium TTFT.

Require at least four valid pairs with at least an 80% improvement
in maximum short-client ITL. Require a positive paired 95%
bootstrap lower bound with 10,000 resamples and seed zero.
Require at most 5% median regression in medium TTFT and group
makespan, plus identical work and resident model/KV owners.
Unmatched work invalidates a comparison. Missing overlap in more
than one pair makes the group inconclusive. Stop on a state error.
Preserve every result under `integration-1211/h`.
