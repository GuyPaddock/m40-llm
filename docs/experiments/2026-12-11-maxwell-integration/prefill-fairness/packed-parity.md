# Packed prefill softmax correctness

The opt-in dense head64 packed route produced different first tokens
for identical TinyLlama F16 prompts in the same scheduler batch.
The ordinary sequential prefill controls agreed. The behavior
reproduced on both pinned main
`fc67a2f705208a8e0515852b39ab11763c081657` and the December baseline
`9fc03d1a848027b2520961eba4eb421d5aa30420`. All 13 sequential samples
per build used ID 12027. Each packed cohort had three confirmed
four-client launches with divergent IDs inside its batches.

## Cause and correction

The variable-length attention block broadcasts the softmax maximum
through `reduce[0]`. Warps read that value before forming private
denominator contributions. Without a barrier at the read-to-reuse
boundary, thread zero can overwrite the shared slot while a
different warp still needs the maximum. Add a block barrier after
the read and before any denominator contribution can reuse the
buffer. This leaves offsets, launch configuration and the requested
arithmetic intact.

The review of 41 dated research and integration-history references
found two historical variants of this kernel and the same gap in
both. The earlier Q8 history repair at
`490d06d1cf35265c37a6c27caeddb07ad7107545` used the same
synchronization principle in a different kernel. The Qwen
prefix-reuse fix at `2ca0de1` addresses a separate input-buffer
hazard. Neither prior change repaired the packed handoff.

## Regression test

The new test packs two identical 93-position prompts. It compares
repeated GPU outputs against a CPU reference and requires identical
bits across the prompts. It checks both supported head widths. An
ordered readback confirms the uploaded inputs before dispatch. The
unfixed December kernel failed on the first width-64 iteration,
returning roughly −2.92 × 10¹³ where the CPU reference was −4.355.
The two pre-existing small tests still passed on that build.

The corrected CUDA kernel passed all three varlen tests with both
cuBLAS enabled and disabled on sm_52. The additional head64 HTTP
probe uses the same prompt, one generated token and three repeated
four-client groups. This measures actual buffered scheduling behavior
without confounding the first sample with later decode.

All twelve packed first samples after the repair used token ID 12027,
matching the sequential control. The three packed groups were each
confirmed by the runtime dispatch log. This result concerns the
first sample of the pinned prompt. It establishes the correction for
the observed divergence, with no general throughput claim.

## Earlier evidence affected by the race

The original December head64 four-client control gave first IDs
`29901, 29958, 29901, 29958` for four identical prompts. The two-client
control gave `13943, 6149`. Preserve these records as evidence of the
fault and use the repaired probe for first-token parity. The separate
mixed control still records a 60.532-second short-client gap during
medium prefill. Its staggered requests reached prefill on different
ticks, while the failing simultaneous controls could enter one packed
batch. See `integration-1211/h/head64-baseline-01` and the repeated
dispatch-confirmed reproductions in the archive below.

The affected CUDA launch is reachable from batched server prefill and
the optional single-sequence packed-prefix and packed-then-compress
generation paths. In the retained Phase A–F serving measurements, all
306 CLI and buffered HTTP trace logs inspected report ordinary
full-layer forward. The serving harness clears the flags for those
packed routes. The Phase E Q8 packed-weight study changed projection
weight reads in the forward path and ran with ordinary prefill. Its
recorded throughput comparison remains applicable to that dispatch.
`integration-1211/h/packed-scope-audit-01.json` lists the inspected
traces and the first samples recovered from the control responses.

The old small varlen and packed-prefix correctness fixtures passed on
their inputs, including during the earlier cumulative matrices. Treat
those passes as coverage of the exercised shapes. The new repeated
93-position reference case exposed a race they missed. The final CUDA
matrix reruns the original fixtures alongside the new regression.

The historical November head128 server allowed packed prefill in its
simultaneous controls. All four first IDs per arm were `39814`, but
the logs did not record whether each control took the packed route.
Preserve the November timing and output records as historical evidence
from that binary. Use the corrected December cohort for a new
integration decision. In December the server's batched prefill
admission requires head64, and the corrected head128 study runs both
timing arms from the same repaired source.

## Provenance and replay

The kernel and test change is
`875f06417555d0c6d578ab5f58013474f007ac65`. The
[archive](packed-parity-evidence.tar.gz) retains the actual before
failure, both successful test runs, both original HTTP controls,
the fixed HTTP probe and the historical kernel signatures. Each
run records the model or generated fixtures, CUDA configuration,
device and program identity. As the standalone tests finish
quickly, rely on the shared lock and idle pre/post checks for runs
that fall between process sampling intervals.
