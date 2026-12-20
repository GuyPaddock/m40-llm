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
