# Impact of the host upload race on prior evidence

**The original tie failure could not isolate the greedy reduction.**
The input was a pageable upload immediately followed by a read on
a nonblocking stream. The mixed suite at 19a4407 returned ID 3
instead of 511. An isolated pass did not establish readiness.

The [generic regression](../../../../tests/cuda_transfer_order.rs)
avoids all new Q8 kernels. It writes a changing ramp and immediately
reads it through a residual addition on decode and a copy on prefill.
The 151,936-element case reproduced stale zeros on decode in the
first iteration, with both cuBLAS builds. It failed on both the
unmodified main runtime at fc67a2f and the integration runtime at
19a4407. The harness stops at the first incorrect element. These
failures do not identify which bytes the earlier greedy kernel saw.

The [October fix](https://github.com/GuyPaddock/m40-llm/commit/ad217af2add49e09287b54a7e30464616faa65af)
waits for the default stream to finish the copy before returning.
The December [GGUF upload fix](https://github.com/GuyPaddock/m40-llm/commit/ec8149fb9225abbf292eb2afa61ff9b3b26c52f1)
only covered loading the original weights. Commit c543424 applies
the general fix and records the completion wait. Callers still own
prior reads and writes on other streams. No device-wide barrier was
added. Both builds passed the generic regression and all 49 library
tests after the fix.

## Source scope

[The inventory](uploads.tsv) pins the exact tips examined. To repeat
with those Git objects locally available, run from the repository root.

```bash
q8=docs/experiments/2026-12-11-maxwell-integration/prepared-q8
bash "$q8/uploads.sh" "$q8/uploads.tsv" | cmp - "$q8/uploads.tsv"
```

The source scan checks only the specific default-stream wait in
m40llm_memcpy_h2d. It cannot diagnose every transfer in a process,
prove a particular execution raced or certify older commits on a
branch. Historical measurements remain attached to their actual
binaries.

| Evidence | Exposure and decision |
| --- | --- |
| All nine October 30 and four October 31 branches | The helper already waits in all 13 inspected tips, including the Phase 4 base. No reason to reopen those studies for this issue. |
| November 21 | 21 of 26 inspected tips wait, including the verifier, copy, fairness, Q8 and KV research engines. The five exceptions below used a main-based tree. |
| November GGUF compatibility | Host layout checks, shape and overflow failures do not use device transfers. Retain those conclusions. |
| November KV scale port and both main graph controls | Upload-sensitive. Repeat the scale, graph and session tests in all corrected builds. Keep the original observation that the KV race was not reproduced on main. |
| November main baseline | Preserve host mapping and prompt IDs. Treat historical GPU runs as observations of that build. Use current serving controls for decisions. |
| December A–C | The earlier tree lacked the general wait. Sensitive paths include graph position uploads, KV fixtures and host-decoded Q8 embeddings. F16 device embeddings and original GGUF weights have different paths. Require fresh cumulative CUDA, model, CLI and HTTP results. |
| December prepared Q8 | The prepared planes and test inputs use this helper. Recheck device owners, every expected launch, full logits, valid KV, token IDs, sampling and serving. Keep the original research timings separate. |
| Rejected experiments | An uncertain prior timing cannot qualify a feature. No rejected variant gains a promotion or a new tuning sweep from this observation. |

## Additional controls after c543424

The completion wait can change latency even if all outputs match.
Use the corrected release binary from the fresh cumulative matrix.
Retain [the predeclared workload and decision rules](README.md).
In addition to the existing paired combined measurement, repeat the
two standalone comparisons on the corrected binary. Require the same
5% gate independently. Use the original incremental controls if the
individual and combined outcomes conflict. Stop on any correctness
failure. A missing timing or unmatched control remains inconclusive.

Repeat the [Phase C](../long-context/results.md) single candidate
completion check on the fixed tree with only extended attention on.
Require the existing 8,197 input IDs, 128 outputs, 3,600-second
resident deadline, exact transition and final state against the
archived scalar oracle. Compare a censored result only on its valid
prefix. Preserve any timeout. This is a deadline recheck with no
percentage claim and no parameter changes. Use the same serial
device lock for every run.

Use the frozen Phase C boundary harness in the sibling long-context
checkout. For the standalone controls, reuse the original paired
server harness and 66-ID current prompt. Run after the corrected
matrix, with the same environment and fresh output directories.

```bash
bash "$q8/recheck-uploads.sh" long
for step in tiny-default tiny-dense qwen-default qwen-dense qwen-enabled; do
    bash "$q8/qualify.sh" "$step" || exit 1
done
bash "$q8/recheck-uploads.sh" down
bash "$q8/recheck-uploads.sh" token
```
