# Prepared Q8 correctness evidence

All paths below start at `integration-1211/d/`. The [protocol](README.md)
describes the controls. The following checks ran during development.
Each CUDA directory contains both release build logs, source patches
relative to the recorded Git revision, device and compute process
samples and resource output. Compare source patches with the commits
in the ledger. The 0 and 1 suffixes denote the cuBLAS switch. These
are correctness fixtures, outside the timing population.

| Check | Result | Reproduction and scope |
| --- | --- | --- |
| Source identity and packing | PASS | `packing.log` three host tests. Preserve raw FP16 bits and 32 signed codes per block. Reject short extents, invalid strides and misalignment. |
| Device ownership | PASS | `owner/` four tests per build. Read both planes back, reject a distinct context on the same GPU, force a failure on the second allocation and check final totals. |
| Admission | PASS | `admission-final-host.log` five tests and `admission-02/` seven per GPU build. Underfunding each selection by one MiB entered no upload callback. Reject aliases and altered pointers. After the second tensor failed, tracked bytes returned to the original model. |
| Accumulation | PASS for complete blocks, FAIL for historical grouping | `projection/` one isolated test per build. Both launch sizes, negative control, guard words and exact FP32 bits. |
| Projection dispatch | PASS | `dispatch/` compared every output at one, two and four rows on layer zero down, unselected up and the complete tied head. Synchronous and asynchronous launches were counted separately. A stale stride was rejected. |
| Device top-one | PASS for guarded variant | `greedy-02/` one test per build. Stable low-index ties, vocabulary-sized stop ID, near ties and nonfinite fallbacks. |
| End-to-end stop | PASS | `generate/` one test per build. Both families active. Dense and compressed Qwen output IDs 19 and 151645 after 20 prompt tokens. Traced and temperature-sampled calls launched no device argmax. |

The first CUDA admission build exposed a test closure borrow error
(`admission-1.clippy`). Its corrected callback accepts a separate
model borrow per invocation. The first argmax build exposed an unused
private entry point (`greedy-1.clippy`). The caller and primitive now
form one change. Both corrections retained warnings as errors.

## Numerical boundaries

December assigns an entire 32-product block to one thread. Four
independent output accumulators can share the input without changing
that order. Splitting the same block across four threads changes it.
At K=2,048 and 11,008, use +1 codes, scale one and nonzero input
values 2,048, −2,048 and 2⁻¹³ at indices 0, 8 and 16. A second
output uses only index 32 and yields 2⁻¹⁴. On both M40 builds native
and prepared outputs were [2⁻¹³, 2⁻¹⁴]. The historical grouping
produced [0, 2⁻¹⁴], reversing the choice. Retain that diagnostic only
in research. The 32-product kernel used 55 registers, zero static
shared bytes and zero local bytes according to cuobjdump. Dynamic
shared storage is 2,048 bytes with 128 threads and 4,096 with 256.

The host top-one sampler sorts the rounded probabilities stably.
With logits [0, 10⁻⁹], it chooses index zero. A direct maximum chooses
index one. The device kernel returns the low-index maximum for exact
ties, asks for the full vector on nonfinite input or an earlier
candidate within 10⁻⁵, and otherwise transfers one u32. This applies
only to the default unit temperature with top_k=1, no top_p and no
logit traces or logging. Prefill always retains its original policy
and sampler. In the stop fixture one eligible decode invocation reduced
total tracked D2H from 12,808,320 to 12,200,580 bytes, exactly the
difference between a 151,936-float vector and a four-byte word.

## Allocation boundaries

Two simultaneously resident models reached 7,516 MiB on the device
during `admission-02/`. Both original uploads were 3,279,519,744 bytes.
The 36 down projections plus one tied head owned 1,192,935,424 extra
bytes. Dropping the native model released its original upload. Dropping
the prepared model released its extra planes even with a live context
clone. Dropping that clone released the remaining upload. The tracked
total and final GPU sample returned to zero. This two-model check
does not estimate the serving footprint.

The research cache adds a CUDA-only field to public LoadedModel. External
struct literals require `q8_execution: Default::default()`. The GGUF
constructor is unchanged. The optional direct ring dependency uses
the version already locked. The off path does no model hashing or
packing. Explicit preparation requires a real sm_52 upload and fails
on unsupported selections or inadequate budgets. Original weights
remain live so multirow and unselected dispatch can use them.

## Full short oracle

**PASS** at 053cc22d10fc0c31f366760a0ed20974bb37423c. This is a
state test with a separate prefill policy from normal serving.
Reproduce with `bash "$q8/parity.sh" "$RAW/d/new-parity"`.
In `parity-01/` all five signatures agreed on the 512 generated
tokens, text, 512 full logit vectors and all 576 valid K/V positions
for 36 layers. The two digests matched the predecessor exactly.

| Arm | cuBLAS | Split launches including eight warm positions | Peak process MiB | Setup s | Hash s | Pack s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 1 | 0 | 3,275 | 0 | 0 | 0 |
| Down | 1 | 21,024 | 4,098 | 9.948 | 9.658 | 0.194 |
| Head | 1 | 584 | 3,590 | 9.658 | 9.365 | 0.228 |
| Both | 1 | 21,608 | 4,414 | 10.083 | 9.524 | 0.399 |
| Both | 0 | 21,608 | 4,406 | 9.689 | 9.142 | 0.394 |

All four additional generation fixtures at this revision passed,
covering both native and prepared heads with cuBLAS on and off.
The identity digest dominates load cost. These are single startup
observations. Use the separate HTTP study for launch-to-health
variation. Do not extrapolate this prompt or short cache state
to long-context or approximate model quality.
