# KV initialization before first use

The first cumulative CUDA/server matrix on
`4958e8ca1f766ce87084a87bb85198702c287182` stopped on a scheduler
lifecycle comparison. The completed scheduler request had the expected
width-64 K/V values. The ordinary reference had completely zero K and V
at position zero. Positions 1–32 and the generated IDs agreed. Twenty
isolated runs of the same scheduler case passed, split equally between
the two batch-flag settings.

## Independent reproduction

The [first-append protocol](kv-initialization-protocol.md) isolated
cache creation and the first ordinary decode. The same regression used
verified input buffers, then submitted append and attention immediately
after allocating the cache. Both pinned `main`
`fc67a2f705208a8e0515852b39ab11763c081657` and the unmodified December
runtime failed all three launches on the M40. On `main`, first attention
read 0 instead of 1.5 twice at 8,192 positions. In the other `main`
launch and all three December launches, the first dense V changed after
append at 65,536 positions. These are synthetic allocation capacities.

Both revisions returned from their default-stream fills before the
cache was ready for consumption on nonblocking streams. Those fills
can complete after a decode writes the new state. NVIDIA specifies
asynchronous device fills and excludes nonblocking streams from
implicit default-stream synchronization.
[CUDA API synchronization](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/api-sync-behavior.html),
[CUDA stream behavior](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-runtime-api/stream-sync-behavior.html)

## Port and validation

`d81eec7a9244e21a70edce79f3b51059c13b2f6e` ports the KV initialization
portion of `cca45db1aeed6abc9a2c6e67084d16162fd0670e`. The common fill
list preserves the existing K/V, length, summary, optional backing and
representative sentinel values. It checks each fill and waits for the
default stream before returning the allocation. It releases partially
initialized storage on failure and records the setup wait separately.
The native weight upload correction already has independent coverage.

**PASS on the M40.** Each cuBLAS mode passed 96 first-append cases in
three fresh processes, covering both head widths and the supported
dense, compressed, Q8 and mixed FP16-K/Q4-V layouts. Each mode passed
all four scheduler lifecycle tests, including the width-64 failure
case and exact real-model Qwen state. The owner audit attributed 628
samples to the eight test processes and detected no overlap.

The test and build receipts are in the [archive](kv-initialization-evidence.tar.gz)
with its [checksum](kv-initialization-evidence.sha256). The raw work is
under `integration-1211/final/kv-initialization-01`. The archive also
keeps the initial failure and its process samples from `release-01`.

Run the first-append regression in a clean checkout with the common
device lock. The scheduler lifecycle suite additionally uses the pinned
Qwen checkpoint and prompt manifest from the fairness protocol.

```sh
source scripts/dev-env.sh
study=docs/experiments/2026-12-11-maxwell-integration
source "$study/foundation/device.sh"
for mode in 1 0; do
    M40LLM_ENABLE_CUBLAS=$mode cargo test --release --locked --features cuda,server \
        --test kv_cache_initialization -- --include-ignored --nocapture --test-threads=1
done
```
