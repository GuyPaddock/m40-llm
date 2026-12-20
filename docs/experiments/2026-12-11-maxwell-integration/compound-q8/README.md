# Phase E · Joint Q8 FFN and packed attention projections

## Questions and bounds

Start from [the qualified Phase D tree](https://github.com/GuyPaddock/m40-llm/tree/c9426a0d8d904dc1a2f57d636521f5145ae4576a).
The strongest short-request control uses prepared down weights and
guarded token readback. Keep both settings fixed for serving.
All new execution remains off by default.

1. Does a single gate/up and SwiGLU kernel with joint scale and code
   storage beat that control on complete Qwen requests?
2. Does removing redundant split gate/up owners save at least 10% of
   actual process peak with at most 3% extra request time inside the
   compound engine? Hold the kernel and all arithmetic fixed.
3. Do packed reads of native GGUF QKV and attention output weights
   improve complete requests without new persistent weight storage?
   Test this independently of the FFN result.

Use the original paired FP16 scale records and interleaved four-byte
gate/up words from 8881763d1599d51f8c8228d4a36f3a4333379649.
Adapt the 128-thread shared scales from
c6294717e423057cec566cd7951fb0031e12d18e and
38e14a0af061fda3b32a6dd3e9e5cbc33f7789f1. Preserve December's
32-product order per lane, halving reduction and direct SiLU division.
The historical four-product grouping and reciprocal multiply are
incompatible with that contract. Check the cancellation case before
running real layers. Do not search alternative lane assignments.

Bind matched source pairs at load using the checked model-local
cache. Adapt e5a06accf0f29a582938c8d8982dcff4764d4a35 and
c3a512205fa508cbfd72b28dd9be374f1cb22487. Use the two ownership
policies from e83e1722610b27e3d36eb6e855d7409baea83e29 and
a37cedc87607497a17b2e05919952ee7c21cd9d2. Charge all copies against
one checked budget. Keep original GGUF storage for native fallback.
Use packed 16-bit loads on complete Q8 blocks from
8b7b20c4ae0e9840a9a67a139e66865a0e7a16a7 and
c264c894b486941ae59b6943c67cedb2182a4778. Preserve the original bias
and stream dependencies. No FP16 or KV format changes.

## Fixed arms

Use M40LLM_Q8_EXECUTION_WEIGHTS=split and
M40LLM_Q8_EXECUTION_FAMILIES=down. The limits below count extra
plane bytes, independent of original weights, scratch and KV.
M40LLM_Q8_FFN_KERNEL defaults to native. The explicit selector is
joint-shared-scales-128. Set M40LLM_Q8_FFN_OWNERSHIP to the policy
shown only for that selector. M40LLM_Q8_ATTN_PROJECTIONS defaults
to native. The packed arm selects packed-blocks to distinguish it
from the old eight-product packed-warp-256 path.

| Arm | FFN ownership | Attention | Extra bytes | MiB budget |
| --- | --- | --- | ---: | ---: |
| D | native | native | 862322688 | 823 |
| Joint | joint-only | native | 2586968064 | 2468 |
| Retained | retain-split | native | 4311613440 | 4112 |
| Packed | native | packed | 862322688 | 823 |
| Combined | joint-only | packed | 2586968064 | 2468 |

Bound experimental dispatch to the Qwen2.5-3B Q8_0 dimensions
on sm_52. Use one row, D=2048, hidden=11008, 36 layers and
16/2 head128 GQA. Leave batched and graph implementations unchanged.
Test unsupported inputs and never count native fallback as a launch.

## Gates and stopping rules

Use the [Phase D protocol](../prepared-q8/README.md) and corrected
[baseline](../prepared-q8/results.md) including serial lock, release
builds, metadata, model hashes and process attribution. Preserve all
attempts under integration-1211/e. Check host round trips, scale
bits, guarded views, both pair identities, underfunded and failed
uploads, actual allocation counters and final teardown. Require all
36 real pairs, exact gate, up and SwiGLU bits, QKV before and after
bias, output projection and valid FP16 KV. Check with and without
cuBLAS. Use the dense 65-ID oracle with token readback disabled.
Require all 512 full-logit rows, IDs, text, final 576 valid KV
positions and expected launches including eight warm tokens.
Do not time any failing arm. Preserve failures before remediation.

Use the default compressed 66-ID raw request and 512 outputs with
seed zero, top-k one and M40LLM_CUDA_GREEDY_ARGMAX=1. Compare D
against Joint and Packed separately, then Retained against Joint
for ownership only. If both optimizations qualify independently,
compare Combined to the stronger single arm before combining them.
Collect CLI and streamed companions, buffered wall times, startup,
host RSS, kernel resources, GPU process peak and tracked owner
counts. Keep the 32,768-position server capacity.

Require matching work, IDs, stops and bytes. Use five warmed
alternating pairs, one extension to ten if relative MAD exceeds 5%
and 10,000 seed-zero paired bootstrap draws. For speed require at
least 5% throughput gain above twice the larger relative MAD with
a positive lower 95% bound. Confirm with twenty fresh pairs within
one point of threshold or when a gain above it crosses zero in the
interval. For ownership compare process peaks and median wall time
under the separate limits above, confirming similarly near a limit.
Report unresolved noise or missing controls as INCONCLUSIVE.
A saving against Retained cannot qualify Joint against D. Finish
each unsuccessful hypothesis without tuning. Preserve necessary
verifier-only components on research pending their separate gate.
