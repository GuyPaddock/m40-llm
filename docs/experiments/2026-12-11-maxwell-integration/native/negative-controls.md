# Native admission failure controls

## Main regressions

Use fc67a2f705208a8e0515852b39ab11763c081657 for every main control.
The extra files in these control archives are tests. Their Rust and
CUDA implementation directories match the detached control exactly.
Run the following in an isolated shell from the integration checkout
with the native environment and extracted evidence directory `evidence`.

```bash
set -euo pipefail
base=fc67a2f705208a8e0515852b39ab11763c081657
work=$(mktemp -d)
git archive "$base" | tar -x -C "$work"
git -C "$work" apply "$evidence/b/main-host.patch"
cp "$evidence/b/allocator-main/tests/cuda_allocation_errors.rs" "$work/tests/"
cd "$work"
cargo test --locked --no-default-features --test map_standard_layer reject_ || true
cargo test --locked --no-default-features --test e2e_decode_tokens_cpu || true
cargo clippy --locked --features server --all-targets -- -D warnings || true
```

These are deliberate negative controls. Check for the specific failures
below. A different error, especially a build failure, is inconclusive.
For hardware reproduction use the same base archive at
`$RAW/b/allocator-main`, the shared lock and the script
`b/control-allocator.sh`. That script expects a release test build log
at `b/allocator-main.build` from `M40LLM_ENABLE_NVCC=1 M40LLM_ENABLE_CUBLAS=1
cargo test --release --locked --features cuda,server --no-run --test
cuda_allocation_errors`, the base object ID in `b/allocator-main.sha` and
a clean detached control. Preserve the original logs separately.

| Evidence under `b/` | Main behavior | Integration action |
| --- | --- | --- |
| main-guards.log | Accepted a rank-three Q projection and gate width 63 with up width 64 | Check every matrix rank and equal widths |
| main-heads.log | Returned logits for a dedicated F32 head, lost the hidden vector for vocabulary-first tied embeddings | Propagate errors even when a tied alternative exists and read CPU memory directly |
| orientation-base.log | Identity model with width 96 and vocabulary 128 generated IDs 22 and 94 instead of 65 twice | Use model width for both embedding orientations |
| main-server.log | Strict host server Clippy rejected an unconditional CUDA import and two indexing loops | Port the corresponding changes from 56ed5b4 and 66b8a14 |
| allocator-main.log | Tracked 16 bytes after the final context owner dropped | Port 81948df and cover successive contexts |
| allocator-main.log | Failed allocation preserved live buffers and subsequent use | Keep 0750d8589c14f27d488496e5630287111d2d51ca out. The main device property query does not acquire the same lock |

The two initial host reports predate the additional orientation test.
The combined patch runs all five reproductions. The main control's
failed server Clippy includes the generation loop fixed in Phase A.
Source review of Phase 4 at 48c63332462e009964e891be1cabaf139e3b50f8
showed the same layer shape and host output issues. No corresponding
general guard appeared in the historical mapping or logits changes.
See the [ledger](../ledger.md) for the exact ports and new fixes.

## Research branch review

The December 17 local snapshot in `b/research-refs.tsv` covers the 13
October and 26 November branches plus Phase 4. Their cached origin
references agree with the local research tips. This snapshot makes no
claim about a subsequent update on GitHub. To reproduce the history
search from the extracted archive, use the recorded object IDs from
the repository containing the research history.

```bash
cut -f2 "$evidence/b/research-refs.tsv" | sort -u |
    git log --stdin --format='%H %s' \
        ^fc67a2f705208a8e0515852b39ab11763c081657 \
        ^48c63332462e009964e891be1cabaf139e3b50f8 -- \
        src/infer/embeddings.rs src/infer/logits.rs src/infer/mapping.rs \
        src/generate.rs src/server.rs src/cuda.rs src/decode_session.rs
```

The search isolates branch-specific commits. The shared Phase 4 history
needs separate review since it contains the reusable fixes. See
`b/research-path-history.log` and the [ledger](../ledger.md).

* **Ported.** The last-owner accounting fix in
  81948df80ceb9a66beea6a5d7feaa52fc52f1f1e matches the failing main
  control. The CUDA-only import and iterator changes in 56ed5b4 and
  66b8a14 apply to host server warnings. The first fix affects lifetime
  accounting, the other two affect build compatibility.
* **New local fixes.** The research-only changes to `src/server.rs`
  trace batch widths (18b76c3) and chunk prefill (092dcc4). Neither
  changes token row selection. The search found no research-only
  changes to the three listed inference modules or `src/generate.rs`.
  In Phase 4, `mapping.rs` lines 241–251 and 297–321 accept leading
  extents without a rank guard and derive the hidden width from up
  alone. In `logits.rs` lines 438 and 572 the fallible mapping and
  device readback still allow the two host failures. Both
  `generate.rs` line 877 and `server.rs` line 1423 compute the stride
  from the second dimension alone. Keep 1bd3872, 8225f24, 46f8af7 and
  725be5f with their main reproductions.
* **Conditional dependency for Phase D.** The producer-stream fix
  d21172654ad2c3eb256b8535a2a509630c9623b0 matters if selectable
  projection streams return. Native `logits_from_hidden_into` waits
  for decode on prefill and synchronizes prefill before readback.
  A future device argmax must consume logits from the actual producer.
  If the port adds stream selection, adapt `tests/q8_logits_stream.rs`
  from that commit. Cover native and prepared heads with both schedules,
  unrelated F16 flags, CPU-reference logits, enqueue counts and cleanup.
  No native failure has been demonstrated for this case.

## Failed first Qwen run

The original staged canary at eb2f99f109b942bffd470a0e3860a8e88660191a
ran with cuBLAS on. It answered 4 and repeated its logits and sampled
IDs in both modes. It then **failed** the cleanup assertion. The tracked
byte count exceeded its starting value by 3,279,519,744, exactly the
uploaded model size. In `qwen1/processes.csv` the same PID fell from
3,325 MiB to 102 MiB before exit. A separate minimal reproducer on main
isolated stale accounting. The original drop code freed the pointer but
never removed its bytes from the global count. Do not describe the fix
as a physical memory saving.

After ff6af7acd3a3a448c2985709d9e76d654d9aead5 the isolated lifetime
test passed with both cuBLAS settings. The unchanged canary passed both
builds in `qwen2/`. Compare the two `sources.patch` files byte for byte.
The failure stopped the original canary before the no-cuBLAS run.
The reported device counter covers tracked allocations. KV payload and
sidecar allocations use separate accounting. Process residency is sampled
independently by the serving harness.
