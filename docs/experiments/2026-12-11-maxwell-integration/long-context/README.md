# Cumulative dense attention qualification

Use the [frozen long-context experiments](https://github.com/GuyPaddock/m40-llm/tree/ea2713f3a9f1850a5a5755c9d294707604d937c8/docs/experiments/2026-12-11-maxwell-integration/long-context).
The scalar reference and operator timings belong to that branch.
The integration port keeps the direct, graph and historical state
regressions. Enable only with `M40LLM_LONG_CONTEXT_ATTENTION=1`.
Require the integrated historical request to meet the same resident
one-hour limit with identical tokens, output, logits and valid KV.
A censored ordinary run still precludes a percentage gain.

For the cumulative matrix keep the policy disabled on regular
generation. Explicit kernel tests exercise both policies. Require
all four CUDA builds to reproduce the source study's exact short
row and KV hashes. Include the native model checks, host suite,
Gemma generation and limit rejection, both TinyLlama cache modes
and both Qwen cache modes. Compare the stable release from Phase B
against this build with the flag off. Require matching CLI and
server signatures and review any regression exceeding noise.
Keep the foundation alternating-pair and independent confirmation
rules. Do not change production defaults.

Run from the integration worktree with the November consolidation,
the frozen Phase A and B builds and the research worktree available.
Use a fresh workspace for reproduction so no prior evidence changes.
Run the targeted checks at b71ab2de7ec793354904edda8d6619a79791dbee
and the full matrix at the recorded build revision.

```bash
source scripts/dev-env.sh
export RAW="$PWD/../integration-1211" RUSTFLAGS=-Dwarnings CARGO_BUILD_JOBS=12
dir=docs/experiments/2026-12-11-maxwell-integration/long-context
runner=../maxwell-long-context/$dir/boundary.sh
run="$RAW/c/integration-01"
mkdir "$run"
TEST_NAME=extended_head128_matches_scalar_and_reference bash "$runner" "$run/exact"
TEST_NAME=test_graph_extended_attention_dispatch bash "$runner" "$run/graph"
M40LLM_LONG_CONTEXT_ATTENTION=1 M40LLM_RESEARCH_CASE=long TEST_NAME=qwen_dense_request bash "$runner" "$run/long" 1
for step in build matrix gemma tiny-default tiny-dense qwen-default qwen-dense
do
    bash "$dir/qualify.sh" "$step" || exit 1
done
```
