#!/usr/bin/env bash
# Preserve controls, target checks, cumulative runs and all attempts.
set -euo pipefail
dest=$(realpath "${2:?native report directory}")
cd "${1:?raw workspace}"
cmp b/qwen1/sources.patch b/qwen2/sources.patch
test -s b/combined.audit
test -s b/allocator-main/tests/cuda_allocation_errors.rs
(
    find b -maxdepth 1 -type f \( -name '*.log' -o -name '*.audit' -o -name '*.sha' -o -name '*.csv' -o -name '*.build' -o -name '*-companions.json' \)
    printf '%s\n' b/allocator-main/tests/cuda_allocation_errors.rs b/main-host.patch b/research-refs.tsv \
        b/checkpoints/2026-12-17.sha256 b/resume-02.sh \
        b/control-allocator.sh b/retrieval.sh b/retrieval-control.sh b/target-build.sh b/target-run.sh b/qualification.sh
    find b/combined* b/retrieval-* b/{weight,native,heads,embeddings}1 b/layer2 b/qwen[12] b/regression-* b/short-* \
        -type f ! -name '*.bin'
) | LC_ALL=C sort -u | tar --no-recursion -cf - -T - | gzip -n > "$dest/evidence.tar.gz"
tar -dzf "$dest/evidence.tar.gz"
(cd "$dest" && sha256sum evidence.tar.gz > evidence.sha256)
