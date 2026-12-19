#!/usr/bin/env bash
set -euo pipefail
dest=$(realpath "${2:?report directory}")
cd "${1:?raw phase D directory}"
test ! -e "$dest/evidence.tar.gz"
# Exclude development drafts, compiled executables and cumulative retests.
(
    find owner admission-02 projection dispatch greedy-02 generate serving-build \
        parity-01 diagnostics-01 predecessor http-{down,head,both,token,both-token,add-head,add-token,add-down,add-head-token} \
        -type f ! -name '*.bin'
    printf '%s\n' *.clippy *.build *.log lib-check.sh real-check.sh generation-check.sh native-order.md port-sources.tsv
) | LC_ALL=C sort -u | tar --no-recursion -cf - -T - | gzip -n > "$dest/evidence.tar.gz"
tar -dzf "$dest/evidence.tar.gz"
(cd "$dest" && sha256sum evidence.tar.gz > evidence.sha256)
