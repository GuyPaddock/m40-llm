#!/usr/bin/env bash
# Preserve measured records, command manifests and rejected attempts.
set -euo pipefail
dest=$(realpath "${2:?verification evidence destination}")
cd "${1:?integration-1211/f source directory}"
test ! -e "$dest/evidence.tar.gz"
for run in rollback-01 gate-up-four-02 direct-02 down-four-01 target-parity-01 operator-02 target-screen-01; do
    test -s "$run/after" || test -s "$run/processes.csv"
    test -s "$run/1.log"
    rg -q 'test result: ok.' "$run/1.log"
done
test -s target-screen-01/owners.tsv
test -s target-screen-01/replay.json
test -s target-parity-01/replay.json
{
    find . -maxdepth 1 -type f \( -name '*.sh' -o -name '*.py' -o -name '*.build' -o -name '*.clippy' \)
    find parity-binaries -maxdepth 1 -type f \( -name SHA256SUMS -o -name REVISION \)
    find serial-01 rollback-01 gate-up-four-02 direct-01 direct-02 down-four-01 \
        operator-02 target-parity-01 target-screen-01 -type f
    for cohort in target-extension-* target-confirmation-* task-*; do
        if [[ -d "$cohort" ]]; then find "$cohort" -type f; fi
    done
} | LC_ALL=C sort -u | tar --no-recursion -cf - -T - | gzip -n > "$dest/evidence.tar.gz"
tar -dzf "$dest/evidence.tar.gz"
(cd "$dest" && sha256sum evidence.tar.gz > evidence.sha256)
