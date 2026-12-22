#!/usr/bin/env bash
# Package executed traces and scripts from the raw workspace, excluding binaries.
set -euo pipefail
dest=$(realpath "${2:?foundation report directory}")
cd "${1:?integration-1211 raw workspace}"
test -s a/serving-01/after
test -s a/health-01/complete.txt
for cohort in tiny-default tiny-dense; do
    test -s "a/serving-01/$cohort/replay.json"
    test -s "a/$cohort-companions.json"
done
(
    find . -maxdepth 1 -type f \( -name '*.sh' -o -name '*.log' -o -name '*.csv' \)
    find a -maxdepth 1 -type f \( -name '*.log' -o -name '*.gpu' -o -name '*.build' -o -name '*.audit' -o -name '*.sha256' -o -name '*-companions.json' \)
    find a/combined a/matrix a/serving-01 a/health-01 -type f ! -name '*.bin'
) | LC_ALL=C sort | tar --no-recursion -cf - -T - | gzip -n > "$dest/evidence.tar.gz"
tar -dzf "$dest/evidence.tar.gz"
(cd "$dest" && sha256sum evidence.tar.gz > evidence.sha256)
