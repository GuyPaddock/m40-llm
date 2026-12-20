#!/usr/bin/env bash
set -euo pipefail
dest=$(realpath "${2:?integration report directory}")
cd "${1:?Phase D cumulative workspace}"
test ! -e "$dest/evidence.tar.gz"
find . -type f ! -name '*.bin' -printf '%P\n' | LC_ALL=C sort |
    tar --no-recursion -cf - -T - | gzip -n > "$dest/evidence.tar.gz"
tar -dzf "$dest/evidence.tar.gz"
(cd "$dest" && sha256sum evidence.tar.gz > evidence.sha256)
