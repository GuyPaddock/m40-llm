#!/usr/bin/env bash
# Run after all C runs are complete. Never replace a previous archive.
set -euo pipefail
dest=$(realpath "${2:?report directory}")
cd "${1:?C raw directory}"
test ! -e "$dest/evidence.tar.gz"
test -s oracle-01/signature.json
(
    find baseline-0{1,2} reference-01 graph-01 paired-01 {short,long,medium,oracle}-01 -type f
    printf '%s\n' *.build *.clippy operator.jsonl
) | LC_ALL=C sort -u | tar --no-recursion -cf - -T - | gzip -n > "$dest/evidence.tar.gz"
tar -dzf "$dest/evidence.tar.gz"
(cd "$dest" && sha256sum evidence.tar.gz > evidence.sha256)
