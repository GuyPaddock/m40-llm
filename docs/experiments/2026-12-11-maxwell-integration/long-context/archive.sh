#!/usr/bin/env bash
set -euo pipefail
dest=$(realpath "${2:?integration report directory}")
cd "${1:?C raw workspace directory}"
test ! -e "$dest/evidence.tar.gz"
(
    find integration-01 combined gemma retrieval-16 retrieval-32 tiny-default tiny-dense tiny-dense-repeat qwen-default qwen-dense -type f ! -name '*.bin'
    printf '%s\n' cumulative-* matrix.log gemma.log tiny-*.log qwen-*.log retrieval-*csv retrieval*.sh \
        long-01/pair-0-1/{record,signature}.json oracle-01/signature.json remote-ea2713f.txt tiny-repeat.sh tiny-repeat.md head64-*.sass
) | LC_ALL=C sort -u | tar --no-recursion -cf - -T - | gzip -n > "$dest/evidence.tar.gz"
tar -dzf "$dest/evidence.tar.gz"
(cd "$dest" && sha256sum evidence.tar.gz > evidence.sha256)
