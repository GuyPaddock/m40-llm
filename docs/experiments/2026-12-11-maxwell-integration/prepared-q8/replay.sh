#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
(cd "$here" && sha256sum -c evidence.sha256)
tar -xzf "$here/evidence.tar.gz" -C "$scratch"
bash "$here/audit.sh" "${1:?November consolidation checkout}" "$scratch"
