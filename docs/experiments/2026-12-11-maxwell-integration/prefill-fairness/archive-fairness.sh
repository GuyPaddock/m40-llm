#!/usr/bin/env bash
# Run after observing the comparison process exit. Retain failed attempts too.
set -euo pipefail
source_dir=$(realpath -e "${1:?integration-1211/h directory}")
dest=$(realpath -e "${2:?evidence destination directory}")
comparison=${3:?comparison directory name}
[[ "$comparison" =~ ^compare-[0-9]+$ ]]
cd "$source_dir"

# This receipt is written from the command session's terminal result.
# It contains the session ID, exit code and the observed exit time.
receipt="$comparison/terminal.json"
jq -e '(.session_id | type == "number") and (.exit_code | type == "number")
    and (.observed_at | type == "string")' "$receipt" >/dev/null
if [[ $(jq -r .exit_code "$receipt") == 0 ]]; then
    test -s "$comparison/complete.txt"
    test -s "$comparison/summary.json"
    test -s "$comparison/replay.json"
fi
for evidence in lifecycle-01/cublas-{0,1}.pass head{64,128}-baseline-01/baseline.json; do
    test -s "$evidence"
done
test ! -e "$dest/fairness-evidence.tar.gz"
test ! -e "$dest/fairness-evidence.sha256"

archive=$(mktemp "$dest/.fairness-evidence.XXXXXX")
trap 'rm -f "$archive"' EXIT
{
    find head64-baseline-01 head128-baseline-01 lifecycle-01 "$comparison" -type f
    find baseline-build-01 candidate-build-01 -maxdepth 1 -type f \
        ! -name m40-llm ! -name 'server-tests*'
    printf '%s\n' archive-fairness.sh packed-scope-audit-01.json port-audit.txt
} | LC_ALL=C sort -u | tar --no-recursion -cf - -T - | gzip -n > "$archive"
tar -dzf "$archive"
mv "$archive" "$dest/fairness-evidence.tar.gz"
(cd "$dest" && sha256sum fairness-evidence.tar.gz > fairness-evidence.sha256)
