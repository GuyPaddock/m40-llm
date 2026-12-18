#!/usr/bin/env bash
# Offline only. Use the same November estimator and replay tools as collection.
set -euo pipefail
export TZ=America/New_York LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
foundation="$here/../foundation"
tools=$(realpath "${1:?November consolidation checkout}")
stats="$tools/target/release/examples/research_http_pairs"
serving="$tools/docs/experiments/2026-11-21-serving-baseline"
test "$(git -C "$tools" rev-parse HEAD)" = 412eb56f0fe2a598ef66e77d2190bc9ccf9090b4
test -z "$(git -C "$tools" status --porcelain)"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
(cd "$here" && sha256sum -c evidence.sha256)
tar -xzf "$here/evidence.tar.gz" -C "$scratch"
cd "$scratch"
# The four archived binary digests identify executables kept outside Git.
grep -v '\.bin$' b/checkpoints/2026-12-17.sha256 | sha256sum --quiet -c -
cmp b/qwen1/sources.patch b/qwen2/sources.patch
bash "$foundation/audit-matrix.sh" b/combined
for tag in cuda,server-1 cuda,server-0 cuda-1 cuda-0; do
    log="b/combined/$tag.log"
    for mode in Off BlockSelectExact; do
        for repeat in 0 1; do
            grep -q "^repeat=$repeat mode=$mode .* launches=5313 prompt_tokens=20 .*output=\"4\"" "$log"
        done
    done
    for n in 65 2060 8197; do
        grep -q "historical=$n current=$((n+1)) suffix_exact=true" "$log"
    done
done
for build in 1 0; do
    test "$(grep -c 'status=Fail' "b/retrieval-16/$build.log")" = 4
    test "$(grep -c 'status=Pass' "b/retrieval-32/$build.log")" = 4
done
for format in Q8_0 UD-Q8_K_XL; do
    for arm in base 1 0; do
        prefix="b/regression-01/gemma/$format-$arm"
        cmp "$prefix.stdout" <(printf 'Hello! Yes, I am here.')
        grep -q '32767 tokens.*budget (2).*32768-token context limit' "$prefix.limit-err"
        test ! -s "$prefix.limit-out"
    done
done
# The first dense directory is deliberately excluded.
for cohort in b/regression-01/tiny-default b/regression-02/tiny-dense b/short-01; do
    label=${cohort##*/}
    echo "Replaying $cohort"
    bash "$foundation/gpu-owners.sh" "$cohort" > owners.tsv
    bash "$serving/replay.sh" "$cohort" > replay.json
    cmp replay.json "$cohort/replay.json"
    jq -c 'select(.label|startswith("pair-"))' "$cohort/timings.jsonl" > screen.jsonl
    "$stats" screen.jsonl > screen.json
    cmp screen.json "$cohort/screen.json"
    if [[ "$label" == short-01 ]]; then
        cmp owners.tsv "$cohort/owners.tsv"
        "$stats" --confirmation "$cohort/timings.jsonl" > confirmation.json
        cmp confirmation.json "$cohort/confirmation.json"
        jq -e '.same_greedy_ids and .confirmation.pairs==20 and (.trials|length)==50' replay.json >/dev/null
    else
        cmp owners.tsv "b/regression-02/$label-owners.tsv"
        bash "$foundation/companions.sh" "$cohort" "$stats" > companions.json
        cmp companions.json "b/$label-companions.json"
    fi
    for arm in 0 1; do
        for log in "trace-$arm.log" "cli-$arm.stderr"; do
            sed -nE 's/.*sampled token id=([0-9]+).*/\1/p' "$cohort/$log" | jq -s . | cmp - "$cohort/ids-$arm.json"
        done
        for kind in calibrate stream-measured; do
            jq -j '.records[0] | (.response.output // .output)' "$cohort/$kind-$arm.json" | cmp - "$cohort/cli-$arm.stdout"
        done
    done
    while read -r trial; do
        arm=${trial##*-}
        jq -j '.records[0].response.output' "$cohort/warm-$trial.json" | cmp - "$cohort/cli-$arm.stdout"
    done < <(jq -r .label "$cohort/timings.jsonl")
done
