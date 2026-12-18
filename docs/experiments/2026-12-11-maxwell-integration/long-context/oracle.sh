#!/usr/bin/env bash
# One independent, untimed scalar trace. Never merge with request timings.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "${1:?C raw directory}")
run=$(realpath -m "${2:?fresh oracle directory}")
candidate="$root/long-01/pair-0-1"
test -s "$root/long-01/censored"
jq -e '.out.deadline_exceeded==false and .out.policy=="1" and .out.case=="long"
    and .state.rows==128 and .state.positions==8324' "$candidate/record.json" >/dev/null
cmp "$candidate/transition.json" "$root/long-01/pair-0-0/transition.json"
TEST_NAME=qwen_scalar_oracle M40LLM_RESEARCH_CASE=long M40LLM_LONG_CONTEXT_ATTENTION=0 \
    bash "$here/boundary.sh" "$run" 1
cmp "$candidate/1/case.json" "$run/1/case.json"
grep '^{' "$run/1/log" | jq -cs '
    def one($kind): map(select(.kind==$kind)) | if length==1 then .[0] else error($kind) end;
    one("outcome") as $out | one("state") as $state |
    if $out.oracle and $out.policy=="0" and $out.case=="long" and
       ($out.ids|length)==128 and $state.rows==128 and $state.positions==8324 and
       $out.ids==[.[]|select(.kind=="oracle_progress")|.id] then
       {state:$state,ids:$out.ids,text:$out.text}
    else error("scalar oracle incomplete") end' | jq -cS . > "$run/signature.json"
cmp "$candidate/signature.json" "$run/signature.json"
grep '^{' "$run/1/log" | jq -cS 'select(.kind=="transition")' | cmp - "$candidate/transition.json"
echo "All 128 greedy IDs, 128 full rows, decoded bytes and valid KV match."
