#!/usr/bin/env bash
# One fresh output directory per arm and build. Stop at the first mismatch.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root="$RAW/e/parity"
mkdir -p "$root"
(( $# > 0 ))
for arm in "$@"; do
    tensors=36; pairs=0; packed=false; bytes=862322688
    case "$arm" in
        down) ;;
        joint) pairs=36; bytes=2586968064 ;;
        retained) pairs=36; tensors=108; bytes=4311613440 ;;
        packed) packed=true ;;
        combined) pairs=36; bytes=2586968064; packed=true ;;
        *) exit 2 ;;
    esac
    for mode in 1 0; do
        out="$root/$arm-$mode"
        echo "$(date --iso-8601=ns) $arm $mode"
        bash "$here/../prepared-q8/run-test.sh" "$out" qwen_long_context qwen_dense_request "$arm" "$mode"
        sed -n 's/^[^{]*\({.*}\)$/\1/p' "$out/log" |
            jq -ces --argjson n "$tensors" --argjson p "$pairs" --argjson packed "$packed" --argjson bytes "$bytes" '
            def one($name): map(select(.kind==$name)) | if length==1 then .[0] else error($name) end;
            {load:one("admission"),prep:one("preparation").stats,dispatch:one("dispatch"),
              out:one("outcome"),state:one("state")} |
            (if $packed then 21024 else 0 end) as $attention |
            select(.prep.resident_bytes==$bytes and .prep.tensors==$n and .prep.pairs==$p and
              .prep.pair_bytes==($p*47906816) and .prep.packed==$packed and
              .dispatch.split==21024 and .dispatch.joint==($p*584) and
              .dispatch.packed_qkv==$attention and .dispatch.packed_out==$attention and
              .load.weights==3279519744 and .load.warm_positions==8 and
              (.out.deadline_exceeded|not) and (.out.ids|length)==512 and
              .state.positions==576 and .state.rows==512 and
              .state.logits=="4d82242de42986771d291b0e7fdb45fd71b7c87e61d93cffeb04535266ec3733" and
              .state.valid_kv=="338bed292de87de4e3f91df4a7b26c6d24be03866f39d3abb63a37216a8822be")
            ' > "$out/record.json"
        jq -c '{ids:.out.ids,text:.out.text,state}' "$out/record.json" > "$out/signature"
        echo "cedfa8c17271eea3640c28939065542eb158a055a5359630e36ea3605f05db27  $out/signature" | sha256sum -c -
        jq -c '{prep,dispatch,state}' "$out/record.json"
    done
done
