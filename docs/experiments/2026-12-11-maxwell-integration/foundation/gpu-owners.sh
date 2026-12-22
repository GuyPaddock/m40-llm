#!/usr/bin/env bash
# Attribute sampled GPU usage without loading the model or contacting the GPU.
set -euo pipefail
cd "${1:?completed serving cohort}"
export LC_ALL=C

# The driver logs local wall time to milliseconds. Run in the original
# host timezone when reconstructing an archived study.
sample_time() {
    local ns
    ns=$(<"$1")
    [[ $ns =~ ^[0-9]{19}$ ]] || return 1
    date -d "@${ns:0:10}.${ns:10}" '+%Y/%m/%d %H:%M:%S.%3N'
}
{
    for file in cli-*.start-ns; do
        label=${file%.start-ns}
        start=$(sample_time "$file")
        end=$(sample_time "$label.end-ns")
        [[ $start < $end ]]
        printf '%s, %s, %s\n' "$label" "$start" "$end"
    done
    for file in *.pid; do
        pid=$(<"$file")
        [[ $pid =~ ^[1-9][0-9]*$ ]]
        printf '%s, %s\n' "${file%.pid}" "$pid"
    done
} | awk -F', ' '
function fail(message) {
    print message, $0 > "/dev/stderr"
    failed = 1
    exit 1
}
FILENAME == "-" {
    labels[++count] = $1
    if (NF == 3) {
        start[$1] = $2
        end[$1] = $3
    } else {
        if ($2 in server) fail("reused server PID")
        server[$2] = $1
    }
    next
}
FNR == 1 {
    if ($1 != "timestamp" || $2 != "pid" || $3 != "used_gpu_memory [MiB]")
        fail("invalid GPU sample header")
    next
}
{
    if (NF != 3 || $1 !~ /^[0-9]{4}\/[0-9]{2}\/[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}$/ ||
        $2 !~ /^[1-9][0-9]*$/ || $3 !~ /^[0-9]+ MiB$/)
        fail("invalid GPU sample")
    if ($1 <= previous) fail("concurrent or unordered GPU samples")
    previous = $1
    label = ($2 in server) ? server[$2] : ""
    for (cli in start) {
        if (start[cli] <= $1 && $1 <= end[cli]) {
            if (label != "") fail("overlapping owner attribution")
            label = cli
        }
    }
    if (label == "") fail("unattributed GPU owner")
    if (label in owner && owner[label] != $2) fail("multiple owners in CLI window")
    owner[label] = $2
    if (++samples[label] == 1) first[label] = $1
    last[label] = $1
    if (!(label in peak) || $3 + 0 > peak[label]) peak[label] = $3 + 0
}
END {
    if (failed || !count) exit 1
    for (i = 1; i <= count; i++) {
        if (!(labels[i] in owner)) fail("no samples for " labels[i])
    }
    OFS = "\t"
    print "label", "pid", "source", "samples", "peak_mib", "first", "last"
    for (i = 1; i <= count; i++) {
        label = labels[i]
        print label, owner[label], (label in start ? "window" : "pid"),
              samples[label], peak[label], first[label], last[label]
    }
}' - processes.csv
