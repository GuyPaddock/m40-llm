#!/usr/bin/env python3
"""Reconstruct fairness clocks, compare matched work and check measured owners."""
import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path


def load(directory, name):
    return json.loads((directory / name).read_text())


def trace(directory, label, expected, diagnostic):
    data = load(directory, f"{label}.json")
    assert data["success"] and not data["errors"], label
    assert len(data["records"]) == len(expected), label
    client_origin = int(data["client_origin_unix_ns"])
    rows = []
    submitted = []
    done = []
    for slot, (row, prompt_tokens) in enumerate(zip(data["records"], expected)):
        assert row["status"] == 200 and row["slot"] == slot
        before = row["submitted_ms"]
        after = row["done_ms"]
        assert all(math.isfinite(value) for value in (before, after))
        assert before <= row["headers_ms"] <= after and before < after
        assert abs(after - before - row["wall_ms"]) < 0.001
        response = row["response"]
        metrics = response["metrics"]
        assert metrics["prompt_tokens"] == prompt_tokens, (label, slot, metrics["prompt_tokens"])
        assert metrics["stop_reason"] in ("length", "stop")
        assert metrics["generated_tokens"] > 0
        current = {
            "text": response["output"],
            "prompt_tokens": prompt_tokens,
            "generated": metrics["generated_tokens"],
            "stop": metrics["stop_reason"],
            "http_wall_ms": after - before,
        }
        chunks = metrics.get("prefill_chunk_positions", [])
        assert all(type(width) is int and 1 <= width <= 16 for width in chunks)
        assert sum(chunks) <= prompt_tokens
        if diagnostic:
            current["prefill_chunk_positions"] = chunks
            origin = (int(metrics["sample_origin_unix_ns"]) - client_origin) / 1e6
            times = metrics["token_elapsed_ms"]
            ids = metrics["sampled_ids"]
            samples = [origin + time for time in times]
            assert len(samples) == len(ids) == current["generated"]
            assert all(math.isfinite(time) and time >= 0 for time in times)
            assert origin + 1 >= before and samples[-1] <= after + 1
            gaps = [b - a for a, b in zip(times, times[1:])]
            assert all(dt >= 0 for dt in gaps)
            ordered = sorted(gaps)
            current.update({
                "ids": ids, "samples_ms": samples, "admitted_ms": origin,
                "client_to_first_sample_ms": samples[0] - before,
                "itl_median_ms": ordered[math.ceil(len(ordered) * .5) - 1] if gaps else None,
                "itl_p95_ms": ordered[math.ceil(len(ordered) * .95) - 1] if gaps else None,
                "itl_max_ms": ordered[-1] if gaps else None,
            })
        else:
            assert not {
                "token_elapsed_ms", "sampled_ids", "sample_origin_unix_ns", "prefill_chunk_positions"
            }.intersection(metrics)
        rows.append(current)
        submitted.append(before)
        done.append(after)
    wall = max(done) - min(submitted)
    return {
        "rows": rows,
        "submitted_ms": submitted,
        "makespan_ms": wall,
        "aggregate_tps": sum(row["generated"] for row in rows) * 1000 / wall,
    }


def signature(result, ids):
    keys = ["text", "prompt_tokens", "generated", "stop"]
    if ids:
        keys.append("ids")
    return [tuple(row[key] for key in keys) for row in result["rows"]]


def mixed(result):
    short, medium = result["rows"]
    short_samples = short["samples_ms"]
    arrival = result["submitted_ms"][1]
    admitted = medium["admitted_ms"]
    first_sample = medium["samples_ms"][0]
    valid = short_samples[0] < arrival < short_samples[-1]
    overlapping = [
        end - start for start, end in zip(short_samples, short_samples[1:])
        if start < first_sample and end > admitted
    ]
    return {
        "overlap": valid and bool(overlapping),
        "maximum_gap_in_prefill_ms": max(overlapping, default=None),
        "short_samples_in_prefill": sum(admitted <= t <= first_sample for t in short_samples),
        "short_median_gap_ms": short["itl_median_ms"],
        "short_p95_gap_ms": short["itl_p95_ms"],
        "short_max_gap_ms": short["itl_max_ms"],
        "short_ttft_ms": short["client_to_first_sample_ms"],
        "medium_ttft_ms": medium["client_to_first_sample_ms"],
    }


def cohorts(directory):
    with (directory / "owners.tsv").open() as stream:
        owners = list(csv.DictReader(stream, delimiter="\t"))
    assert owners and len({row["label"] for row in owners}) == len(owners)
    assert all(int(owner["samples"]) > 0 for owner in owners)
    return {owner["label"]: int(owner["peak_mib"]) for owner in owners}


def median_bootstrap(values):
    rng = random.Random(0)
    distribution = sorted(
        statistics.median(rng.choices(values, k=len(values))) for _ in range(10000)
    )
    return distribution[249], distribution[9749]


def compare(directory, expected, require_dispatch=False):
    peaks = cohorts(directory)
    pairs = []
    for count, label in [(1, "one"), (2, "two"), (4, "four")]:
        arms = [trace(directory, f"{label}-{arm}", [expected[0]] * count, True)
                for arm in ("baseline", "candidate")]
        assert signature(arms[0], True) == signature(arms[1], True), label
        assert not any(row["prefill_chunk_positions"] for row in arms[0]["rows"])
        if count == 1:
            assert not any(row["prefill_chunk_positions"] for row in arms[1]["rows"])
    for index in range(5):
        observations = []
        for arm in ("baseline", "candidate"):
            label = f"{index}-{arm}"
            diagnostic = trace(directory, f"diagnostic-{label}", expected, True)
            primary = trace(directory, f"primary-{label}", expected, False)
            assert signature(diagnostic, False) == signature(primary, False)
            assert [row["generated"] for row in diagnostic["rows"]] == [128, 32]
            recovered = mixed(diagnostic)
            short_chunks, medium_chunks = (
                row["prefill_chunk_positions"] for row in diagnostic["rows"]
            )
            if arm == "baseline":
                assert not short_chunks and not medium_chunks
            elif require_dispatch and recovered["overlap"]:
                assert not short_chunks, f"short request chunked before the mixed window in {label}"
                assert medium_chunks, f"candidate did not dispatch a mixed chunk in {label}"
            observations.append({
                **recovered,
                "medium_prefill_chunk_positions": medium_chunks,
                "signature": signature(diagnostic, True),
                "wall_ms": primary["makespan_ms"],
                "aggregate_tps": primary["aggregate_tps"],
                "trace_wall_ms": diagnostic["makespan_ms"],
                "peak_mib": peaks[f"primary-{label}-server"],
                "trace_peak_mib": peaks[f"diagnostic-{label}-server"],
            })
        base, candidate = observations
        assert base.pop("signature") == candidate.pop("signature"), index
        reduction = 1 - candidate["short_max_gap_ms"] / base["short_max_gap_ms"]
        pairs.append({
            "index": index, "overlap": base["overlap"] and candidate["overlap"],
            "reduction": reduction, "baseline": base, "candidate": candidate,
        })
    valid = [pair for pair in pairs if pair["overlap"]]
    report = {"pairs": pairs, "valid_pairs": len(valid)}
    if len(valid) < 4:
        return {**report, "decision": "INCONCLUSIVE"}
    gains = [pair["reduction"] for pair in valid]
    lower, upper = median_bootstrap(gains)

    def ratio(field):
        return statistics.median(pair["candidate"][field] for pair in valid) / (
            statistics.median(pair["baseline"][field] for pair in valid)
        )

    wall_ratio = ratio("wall_ms")
    ttft_ratio = ratio("medium_ttft_ms")
    passing = sum(gain >= .8 for gain in gains)
    return {
        **report,
        "decision": "PASS" if passing >= 4 and lower > 0 and wall_ratio <= 1.05
        and ttft_ratio <= 1.05 else "FAIL",
        "pairs_with_80_percent_gain": passing,
        "max_gap_reduction_ci95": [lower, upper],
        "paired_median_max_gap_reduction": statistics.median(gains),
        "primary_median_makespan_ratio": wall_ratio,
        "medium_median_ttft_ratio": ttft_ratio,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--require-dispatch", action="store_true")
    args = parser.parse_args()
    tokens = load(args.directory, "prompt-ids.json")
    assert [row["case"] for row in tokens] == ["short", "medium"]
    expected = [len(row["prompt_ids"]) for row in tokens]
    if args.baseline:
        result = trace(args.directory, "mixed-baseline", expected, True)
        scores = mixed(result)
        gap = scores["maximum_gap_in_prefill_ms"]
        median = scores["short_median_gap_ms"]
        scores["decision"] = (
            "INCONCLUSIVE" if not scores["overlap"] or gap is None or median is None
            else "PASS" if gap > 500 and gap > 5 * median else "FAIL"
        )
        report = {**scores, "prompt_counts": expected, "peaks_mib": cohorts(args.directory)}
    else:
        report = compare(args.directory, expected, require_dispatch=args.require_dispatch)
    print(json.dumps(report, indent=2))
