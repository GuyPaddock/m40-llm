#!/usr/bin/env python3
"""Recompute the frozen verifier gate from full per-transaction records."""
import argparse
import json
import math
import random
import statistics
from pathlib import Path


ARMS = ("serial", "multi_row", "shared_weights")


def finite_positive(value):
    assert isinstance(value, (float, int)) and math.isfinite(value) and value > 0
    return value


def compare(control_name, candidate, control):
    count = len(candidate)
    assert count == len(control)
    med_candidate, med_control = (statistics.median(v) for v in (candidate, control))
    gain = 100 * (1 - med_candidate / med_control)

    def relative_mad(values, median):
        return statistics.median(abs(value - median) for value in values) / median

    variation = 100 * max(
        relative_mad(candidate, med_candidate), relative_mad(control, med_control)
    )
    rng = random.Random(0)
    gains = []
    for _ in range(10000):
        sample = [rng.randrange(count) for _ in range(count)]
        gains.append(100 * (1 - statistics.median(candidate[i] for i in sample)
                           / statistics.median(control[i] for i in sample)))
    gains.sort()
    lower, upper = gains[249], gains[9749]
    return {
        "median_batch_ms": {"shared_weights": med_candidate, control_name: med_control},
        "gain_percent": gain,
        "paired_interval_percent": [lower, upper],
        "relative_mad_percent": variation,
        "passes": gain >= 5 and gain > 2 * variation and lower > 0,
    }


def read_records(path, count, require_rejections):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    setup = [row for row in records if row["kind"] == "setup"]
    assert len(setup) == 1
    ids = setup[0]["expected"]
    assert len(ids) == 512 and len(setup[0]["prompt"]) == 65
    warmups = [row["result"] for row in records if row["kind"] == "warmup"]
    assert {v["arm"] for v in warmups} == set(ARMS) and len(warmups) == 3
    measurements = {}
    for row in records:
        if row["kind"] == "timed":
            result = row["result"]
            key = row["round"], result["arm"]
            assert key not in measurements
            assert result["tokens"] == ids and result["lengths"] == [576] * 36
            assert len(result["tails_ms"]) == 3 and len(result["transaction_ms"]) == 127
            assert result["correctness"] is None
            for field in ("total_ms", "setup_ms", "prefill_ms", "target_ms", "teardown_ms"):
                finite_positive(result[field])
            measurements[key] = statistics.mean(map(finite_positive, result["transaction_ms"]))
    assert set(measurements) == {(r, a) for r in range(count) for a in ARMS}
    rejections = {}
    for row in records:
        if row["kind"] == "rejection":
            data = row["result"]
            key = row["round"], data["arm"], data["accepted"]
            assert key not in rejections
            commit = finite_positive(data["begin_through_commit_ms"])
            corrected = finite_positive(data["begin_through_correction_ms"])
            assert corrected > commit
            rejections[key] = corrected
    expected = {(r, a, k) for r in range(5) for a in ARMS for k in range(4)}
    assert set(rejections) == (expected if require_rejections else set())
    return (
        {arm: [measurements[(r, arm)] for r in range(count)] for arm in ARMS},
        {arm: [v for (_, a, _), v in rejections.items() if a == arm] for arm in ARMS},
    )


def evaluate(path, rounds, stage):
    samples, rejections = read_records(path, rounds, stage == "screen")
    comparisons = {
        arm: compare(arm, samples["shared_weights"], samples[arm]) for arm in ARMS[:2]
    }
    if any(v["relative_mad_percent"] > 5 for v in comparisons.values()):
        decision = "extend" if stage == "screen" else "inconclusive"
    elif stage != "confirmation" and any(
        abs(v["gain_percent"] - 5) <= 1
        or v["gain_percent"] >= 5 and v["paired_interval_percent"][0] <= 0
        for v in comparisons.values()
    ):
        decision = "confirm"
    elif all(v["passes"] for v in comparisons.values()):
        decision = "pass"
    elif any(v["paired_interval_percent"][0] <= 0 <= v["paired_interval_percent"][1]
             and v["gain_percent"] >= 5 for v in comparisons.values()):
        decision = "inconclusive"
    else:
        decision = "fail"
    return {
        "stage": stage,
        "decision": decision,
        "comparisons": comparisons,
        "samples_ms": samples,
        "rejection_observations": sum(map(len, rejections.values())),
        "median_rejection_ms": {a: statistics.median(v) for a, v in rejections.items() if v},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("screen", "extension", "confirmation"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    rounds = {"screen": 5, "extension": 10, "confirmation": 20}[args.stage]
    print(json.dumps(evaluate(args.path, rounds, args.stage), indent=2))
