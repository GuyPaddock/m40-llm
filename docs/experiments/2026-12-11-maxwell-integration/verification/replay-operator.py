#!/usr/bin/env python3
"""Verify complete paired cells and summarize the real Q8 down matrix."""
import argparse
import json
import math
import statistics
from pathlib import Path


def replay(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    setup = [row for row in rows if row["kind"] == "setup"]
    assert len(setup) == 1
    arms = ["serial", "independent", "shared", "native"]
    if setup[0]["cublas"]:
        arms += ["cached_sgemm", "charged_sgemm"]
    cells = {(layer, n, arm) for layer in (0, 17, 35)
             for n in (1, 2, 3, 4, 8, 16) for arm in arms}
    diagnostics, measurements = {}, {}
    for row in rows:
        if row["kind"] == "setup":
            continue
        cell = row["layer"], row["rows"], row["arm"]
        assert cell in cells
        if row["kind"] == "parity":
            assert cell not in diagnostics
            if row["arm"] in arms[:3]:
                assert row["different_bits"] == 0
            diagnostics[cell] = row
        else:
            assert row["kind"] == "measure"
            assert row["iterations"] == 10
            key = (*cell, row["round"])
            assert key not in measurements
            assert all(math.isfinite(row[field]) and row[field] > 0
                       for field in ("submit_us", "event_span_us", "wall_us"))
            measurements[key] = row
    assert set(diagnostics) == cells
    assert set(measurements) == {(*cell, r) for cell in cells for r in range(5)}
    result = []
    for layer, n, arm in sorted(cells):
        cell = layer, n, arm
        sample = [measurements[(*cell, r)] for r in range(5)]
        medians = {field: statistics.median(row[field] for row in sample)
                   for field in ("submit_us", "event_span_us", "wall_us")}
        wall = medians["wall_us"]
        mad = statistics.median(abs(row["wall_us"] - wall) for row in sample)
        result.append({**diagnostics[cell], "median": medians, "relative_wall_mad": mad / wall})
    return {"cublas": setup[0]["cublas"], "timed_samples": len(measurements), "cells": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.raw), indent=2))
