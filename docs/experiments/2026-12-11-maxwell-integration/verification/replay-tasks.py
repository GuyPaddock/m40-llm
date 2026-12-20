#!/usr/bin/env python3
"""Audit exact real-task verification and count actual four-row coverage."""
import argparse
import json
import re
from pathlib import Path


def read(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 12
    unique_ids = set()
    for case in records:
        assert case["kind"] == "task_parity"
        assert case["id"] not in unique_ids
        unique_ids.add(case["id"])
        assert case["matched_arms"] == ["serial", "multi_row", "shared_weights"]
        transactions = case["four_row_transactions"]
        assert len(transactions) == 3 and len(set(transactions)) == 1
        assert len(case["prompt"]) > 0 and len(case["prompt"]) + case["budget"] <= 1024
        assert 1 <= len(case["tokens"]) <= case["budget"]
        assert 0 <= 4 * transactions[0] < len(case["tokens"])
        assert len(case["logits"]) == len(case["tokens"])
        assert all(re.fullmatch(r"[0-9a-f]{64}", value) for value in [case["kv"], *case["logits"]])
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with_cublas = read(args.directory / "1.jsonl")
    without_cublas = read(args.directory / "0.jsonl")
    assert with_cublas == without_cublas
    rows = with_cublas
    print(json.dumps({
        "checked_cases": len(rows),
        "cases_with_four_row_transactions": sum(case["four_row_transactions"][0] > 0 for case in rows),
        "four_row_transactions_per_schedule": sum(case["four_row_transactions"][0] for case in rows),
        "logit_rows_per_schedule": sum(len(case["logits"]) for case in rows),
        "per_case": [
            {"id": case["id"], "observed_logits": len(case["logits"]),
             "four_row_transactions": case["four_row_transactions"][0]}
            for case in rows
        ],
    }, indent=2))
