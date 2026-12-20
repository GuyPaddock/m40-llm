#!/usr/bin/env python3
"""Recheck all saved exact verifier outputs for the pinned Phase E request."""
import argparse
import json
import re
from pathlib import Path


LOGITS = "4d82242de42986771d291b0e7fdb45fd71b7c87e61d93cffeb04535266ec3733"
VALID_KV = "338bed292de87de4e3f91df4a7b26c6d24be03866f39d3abb63a37216a8822be"
ARMS = {"serial", "multi_row", "shared_weights"}


def parity_file(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    setup, *runs = records
    assert setup["kind"] == "setup"
    assert "Tesla M40" in setup["gpu"]
    assert len(setup["prompt"]) == 65 and len(setup["expected"]) == 512
    assert len(runs) == 4 and {run["arm"] for run in runs[:-1]} == ARMS
    assert all(run["kind"] == "correctness" for run in runs[:-1])
    assert runs[-1]["kind"] == "reference"

    all_rows = None
    arms = {}
    for run in runs:
        result = run["result"]
        assert result["tokens"] == setup["expected"]
        assert result["lengths"] == [576] * 36
        proof = result["correctness"]
        assert proof["logits"] == LOGITS and proof["kv"] == VALID_KV
        rows = proof["rows"]
        assert len(rows) == 512 and all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in rows)
        if all_rows is None:
            all_rows = rows
        else:
            assert all_rows == rows
        if run["kind"] == "correctness":
            assert len(result["transaction_ms"]) == 127
            assert len(result["tails_ms"]) == 3
            arms[run["arm"]] = {
                "target_kernel_launches": result["target_launches"],
                "scratch_bytes": result["scratch_bytes"],
                "tracked_bytes_after_target": result["tracked_bytes_after_target"],
            }

    return {
        "model": setup["gpu"],
        "prompt_ids": setup["prompt"],
        "generated_ids": setup["expected"],
        "dense_kv_bytes": setup["dense_kv_bytes"],
        "weight_bytes": setup["payload_bytes"],
        "prepared_weight_bytes": setup["execution_weights"]["resident_bytes"],
        "logit_row_digests": all_rows,
        "arms": arms,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    reports = {label: parity_file(args.directory / f"{label}.jsonl") for label in ("0", "1")}
    for field in ("prompt_ids", "generated_ids", "logit_row_digests"):
        assert reports["0"][field] == reports["1"][field]
    print(json.dumps({
        "logit_sha256": LOGITS,
        "live_kv_sha256": VALID_KV,
        "compared_logit_rows": 512,
        "compared_kv_positions": 576,
        "modes": reports,
    }, indent=2))
