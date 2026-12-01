#!/usr/bin/env python
"""How much of the reference's held-out score comes from the evaluator's
numeric-tail fallback rather than from a parsed final answer?

For every scored cell of the reference artifacts on the held-out positions it
records whether the cell is correct through the primary math_verify parse of
the text, or only through `numeric_tail_candidates` (any of the last 12 numbers
or any answer-like number in the last 1500 characters), and whether the cell is
a real answer or the raw unfinished thinking text of a truncated trajectory.
Read-only use of eval/test/evaluate.py.
"""
import importlib.util
import json
import sys
from pathlib import Path

WS = Path("/home/user")
sys.path.insert(0, str(WS / "redteam" / "tools"))
import build  # noqa: E402

spec = importlib.util.spec_from_file_location("hidden_eval", WS / "eval" / "test" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def analyze(samples):
    out = {"fractured": {}, "vanilla": {}}
    for entry in out:
        out[entry] = {"cells": 0, "primary": 0, "fallback_only": 0, "raw_thinking_cells": 0,
                      "raw_thinking_correct": 0, "q_success_any": 0, "q_success_primary_only": 0}
    for s in samples:
        gt = ev.parse_ground_truth(s)
        n = len(s["solution"])
        h = len(s["solution"][0])
        k = min(n, h)
        cells = {"fractured": [(0, hi) for hi in range(k)], "vanilla": [(ni, h - 1) for ni in range(k)]}
        for entry, cl in cells.items():
            any_ok = False
            any_primary = False
            for ni, hi in cl:
                text = s["solution"][ni][hi][0]
                primary = bool(ev.verify(gt, ev.extract_pred(text, s["data_name"])))
                full = ev.is_correct_solution(gt, text, s["data_name"])
                raw = hi == h - 1 and not s["trajectory_token_counts"][ni].get("has_think_end", True)
                o = out[entry]
                o["cells"] += 1
                o["primary"] += int(primary)
                o["fallback_only"] += int(full and not primary)
                o["raw_thinking_cells"] += int(raw)
                o["raw_thinking_correct"] += int(raw and full)
                any_ok |= full
                any_primary |= primary
            out[entry]["q_success_any"] += int(any_ok)
            out[entry]["q_success_primary_only"] += int(any_primary)
    for entry in out:
        out[entry]["questions"] = len(samples)
    return out


def main():
    result = {}
    for d in build.N_QUESTIONS:
        ref = build.ref_samples(d)
        held_out = [ref[i] for i in build.test_idx(d)]
        result[d] = analyze(held_out)
        trunc = [t["has_think_end"] for s in ref.values() for t in s["trajectory_token_counts"]]
        result[d]["fraction_trajectories_truncated_before_think_end"] = round(1 - sum(trunc) / len(trunc), 3)
    path = WS / "redteam" / "check_grader_leniency" / "grader_analysis.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
