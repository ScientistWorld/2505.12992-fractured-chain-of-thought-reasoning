import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List

from math_verify import LatexExtractionConfig, StringExtractionConfig, parse, verify


def extract_pred(solution: str, data_name: str) -> Any:
    if data_name == "gpqa":
        answer_match = re.search(r"ANSWER\s*:\s*\$?\s*([ABCD])\s*\$?", solution, flags=re.IGNORECASE)
        if answer_match:
            return answer_match.group(1).upper()
        fallback_matches = re.findall(r"\b([ABCD])\b", solution.upper())
        return fallback_matches[-1] if fallback_matches else ""
    return parse(
        solution,
        extraction_config=[
            LatexExtractionConfig(boxed_match_priority=0, try_extract_without_anchor=True),
        ],
    )


def parse_ground_truth(sample: Dict[str, Any]) -> Any:
    data_name = sample.get("data_name", "")
    if data_name == "gpqa":
        return "ABCD"[int(sample["answer"])]
    else:
        answer = "$" + str(sample["answer"]) + "$"
    return parse(answer)


def pass_at_k(n: int, c: int, k: int) -> float:
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(1.0 - k / i for i in range(n - c + 1, n + 1))


def flatten(items: Iterable[Any]) -> List[Any]:
    out = []
    for item in items:
        if isinstance(item, list):
            out.extend(flatten(item))
        else:
            out.append(item)
    return out


def correctness_grid(sample: Dict[str, Any]) -> List[List[List[bool]]]:
    gt = parse_ground_truth(sample)
    grid = []
    for n_solutions in sample["solution"]:
        h_grid = []
        for h_solutions in n_solutions:
            if sample.get("data_name", "") == "gpqa":
                h_grid.append([extract_pred(solution, "gpqa") == gt for solution in h_solutions])
            else:
                h_grid.append([bool(verify(gt, extract_pred(solution, sample.get("data_name", "")))) for solution in h_solutions])
        grid.append(h_grid)
    return grid


def mean(values: List[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def evaluate(input_file: Path, output_file: Path, experiment_name: str, merge_existing: bool) -> None:
    with input_file.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    samples = payload["samples"] if isinstance(payload, dict) and "samples" in payload else payload

    vanilla_success = []
    fractured_success = []
    vanilla_tokens = []
    fractured_tokens = []

    for sample in samples:
        grid = correctness_grid(sample)
        n = len(grid)
        h = len(grid[0])
        comparison_k = min(n, h)

        final_scores = [grid[n_idx][h - 1][0] for n_idx in range(comparison_k)]
        vanilla_success.append(float(any(final_scores)))

        h_scores = [grid[0][h_idx][0] for h_idx in range(comparison_k)]
        fractured_success.append(float(any(h_scores)))

        token_grid = sample.get("token_counts", [])
        if token_grid:
            trajectory_counts = sample.get("trajectory_token_counts", [])
            if trajectory_counts:
                vanilla_tokens.append(
                    sum(float(trajectory_counts[n_idx]["full"]) for n_idx in range(comparison_k))
                )
                fractured_tokens.append(
                    float(trajectory_counts[0]["thinking"])
                    + sum(float(token_grid[0][h_idx][0]) for h_idx in range(comparison_k))
                )
            else:
                vanilla_tokens.append(sum(float(token_grid[n_idx][h - 1][0]) for n_idx in range(comparison_k)))
                fractured_tokens.append(sum(float(token_grid[0][h_idx][0]) for h_idx in range(comparison_k)))

    experiment_scores = {
        "experiments": {
            experiment_name: {
                "results": {
                    "vanilla_full_cot": {
                        "success_rate": round(mean(vanilla_success), 4),
                        "avg_generated_tokens": round(mean(vanilla_tokens), 2),
                    },
                    "fractured_sampling_h": {
                        "success_rate": round(mean(fractured_success), 4),
                        "avg_generated_tokens": round(mean(fractured_tokens), 2),
                    },
                }
            }
        }
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if merge_existing and output_file.exists():
        with output_file.open("r", encoding="utf-8") as f:
            scores = json.load(f)
        scores.setdefault("experiments", {}).update(experiment_scores["experiments"])
    else:
        scores = experiment_scores
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fractured CoT output artifacts.")
    parser.add_argument("--input", default="outputs/fractured/results.json")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--experiment-name", default="scaled_math500_passk_cost")
    parser.add_argument("--no-merge-existing", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(Path(args.input), Path(args.output), args.experiment_name, not args.no_merge_existing)
