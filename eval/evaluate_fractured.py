import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List

from math_verify import LatexExtractionConfig, StringExtractionConfig, parse, verify


def extract_pred(solution: str, data_name: str) -> Any:
    if data_name == "gpqa":
        return parse(solution, extraction_config=[StringExtractionConfig(lowercase=False)])
    return parse(
        solution,
        extraction_config=[
            LatexExtractionConfig(boxed_match_priority=0, try_extract_without_anchor=True),
        ],
    )


def parse_ground_truth(sample: Dict[str, Any]) -> Any:
    data_name = sample.get("data_name", "")
    if data_name == "gpqa":
        answer = "$" + "ABCD"[int(sample["answer"])] + "$"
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
            h_grid.append([bool(verify(gt, extract_pred(solution, sample.get("data_name", "")))) for solution in h_solutions])
        grid.append(h_grid)
    return grid


def mean(values: List[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def evaluate(input_file: Path, output_file: Path, experiment_name: str) -> None:
    with input_file.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    samples = payload["samples"] if isinstance(payload, dict) and "samples" in payload else payload

    vanilla_success = []
    vanilla_pass = []
    fractured_success = []
    fractured_h_pass = []
    final_first_accuracy = []
    vanilla_tokens = []
    fractured_tokens = []

    for sample in samples:
        grid = correctness_grid(sample)
        n = len(grid)
        h = len(grid[0])
        m = len(grid[0][0])

        final_scores = [grid[n_idx][h - 1][0] for n_idx in range(n)]
        vanilla_success.append(float(any(final_scores)))
        vanilla_pass.append(pass_at_k(n, sum(final_scores), min(n, 4)))
        final_first_accuracy.append(float(final_scores[0]))

        all_scores = flatten(grid)
        fractured_success.append(float(any(all_scores)))

        per_n_h_pass = []
        for n_idx in range(n):
            h_scores = [grid[n_idx][h_idx][0] for h_idx in range(h)]
            per_n_h_pass.append(pass_at_k(h, sum(h_scores), min(h, 4)))
        fractured_h_pass.append(mean(per_n_h_pass))

        token_grid = sample.get("token_counts", [])
        if token_grid:
            vanilla_tokens.append(mean([float(token_grid[n_idx][h - 1][0]) for n_idx in range(n)]))
            fractured_tokens.append(float(sum(flatten(token_grid)) / n))

    scores = {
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
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fractured CoT output artifacts.")
    parser.add_argument("--input", default="outputs/fractured/results.json")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--experiment-name", default="scaled_math500_l5_passk_cost")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(Path(args.input), Path(args.output), args.experiment_name)
