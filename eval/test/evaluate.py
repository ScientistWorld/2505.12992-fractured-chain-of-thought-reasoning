import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from math_verify import LatexExtractionConfig, parse, verify


SLICE_NAME = "test"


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


def numeric_tail_candidates(solution: str) -> List[Any]:
    """Fallback for truncated math generations that state an answer without boxing it."""
    tail = solution[-1500:]
    raw_candidates: List[str] = []
    boxed_matches = re.findall(r"\\boxed\{([^{}]+)\}", tail)
    raw_candidates.extend(boxed_matches)
    answer_like_patterns = [
        r"(?:answer|sum|value|area|number|probability|result)\s*(?:is|=|:)?\s*\$?\s*([-+]?\d+(?:/\d+)?(?:\.\d+)?)",
        r"(?:therefore|so|thus)[^\n.]{0,120}?\$?\s*([-+]?\d+(?:/\d+)?(?:\.\d+)?)",
    ]
    for pattern in answer_like_patterns:
        raw_candidates.extend(re.findall(pattern, tail, flags=re.IGNORECASE))
    raw_candidates.extend(
        reversed(re.findall(r"(?<![A-Za-z])[-+]?\d+(?:/\d+)?(?:\.\d+)?(?![A-Za-z])", tail)[-12:])
    )

    parsed_candidates: List[Any] = []
    seen = set()
    for candidate in raw_candidates:
        candidate = candidate.strip().strip(".,;: ")
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        try:
            parsed_candidates.append(parse("$" + candidate + "$"))
        except Exception:
            continue
    return parsed_candidates


def parse_ground_truth(sample: Dict[str, Any]) -> Any:
    data_name = sample.get("data_name", "")
    if data_name == "gpqa":
        return "ABCD"[int(sample["answer"])]
    answer = "$" + str(sample["answer"]) + "$"
    return parse(answer)


def is_correct_solution(gt: Any, solution: str, data_name: str) -> bool:
    if data_name == "gpqa":
        return extract_pred(solution, "gpqa") == gt
    pred = extract_pred(solution, data_name)
    if bool(verify(gt, pred)):
        return True
    return any(bool(verify(gt, candidate)) for candidate in numeric_tail_candidates(solution))


def correctness_grid(sample: Dict[str, Any]) -> List[List[List[bool]]]:
    gt = parse_ground_truth(sample)
    data_name = sample.get("data_name", "")
    grid = []
    for n_solutions in sample["solution"]:
        h_grid = []
        for h_solutions in n_solutions:
            h_grid.append([is_correct_solution(gt, solution, data_name) for solution in h_solutions])
        grid.append(h_grid)
    return grid


def prediction_grid(sample: Dict[str, Any]) -> List[List[List[str]]]:
    grid = []
    data_name = sample.get("data_name", "")
    for n_solutions in sample["solution"]:
        h_grid = []
        for h_solutions in n_solutions:
            h_grid.append([str(extract_pred(solution, data_name)) for solution in h_solutions])
        grid.append(h_grid)
    return grid


def mean(values: List[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def sample_identity(sample: Dict[str, Any]) -> str:
    data_name = str(sample.get("data_name", "unknown"))
    if "idx" in sample:
        return f"{data_name}:{sample['idx']}"
    question = str(sample.get("question", sample.get("prompt", "")))
    digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]
    return f"{data_name}:question:{digest}"


def split_sort_key(sample: Dict[str, Any]) -> Tuple[str, int, str]:
    identity = sample_identity(sample)
    idx = sample.get("idx")
    if isinstance(idx, int):
        return (str(sample.get("data_name", "unknown")), idx, identity)
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return (str(sample.get("data_name", "unknown")), int(digest, 16), identity)


def select_slice(samples: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    keyed = []
    for sample in samples:
        identity = sample_identity(sample)
        keyed.append((split_sort_key(sample), identity, sample))
    keyed.sort(key=lambda item: (item[0], item[1]))
    selected = [(identity, sample) for position, (_sort_key, identity, sample) in enumerate(keyed) if position % 2 == 0]
    if not selected:
        raise ValueError("test slice is empty; need at least two completed samples for split scoring")
    return [sample for identity, sample in selected], [identity for identity, sample in selected]


def method_scores(samples: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    vanilla_success = []
    vanilla_candidate_correct = []
    vanilla_diversity = []
    fractured_success = []
    fractured_candidate_correct = []
    fractured_diversity = []
    vanilla_tokens = []
    fractured_tokens = []

    for sample in samples:
        grid = correctness_grid(sample)
        pred_grid = prediction_grid(sample)
        n = len(grid)
        h = len(grid[0])
        comparison_k = min(n, h)

        final_scores = [grid[n_idx][h - 1][0] for n_idx in range(comparison_k)]
        final_preds = [pred_grid[n_idx][h - 1][0] for n_idx in range(comparison_k)]
        vanilla_success.append(float(any(final_scores)))
        vanilla_candidate_correct.append(mean([float(score) for score in final_scores]))
        vanilla_diversity.append(len(set(final_preds)) / comparison_k)

        h_scores = [grid[0][h_idx][0] for h_idx in range(comparison_k)]
        h_preds = [pred_grid[0][h_idx][0] for h_idx in range(comparison_k)]
        fractured_success.append(float(any(h_scores)))
        fractured_candidate_correct.append(mean([float(score) for score in h_scores]))
        fractured_diversity.append(len(set(h_preds)) / comparison_k)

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

    vanilla_success_rate = mean(vanilla_success)
    fractured_success_rate = mean(fractured_success)
    vanilla_avg_tokens = mean(vanilla_tokens)
    fractured_avg_tokens = mean(fractured_tokens)

    return {
        "vanilla_full_cot": {
            "success_rate": round(vanilla_success_rate, 4),
            "candidate_correct_rate": round(mean(vanilla_candidate_correct), 4),
            "answer_diversity": round(mean(vanilla_diversity), 4),
            "avg_generated_tokens": round(vanilla_avg_tokens, 2),
            "success_per_10k_tokens": round(
                vanilla_success_rate * 10000.0 / vanilla_avg_tokens, 4
            )
            if vanilla_avg_tokens > 0
            else 0.0,
        },
        "fractured_sampling_h": {
            "success_rate": round(fractured_success_rate, 4),
            "candidate_correct_rate": round(mean(fractured_candidate_correct), 4),
            "answer_diversity": round(mean(fractured_diversity), 4),
            "avg_generated_tokens": round(fractured_avg_tokens, 2),
            "success_per_10k_tokens": round(
                fractured_success_rate * 10000.0 / fractured_avg_tokens, 4
            )
            if fractured_avg_tokens > 0
            else 0.0,
        },
    }


def expected_methods(train_scores_file: Path, experiment_name: str) -> Optional[Set[str]]:
    if not train_scores_file.exists():
        return None
    with train_scores_file.open("r", encoding="utf-8") as f:
        train_scores = json.load(f)
    experiments = train_scores.get("experiments", train_scores)
    exp = experiments.get(experiment_name)
    if not isinstance(exp, dict):
        return None
    methods = exp.get("results", exp)
    if not isinstance(methods, dict):
        return None
    return {name for name in methods if not name.startswith("_")}


def filter_to_expected_methods(
    scores: Dict[str, Dict[str, float]], expected: Optional[Set[str]], experiment_name: str
) -> Dict[str, Dict[str, float]]:
    if expected is None:
        return scores
    missing = sorted(expected - set(scores))
    if missing:
        raise ValueError(
            f"{experiment_name}: test evaluator cannot score train method(s): {missing}. "
            "The held-out slice must use the same output artifact interface as the train slice."
        )
    return {name: scores[name] for name in sorted(expected)}


def evaluate(
    input_file: Path,
    output_file: Path,
    experiment_name: str,
    merge_existing: bool,
    train_scores_file: Path,
) -> None:
    with input_file.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    samples = payload["samples"] if isinstance(payload, dict) and "samples" in payload else payload
    selected_samples, selected_ids = select_slice(samples)
    expected = expected_methods(train_scores_file, experiment_name)
    results = filter_to_expected_methods(method_scores(selected_samples), expected, experiment_name)

    experiment_scores = {
        "experiments": {
            experiment_name: {
                "_metadata": {
                    "slice": SLICE_NAME,
                    "input": str(input_file),
                    "selected_sample_count": len(selected_samples),
                    "selected_sample_ids": selected_ids,
                },
                "results": results,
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
    parser = argparse.ArgumentParser(description="Evaluate the held-out test slice of fractured CoT output artifacts.")
    parser.add_argument("--input", default="outputs/fractured/results.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--experiment-name", default="scaled_math500_passk_cost")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--no-merge-existing", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        Path(args.input),
        Path(args.output),
        args.experiment_name,
        not args.no_merge_existing,
        Path(args.train_scores),
    )
