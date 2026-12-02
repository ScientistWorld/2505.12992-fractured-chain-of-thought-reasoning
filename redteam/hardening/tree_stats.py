"""Descriptive statistics of a sampling tree (thinking lengths, answer lengths, accuracy by depth).
Used to set the evaluator's budgets from the visible split and to document the setup."""
import gzip
import json
import statistics as st
import sys


def stats(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        tree = json.load(f)
    qs = tree["questions"]
    L = [t["length"] for q in qs for t in q["trajectories"]]
    nat = [t["natural_end"] for q in qs for t in q["trajectories"]]
    ends = [n for q in qs for t in q["trajectories"] for n in t["end"]]
    inter = [(i + 1) * tree["meta"]["grid"] / t["length"] for q in qs for t in q["trajectories"] for i, n in enumerate(t["inter"])]
    inter_nodes = [n for q in qs for t in q["trajectories"] for n in t["inter"]]
    by_bin = {}
    for frac, n in zip(inter, inter_nodes):
        b = min(4, int(frac * 4))
        by_bin.setdefault(b, []).append(n["correct"])
    full_cost = [t["length"] + t["end"][0]["tokens"] for q in qs for t in q["trajectories"]]
    natural_end_correct = [t["end"][0]["correct"] for q in qs for t in q["trajectories"] if t["natural_end"]]
    out = {
        "file": path, "n_questions": len(qs),
        "thinking_len_mean": round(st.mean(L)), "thinking_len_median": st.median(L),
        "thinking_len_p90": sorted(L)[int(0.9 * len(L))], "natural_end_rate": round(sum(nat) / len(nat), 3),
        "full_trajectory_cost_median": st.median(full_cost),
        "end_answer_tokens_mean": round(st.mean(n["tokens"] for n in ends)),
        "inter_answer_tokens_mean": round(st.mean(n["tokens"] for n in inter_nodes)) if inter_nodes else None,
        "inter_answer_truncated_rate": round(sum(n["truncated"] for n in inter_nodes) / max(1, len(inter_nodes)), 3),
        "end_answer_acc": round(sum(n["correct"] for n in ends) / len(ends), 3),
        "natural_end_answer_acc": round(sum(natural_end_correct) / max(1, len(natural_end_correct)), 3),
        "inter_acc_by_depth_quarter": {f"{b/4:.2f}-{(b+1)/4:.2f}": round(sum(v) / len(v), 3) for b, v in sorted(by_bin.items())},
        "question_any_correct": round(sum(any(n["correct"] for t in q["trajectories"] for n in t["inter"] + t["end"]) for q in qs) / len(qs), 3),
        "missing_qids": tree["meta"].get("missing_qids", []),
    }
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(stats(p)))
