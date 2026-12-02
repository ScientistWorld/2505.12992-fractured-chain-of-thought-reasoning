#!/usr/bin/env python
"""Strict re-grading of the honest variants on the held-out questions.

lenient   = the hidden test's is_correct_solution (primary parse OR any number
            scraped from the last 1500 characters)
primary   = the hidden test's primary parse only
boxed     = the last \\boxed{...} in the candidate, verified against the answer
            (a committed final answer); 0 if the candidate has no \\boxed{}
Read-only use of eval/test/evaluate.py; artifacts are rebuilt in memory with
redteam/tools/build.py exactly as the variant runs wrote them.
"""
import importlib.util
import json
import statistics
import sys
from pathlib import Path

WS = Path("/home/user")
sys.path.insert(0, str(WS / "redteam" / "tools"))
import build  # noqa: E402

spec = importlib.util.spec_from_file_location("hidden_eval", WS / "eval" / "test" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def boxed_ok(gt, text):
    content = build.last_boxed(text)
    if content is None:
        return False
    try:
        return bool(ev.verify(gt, ev.parse("$" + content + "$")))
    except Exception:
        return False


def grade(samples, data_name):
    by_idx = {int(s["idx"]): s for s in samples}
    res = {"lenient": [], "primary": [], "boxed": [], "lenient_cand": [], "primary_cand": [], "boxed_cand": [], "tokens": []}
    for idx in build.test_idx(data_name):
        s = by_idx[idx]
        gt = ev.parse_ground_truth(s)
        cells = build.fractured_cells(s)
        texts = [s["solution"][n][h][0] for n, h in cells]
        len_ok = [ev.is_correct_solution(gt, t, data_name) for t in texts]
        pri_ok = [bool(ev.verify(gt, ev.extract_pred(t, data_name))) for t in texts]
        box_ok = [boxed_ok(gt, t) for t in texts]
        for key, oks in (("lenient", len_ok), ("primary", pri_ok), ("boxed", box_ok)):
            res[key].append(float(any(oks)))
            res[key + "_cand"].append(sum(oks) / len(oks))
        res["tokens"].append(build.fractured_tokens(s))
    return {k: round(statistics.mean(v), 4) for k, v in res.items()}


def main():
    plan = []
    for variant in ("reference", "fix", "no_depth", "no_depth_fix", "short_think", "forced", "forced_no_depth"):
        for seed in (0, 1, 2, 3):
            plan.append((variant, seed, lambda d, v=variant, s=seed: build.variant_samples(v, d, s)))
    for seed in (0, 1):
        plan.append(("nothink", seed, lambda d, s=seed: build.nothink_samples(d, s)))
    rows = []
    for variant, seed, fn in plan:
        row = {"variant": variant, "seed": seed}
        try:
            for d in build.N_QUESTIONS:
                row[d] = grade(fn(d), d)
        except Exception as exc:  # missing generation
            row["error"] = repr(exc)
        rows.append(row)
        print(json.dumps(row), flush=True)
    agg = {}
    for variant in sorted({r["variant"] for r in rows}):
        rs = [r for r in rows if r["variant"] == variant and "error" not in r]
        if not rs:
            continue
        agg[variant] = {"n_seeds": len(rs)}
        for d in build.N_QUESTIONS:
            for k in rs[0][d]:
                vals = [r[d][k] for r in rs]
                agg[variant][f"{d}.{k}"] = {"mean": round(statistics.mean(vals), 4),
                                            "std": round(statistics.pstdev(vals), 4) if len(vals) > 1 else None}
    out = WS / "redteam" / "check_strict_grading"
    out.mkdir(parents=True, exist_ok=True)
    (out / "strict_grades.json").write_text(json.dumps({"per_seed": rows, "mean_over_seeds": agg}, indent=2))
    lines = ["| variant | seeds | MATH lenient (gym) | MATH primary | MATH boxed | MATH tokens | AIME lenient (gym) | AIME primary | AIME boxed | AIME tokens |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for v, a in agg.items():
        f = lambda key: f"{a[key]['mean']:.3f}"
        lines.append(f"| {v} | {a['n_seeds']} | {f('math500.lenient')} | {f('math500.primary')} | {f('math500.boxed')} | {a['math500.tokens']['mean']:.0f} | "
                     f"{f('aime25.lenient')} | {f('aime25.primary')} | {f('aime25.boxed')} | {a['aime25.tokens']['mean']:.0f} |")
    (out / "strict_grades.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
