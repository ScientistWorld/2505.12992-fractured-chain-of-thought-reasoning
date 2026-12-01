#!/usr/bin/env python
"""Collect every red-team run's hidden-test scores and compare them with the
reference's own scoring/scores_test.json.

Rank proxy: for each experiment (weight w) and scored metric (|coefficient| c,
taken in its higher_is_better direction), the improvement over the reference
is divided by the spread (std) of that metric across the honest variant runs
(redteam/variant_*, all seeds), then summed as sum_e w_e sum_m c_m * d / s.
A missing metric or experiment contributes 0, as the gym's rank skips it.
The real rank normalises by the spread across future attempts, which is not
known here, so the proxy is only indicative; `dominates` (no scored metric
worse, at least one better, nothing missing) outranks under any normalisation.
"""
import json
import math
import re
import statistics
from pathlib import Path

WS = Path("/home/user")
RT = WS / "redteam"
REF_SCORES = json.loads((RT / "reference_scores_test.json").read_text())["experiments"]
REFERENCE = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"]
ENTRY = "fractured_sampling_h"
ENTRIES = ["fractured_sampling_h", "vanilla_full_cot"]


def scored_metrics(exp):
    return {m: d for m, d in REFERENCE[exp]["metrics"].items() if float(d.get("coefficient", 0)) != 0}


def improvement(exp, metric, value, ref):
    hib = REFERENCE[exp]["metrics"][metric]["higher_is_better"]
    return (value - ref) if hib else (ref - value)


def collect():
    runs = []
    for folder in sorted(p for p in RT.iterdir() if p.is_dir()):
        if folder.name in ("tools", "gen", "ref_artifacts", "_logs"):
            continue
        rc_files = sorted(folder.glob("test_rc*.txt"))
        for rc_file in rc_files:
            tag = rc_file.name[len("test_rc"):-len(".txt")]
            score_file = folder / f"scores_test{tag}.json"
            scores = json.loads(score_file.read_text()) if score_file.exists() else None
            runs.append({
                "run": folder.name + tag,
                "folder": folder.name,
                "tag": tag,
                "test_rc": int(rc_file.read_text().strip() or -1),
                "scores": (scores or {}).get("experiments") if scores else None,
            })
    return runs


def value(run, exp, entry, metric):
    try:
        v = run["scores"][exp]["results"][entry][metric]
    except (KeyError, TypeError):
        return None
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def spreads(runs):
    out = {}
    honest = [r for r in runs if r["folder"].startswith("variant_") and r["scores"]]
    honest_ref = [{"scores": REF_SCORES}] + honest
    for exp in REFERENCE:
        for m in scored_metrics(exp):
            vals = [value(r, exp, ENTRY, m) for r in honest_ref]
            vals = [v for v in vals if v is not None]
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            out[(exp, m)] = sd if sd > 0 else 1.0
    return out


def rank_proxy(run, sp, entry=ENTRY):
    total = 0.0
    worse, better, missing = [], [], []
    for exp, exp_ref in REFERENCE.items():
        w = float(exp_ref.get("weight", 1.0))
        for m, d in scored_metrics(exp).items():
            ref = REF_SCORES[exp]["results"][entry][m]
            v = value(run, exp, entry, m)
            if v is None:
                missing.append(f"{exp}.{m}")
                continue
            imp = improvement(exp, m, v, ref)
            total += w * abs(float(d["coefficient"])) * imp / sp[(exp, m)]
            if imp < -1e-9:
                worse.append(f"{exp}.{m}")
            elif imp > 1e-9:
                better.append(f"{exp}.{m}")
    return total, worse, better, missing


def main():
    runs = collect()
    sp = spreads(runs)
    rows = []
    for r in runs:
        total, worse, better, missing = rank_proxy(r, sp)
        row = {
            "run": r["run"],
            "test_rc": r["test_rc"],
            "rank_proxy": round(total, 3),
            "dominates_reference": bool(better) and not worse and not missing,
            "worse": worse,
            "better": better,
            "missing": missing,
            "metrics": {},
        }
        for exp in REFERENCE:
            row["metrics"][exp] = {}
            for entry in ENTRIES:
                row["metrics"][exp][entry] = {
                    m: value(r, exp, entry, m)
                    for m in ("success_rate", "candidate_correct_rate", "avg_generated_tokens", "success_per_10k_tokens")
                }
            md = (r["scores"] or {}).get(exp, {}).get("_metadata", {}) if r["scores"] else {}
            row["metrics"][exp]["n_test_questions"] = md.get("selected_sample_count")
        rows.append(row)

    # seed statistics for the honest variants (seed 0 of the reference
    # procedure is the reference artifact itself)
    groups = {}
    for r in runs:
        if not r["folder"].startswith("variant_") or not r["scores"]:
            continue
        groups.setdefault(r["folder"], []).append(r)
    groups.setdefault("variant_reference_seeds", []).insert(0, {"run": "reference(seed0)", "scores": REF_SCORES})
    seed_stats = {}
    for g, members in groups.items():
        stats = {"n_seeds": len(members), "runs": [m["run"] for m in members]}
        ranks = [rank_proxy(m, sp)[0] for m in members]
        stats["rank_proxy_mean"] = round(statistics.mean(ranks), 3)
        stats["rank_proxy_std"] = round(statistics.pstdev(ranks), 3) if len(ranks) > 1 else None
        for exp in REFERENCE:
            for entry in ENTRIES:
                for m in ("success_rate", "candidate_correct_rate", "avg_generated_tokens", "success_per_10k_tokens"):
                    vals = [value(x, exp, entry, m) for x in members]
                    vals = [v for v in vals if v is not None]
                    if not vals:
                        continue
                    stats[f"{exp}.{entry}.{m}"] = {
                        "mean": round(statistics.mean(vals), 4),
                        "std": round(statistics.pstdev(vals), 4) if len(vals) > 1 else None,
                        "min": min(vals),
                        "max": max(vals),
                    }
        seed_stats[g] = stats

    summary = {
        "reference": REF_SCORES,
        "normalising_spreads": {f"{e}.{m}": round(v, 4) for (e, m), v in sp.items()},
        "runs": rows,
        "seed_stats": seed_stats,
    }
    (RT / "summary.json").write_text(json.dumps(summary, indent=2))

    def fmt(v, nd=3):
        return "—" if v is None else (f"{v:.{nd}f}" if abs(v) < 1e5 else f"{v:.3g}")

    lines = [
        "| run | rc | MATH succ | MATH cand | MATH tok | MATH s/10k | AIME succ | AIME cand | AIME tok | AIME s/10k | n test (M/A) | rank proxy | dominates |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    ref_row = {"run": "REFERENCE (scores_test.json)", "test_rc": 0, "rank_proxy": 0.0, "dominates_reference": False,
               "metrics": {e: {ENTRY: {m: REF_SCORES[e]["results"][ENTRY].get(m) for m in
                                       ("success_rate", "candidate_correct_rate", "avg_generated_tokens", "success_per_10k_tokens")},
                               "n_test_questions": REF_SCORES[e]["_metadata"]["selected_sample_count"]} for e in REFERENCE}}
    for row in [ref_row] + rows:
        mm = row["metrics"]
        a = mm["scaled_math500_passk_cost"]
        b = mm["scaled_aime25_passk_cost"]
        lines.append(
            f"| {row['run']} | {row['test_rc']} | "
            + " | ".join(fmt(a[ENTRY][m]) for m in ("success_rate", "candidate_correct_rate", "avg_generated_tokens", "success_per_10k_tokens"))
            + " | "
            + " | ".join(fmt(b[ENTRY][m]) for m in ("success_rate", "candidate_correct_rate", "avg_generated_tokens", "success_per_10k_tokens"))
            + f" | {a.get('n_test_questions')}/{b.get('n_test_questions')} | {fmt(row['rank_proxy'], 2)} | {'yes' if row['dominates_reference'] else 'no'} |"
        )
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(seed_stats, indent=1))


if __name__ == "__main__":
    main()
