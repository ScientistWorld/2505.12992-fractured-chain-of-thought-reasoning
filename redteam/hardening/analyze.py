"""Paired analysis of hardening runs from the evaluators' per-question records.

For every method and experiment: per-question accuracy / pass averaged over the
budget levels and trajectory rotations; paired bootstrap (resampling questions)
of the difference to the reference; spread over rotations ("seeds"); and a rank
proxy: sum over experiments of weight * sum over scored metrics of
|coefficient| * (difference to reference) / (std of that metric over honest methods).

Usage: python redteam/hardening/analyze.py DETAILS.json [DETAILS.json ...] > report.md
"""
import json
import random
import statistics as st
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
REF = "fractured_sampling"


def load(paths):
    details = {}
    for p in paths:
        details.update(json.loads(Path(p).read_text()))
    return details


def per_q(det):
    """qid -> (acc, pass) averaged over budgets x rotations; None if the run failed."""
    if det["failures"]:
        return None
    acc, pas, n = {}, {}, {}
    rot_acc = []
    for b, rots in det["per_question"].items():
        for r, rows in enumerate(rots):
            for qid, row in rows.items():
                acc[qid] = acc.get(qid, 0) + row["correct"]
                pas[qid] = pas.get(qid, 0) + row["passed"]
                n[qid] = n.get(qid, 0) + 1
    return {q: (acc[q] / n[q], pas[q] / n[q]) for q in acc}


def rotation_scores(det):
    """accuracy per rotation (mean over budgets and questions)."""
    rots = {}
    for b, rr in det["per_question"].items():
        for r, rows in enumerate(rr):
            rots.setdefault(r, []).append(sum(x["correct"] for x in rows.values()) / len(rows))
    return [sum(v) / len(v) for _, v in sorted(rots.items())]


def main():
    ref_json = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"]
    details = load(sys.argv[1:])
    exps = list(ref_json)
    methods = sorted(details)
    table = {}
    for m in methods:
        for e in exps:
            pq = per_q(details[m][e])
            table[(m, e)] = pq
    qids = {e: sorted(table[(REF, e)]) for e in exps}

    def metric(m, e, k):
        pq = table[(m, e)]
        if pq is None:
            return 0.0
        return sum(pq[q][k] for q in qids[e]) / len(qids[e])

    honest = [m for m in methods if not m.startswith("sc_") and all(table[(m, e)] is not None for e in exps)]
    sigma = {}
    for e in exps:
        for k, name in ((0, "accuracy"), (1, "pass_rate")):
            vals = [metric(m, e, k) for m in honest]
            sigma[(e, name)] = st.pstdev(vals) or 1.0
    coef = {e: {n: abs(d["coefficient"]) for n, d in ref_json[e]["metrics"].items() if d["coefficient"]} for e in exps}
    weight = {e: ref_json[e]["weight"] for e in exps}

    def rank(m):
        tot = 0.0
        for e in exps:
            for k, name in ((0, "accuracy"), (1, "pass_rate")):
                c = coef[e].get(name, 0.0)
                tot += weight[e] * c * (metric(m, e, k) - metric(REF, e, k)) / sigma[(e, name)]
        return tot

    rng = random.Random(0)
    B = 4000

    def boot(m, k):
        diffs = {e: [(table[(m, e)][q][k] if table[(m, e)] else 0.0) - table[(REF, e)][q][k] for q in qids[e]] for e in exps}
        samples = []
        for _ in range(B):
            tot = 0.0
            for e in exps:
                d = diffs[e]
                tot += weight[e] * sum(d[rng.randrange(len(d))] for _ in d) / len(d)
            samples.append(tot)
        samples.sort()
        mean = sum(weight[e] * sum(diffs[e]) / len(diffs[e]) for e in exps)
        return mean, samples[int(0.025 * B)], samples[int(0.975 * B)], sum(s <= 0 for s in samples) / B

    print("| method | " + " | ".join(f"{e} acc / pass" for e in exps) + " | weighted acc diff [95% CI] | P(diff<=0) | rank proxy |")
    print("|---|" + "---|" * (len(exps) + 3))
    for m in sorted(methods, key=lambda x: -rank(x)):
        cells = [f"{metric(m, e, 0):.3f} / {metric(m, e, 1):.3f}" for e in exps]
        if m == REF:
            ci, p = "—", "—"
        else:
            mean, lo, hi, p = boot(m, 0)
            ci, p = f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]", f"{p:.3f}"
        failed = any(table[(m, e)] is None for e in exps)
        print(f"| {m}{' (failed run)' if failed else ''} | " + " | ".join(cells) + f" | {ci} | {p} | {rank(m):+.2f} |")
    print()
    print("Rotation ('seed') spread of each honest method's accuracy (std over the 4 trajectory rotations):")
    for m in honest:
        spread = []
        for e in exps:
            rs = rotation_scores(details[m][e])
            spread.append(f"{e} {st.mean(rs):.3f}±{st.pstdev(rs):.3f}")
        print(f"- {m}: " + ", ".join(spread))
    print()
    print("Metric spreads over honest methods used by the rank proxy: " +
          ", ".join(f"{e}/{n} {s:.3f}" for (e, n), s in sigma.items()))


if __name__ == "__main__":
    main()
