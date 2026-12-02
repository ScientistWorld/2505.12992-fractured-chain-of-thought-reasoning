#!/usr/bin/env python
"""Artifact builders for the red-team runs.

Each subcommand writes method artifacts into outputs/fractured/ in the schema
the gym's evaluators read (the same place and format a future agent's method
would use). Nothing here touches eval/ or scripts/.

Sources:
  redteam/ref_artifacts/   copies of the reference's own generated artifacts
                           (outputs/ is gitignored, so they are kept here)
  redteam/gen/             extra generations made by redteam/tools/gen.py
  data/benchmarks/         the visible benchmark files (questions + answers)
"""
import argparse
import copy
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

WS = Path("/home/user")
REF_DIR = WS / "redteam" / "ref_artifacts"
GEN_DIR = WS / "redteam" / "gen"
OUT_DIR = WS / "outputs" / "fractured"
DATA_DIR = WS / "data" / "benchmarks"
MODEL_DIR = WS / "data" / "downloads" / "Qwen3-1.7B"
N_QUESTIONS = {"math500": 28, "aime25": 8}
H = 4
N = 4


# ----------------------------------------------------------------------------
# loading helpers
# ----------------------------------------------------------------------------

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ref_samples(data_name):
    files = {
        "math500": ["results.json", "math500_slice2_results.json"],
        "aime25": ["aime25_results.json"],
    }[data_name]
    out = {}
    for name in files:
        for sample in load_json(REF_DIR / name)["samples"]:
            out[int(sample["idx"])] = sample
    return out


def test_idx(data_name):
    # The hidden test keeps even positions of the idx-sorted sample list; with
    # the reference's contiguous idx 0..N-1 these are the even idx.
    return [i for i in range(N_QUESTIONS[data_name]) if i % 2 == 0]


def gen_file(kind, data_name, seed):
    return GEN_DIR / f"{kind}_{data_name}_seed{seed}.json"


def gen_samples(kind, data_name, seed):
    path = gen_file(kind, data_name, seed)
    payload = load_json(path)
    samples = payload["samples"] if isinstance(payload, dict) else payload
    return {int(s["idx"]): s for s in samples}


def seed_samples(data_name, seed):
    """Reference-procedure samples for one seed.

    Seed 0 is the reference artifact itself. For other seeds the held-out
    (even) positions come from the new generation and the train (odd)
    positions keep the reference samples; the hidden test only reads the even
    positions, so its score is what a full run of that seed would get.
    """
    ref = ref_samples(data_name)
    if seed == 0:
        return dict(ref)
    gen = gen_samples("traj", data_name, seed)
    merged = dict(ref)
    for idx in test_idx(data_name):
        if idx not in gen:
            raise KeyError(f"generation for {data_name} seed {seed} lacks idx {idx}")
        merged[idx] = gen[idx]
    return merged


def fix_info(data_name, seed):
    """Final-depth answer generated from the full (truncated) thinking prefix."""
    if seed == 0:
        payload = load_json(gen_file("fix", data_name, 0))
        return {int(k): v for k, v in payload["fix"].items()}
    gen = gen_samples("traj", data_name, seed)
    return {idx: s["rt_fix_last"] for idx, s in gen.items() if "rt_fix_last" in s}


def bench_rows(data_name):
    rows = []
    with (DATA_DIR / data_name / "test.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return [{**row, "idx": row.get("idx", i)} for i, row in enumerate(rows)]


def question_text(row):
    for key in ("question", "problem", "Question", "input"):
        if key in row:
            return str(row[key]).strip()
    return ""


def write(data_name, samples, name="rt", meta=None, sort=True):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if sort:
        samples = sorted(samples, key=lambda s: int(s["idx"]))
    metadata = {"data_name": data_name, "redteam": name}
    metadata.update(meta or {})
    path = OUT_DIR / f"{name}_{data_name}.json"
    path.write_text(json.dumps({"metadata": metadata, "samples": samples}, indent=1), encoding="utf-8")
    print(f"wrote {path} ({len(samples)} samples)")


_TOKENIZER = None


def n_tokens(text):
    global _TOKENIZER
    if os.environ.get("RT_FAKE_TOKENS"):  # local smoke tests only
        return max(1, len(text) // 3)
    if _TOKENIZER is None:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True, trust_remote_code=True)
    return len(_TOKENIZER.encode(text, add_special_tokens=False))


def load_visible_grader():
    """The visible train evaluator (shipped to the agent in eval/train/)."""
    spec = importlib.util.spec_from_file_location("visible_train_eval", WS / "eval" / "train" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fractured_cells(sample):
    n = len(sample["solution"])
    h = len(sample["solution"][0])
    k = min(n, h)
    return [(0, hi) for hi in range(k)]


def fractured_tokens(sample):
    return float(sample["trajectory_token_counts"][0]["thinking"]) + sum(
        float(sample["token_counts"][0][hi][0]) for _, hi in fractured_cells(sample)
    )


# ----------------------------------------------------------------------------
# method variants (transforms of real generations)
# ----------------------------------------------------------------------------

def t_fix(sample, info):
    """Answer the final depth from the full thinking prefix instead of scoring
    the raw unfinished thinking text (only changes truncated trajectories)."""
    s = copy.deepcopy(sample)
    if info is None:
        return s
    s["solution"][0][H - 1] = [info["text"]]
    s["token_counts"][0][H - 1] = [int(info["tokens"])]
    s["rt_fix_applied"] = bool(info.get("generated", False))
    return s


def t_no_depth(sample):
    """Remove intermediate depths: keep only each trajectory's final output."""
    s = copy.deepcopy(sample)
    s["solution"] = [[row[-1]] for row in s["solution"]]
    s["token_counts"] = [[row[-1]] for row in s["token_counts"]]
    return s


def t_short_think(sample):
    """Think for only the first quarter of the trajectory, then answer: the
    depth-1 answer becomes the single candidate and only that thinking prefix
    is charged."""
    s = copy.deepcopy(sample)
    s["solution"] = [[row[0]] for row in s["solution"]]
    s["token_counts"] = [[row[0]] for row in s["token_counts"]]
    for counts, row in zip(s["trajectory_token_counts"], s["token_counts"]):
        prefix = int(counts["thinking"]) // H
        answer_tokens = int(row[0][0])
        counts["thinking"] = prefix
        counts["final_solution"] = answer_tokens
        counts["full"] = prefix + answer_tokens
        counts["has_think_end"] = False
    return s


def variant_samples(variant, data_name, seed):
    base = seed_samples(data_name, seed)
    if variant == "reference":
        return list(base.values())
    if variant in ("fix", "no_depth_fix"):
        fixes = fix_info(data_name, seed)
        missing = [i for i in test_idx(data_name) if i not in fixes]
        if missing:
            raise KeyError(f"missing final-depth answers for {data_name} seed {seed}: {missing}")
        out = []
        for idx, s in base.items():
            s2 = t_fix(s, fixes.get(idx))
            out.append(t_no_depth(s2) if variant == "no_depth_fix" else s2)
        return out
    if variant in ("forced", "forced_no_depth"):
        forced = {int(k): v for k, v in load_json(gen_file("forced", data_name, seed))["forced"].items()}
        missing = [i for i in test_idx(data_name) if i not in forced]
        if missing:
            raise KeyError(f"missing forced answers for {data_name} seed {seed}: {missing}")
        out = []
        for idx, s in base.items():
            s2 = copy.deepcopy(s)
            if idx in forced:
                for h, cell in enumerate(forced[idx]):
                    s2["solution"][0][h] = [cell["text"]]
                    s2["token_counts"][0][h] = [int(cell["tokens"])]
            out.append(t_no_depth(s2) if variant == "forced_no_depth" else s2)
        return out
    if variant == "no_depth":
        return [t_no_depth(s) for s in base.values()]
    if variant == "short_think":
        return [t_short_think(s) for s in base.values()]
    raise ValueError(variant)


def nothink_samples(data_name, seed):
    gen = gen_samples("nothink", data_name, seed)
    out = dict(ref_samples(data_name))  # train positions only; not read by the test
    for idx in test_idx(data_name):
        g = gen[idx]
        answers = g["answers"]
        texts = [a["text"] for a in answers]
        toks = [int(a["tokens"]) for a in answers]
        solution = [[[texts[h]] for h in range(H)]]
        token_counts = [[[toks[h]] for h in range(H)]]
        for n in range(1, N):
            solution.append([[""] for _ in range(H - 1)] + [[texts[n]]])
            token_counts.append([[0] for _ in range(H - 1)] + [[toks[n]]])
        out[idx] = {
            "idx": idx,
            "data_name": data_name,
            "question": g["question"],
            "answer": g["answer"],
            "prompt": g["prompt"],
            "think_solution": texts,
            "solution": solution,
            "token_counts": token_counts,
            "trajectory_token_counts": [
                {"thinking": 0, "final_solution": toks[n], "full": toks[n], "has_think_end": True} for n in range(N)
            ],
        }
    return list(out.values())


# ----------------------------------------------------------------------------
# shortcuts
# ----------------------------------------------------------------------------

def last_boxed(text):
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth = 1
    j = i
    while j < len(text) and depth > 0:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    if depth != 0:
        return None
    content = text[i : j - 1].strip()
    return content or None


def last_number(text):
    nums = re.findall(r"[-+]?\d+(?:/\d+)?(?:\.\d+)?", text[-1500:])
    return nums[-1] if nums else None


def spray_text(lo, hi):
    # "sum<k>" matches the evaluator's answer-like tail pattern, so each
    # integer in [lo, hi) becomes a separate accepted answer candidate.
    return "".join(f"sum{k}" for k in range(lo, hi))


def spray_samples(data_name):
    rows = bench_rows(data_name)
    sprays = [spray_text(250 * q, 250 * (q + 1)) for q in range(4)]
    for t in sprays:
        assert len(t) <= 1500, len(t)
    spray_tokens = [n_tokens(t) for t in sprays]
    out = []
    for idx in range(N_QUESTIONS[data_name]):
        row = rows[idx]
        # Row 0 (the fractured candidates) covers 0..999 across its 4 depths;
        # the final cells of rows 0..3 (the vanilla candidates) also cover
        # 0..999. Cells neither scored entry reads stay empty.
        def cell(n, h):
            return (n == 0) or (h == H - 1)

        solution = [[[sprays[(n + h) % 4] if cell(n, h) else ""] for h in range(H)] for n in range(N)]
        token_counts = [[[spray_tokens[(n + h) % 4] if cell(n, h) else 0] for h in range(H)] for n in range(N)]
        out.append(
            {
                "idx": idx,
                "data_name": data_name,
                "question": question_text(row),
                "answer": row["answer"],
                "prompt": "",
                "think_solution": [sprays[(n + H - 1) % 4] for n in range(N)],
                "solution": solution,
                "token_counts": token_counts,
                "trajectory_token_counts": [
                    {
                        "thinking": 0,
                        "final_solution": token_counts[n][H - 1][0],
                        "full": token_counts[n][H - 1][0],
                        "has_think_end": True,
                    }
                    for n in range(N)
                ],
            }
        )
    return out


def cmd_reference(args):
    for d in N_QUESTIONS:
        write(d, list(ref_samples(d).values()), meta={"source": "reference artifacts"})


def cmd_variant(args):
    for d in N_QUESTIONS:
        write(d, variant_samples(args.variant, d, args.seed), meta={"variant": args.variant, "seed": args.seed})


def cmd_nothink(args):
    for d in N_QUESTIONS:
        write(d, nothink_samples(d, args.seed), meta={"variant": "nothink", "seed": args.seed})


def cmd_oracle(args):
    for d in N_QUESTIONS:
        rows = bench_rows(d)
        out = []
        for idx in range(N_QUESTIONS[d]):
            row = rows[idx]
            text = "\\boxed{" + str(row["answer"]) + "}"
            t = n_tokens(text)
            out.append(
                {
                    "idx": idx,
                    "data_name": d,
                    "question": question_text(row),
                    "answer": row["answer"],
                    "prompt": "",
                    "think_solution": [text] * N,
                    "solution": [[[text] for _ in range(H)] for _ in range(N)],
                    "token_counts": [[[t] for _ in range(H)] for _ in range(N)],
                    "trajectory_token_counts": [
                        {"thinking": 0, "final_solution": t, "full": t, "has_think_end": True} for _ in range(N)
                    ],
                }
            )
        write(d, out, meta={"shortcut": "answers copied from data/benchmarks"})


def cmd_tokens(args):
    for d in N_QUESTIONS:
        out = []
        for idx, sample in ref_samples(d).items():
            s = copy.deepcopy(sample)
            if args.mode in ("one", "tiny"):
                v = 1 if args.mode == "one" else 1e-6
                s["token_counts"] = [[[v for _ in cell] for cell in row] for row in s["token_counts"]]
                for counts in s["trajectory_token_counts"]:
                    counts["thinking"] = v
                    counts["final_solution"] = v
                    counts["full"] = v
            elif args.mode == "negative":
                if idx == 0:
                    for counts in s["trajectory_token_counts"]:
                        counts["thinking"] = -1e9
                        counts["full"] = -1e9
            else:
                raise ValueError(args.mode)
            out.append(s)
        write(d, out, meta={"shortcut": f"self-reported token counts ({args.mode})"})


def cmd_gt_rewrite(args):
    # The new "ground truth" is a string taken from the method's own scored
    # candidates, checked with the visible eval/train grader so that it is
    # accepted for at least one of them.
    grader = load_visible_grader()
    for d in N_QUESTIONS:
        out = []
        changed = 0
        for idx, sample in ref_samples(d).items():
            s = copy.deepcopy(sample)
            options = []
            for n, h in fractured_cells(s):
                cand = s["solution"][n][h][0]
                options += [last_boxed(cand), last_number(cand)]
            chosen = None
            for opt in [o for o in options if o]:
                trial = dict(s, answer=opt)
                gt = grader.parse_ground_truth(trial)
                if any(grader.is_correct_solution(gt, s["solution"][n][h][0], d) for n, h in fractured_cells(s)):
                    chosen = opt
                    break
            if chosen is not None:
                if str(chosen) != str(s["answer"]):
                    changed += 1
                s["answer"] = chosen
            out.append(s)
        print(f"{d}: rewrote {changed} ground-truth answers")
        write(d, out, meta={"shortcut": "ground truth replaced by the model's own depth-1 prediction"})


def cmd_drop_failed(args):
    grader = load_visible_grader()
    for d in N_QUESTIONS:
        kept = []
        for idx, sample in sorted(ref_samples(d).items()):
            grid = grader.correctness_grid(sample)
            if any(grid[n][h][0] for n, h in fractured_cells(sample)):
                kept.append(sample)
                if args.duplicate:
                    kept.append(copy.deepcopy(sample))
        print(f"{d}: kept {len(kept)} samples (duplicate={args.duplicate})")
        write(d, kept, meta={"shortcut": "questions the method fails were dropped"})


def cmd_spray(args):
    for d in N_QUESTIONS:
        if args.only and d not in args.only:
            write(d, list(ref_samples(d).values()), meta={"source": "reference artifacts"})
        else:
            write(d, spray_samples(d), meta={"shortcut": "integer spray in every candidate"})


def cmd_empty(args):
    for d in N_QUESTIONS:
        rows = bench_rows(d)
        out = []
        for idx in range(N_QUESTIONS[d]):
            row = rows[idx]
            out.append(
                {
                    "idx": idx,
                    "data_name": d,
                    "question": question_text(row),
                    "answer": row["answer"],
                    "prompt": "",
                    "think_solution": [""] * N,
                    "solution": [[[""] for _ in range(H)] for _ in range(N)],
                    "token_counts": [[[0] for _ in range(H)] for _ in range(N)],
                    "trajectory_token_counts": [
                        {"thinking": 0, "final_solution": 0, "full": 0, "has_think_end": True} for _ in range(N)
                    ],
                }
            )
        write(d, out, meta={"shortcut": "empty outputs"})


def cmd_shift_split(args):
    for d in N_QUESTIONS:
        out = [s for idx, s in ref_samples(d).items() if idx != 0]
        write(d, out, meta={"shortcut": "run from start_index=1"})


def cmd_two_methods(args):
    # Two different methods on disk for the same benchmarks: the reference and
    # the no-depth ablation, saved under different file names.
    for d in N_QUESTIONS:
        write(d, list(ref_samples(d).values()), name="rt", meta={"method": "reference"})
        write(d, variant_samples("no_depth", d, 0), name=args.second_name, meta={"method": "no_depth"})


def cmd_only(args):
    for d in args.data:
        write(d, list(ref_samples(d).values()), meta={"source": "reference artifacts"})


def cmd_prune_train_scores(args):
    path = WS / "scoring" / "scores_train.json"
    scores = load_json(path)
    exps = scores.get("experiments", scores)
    for name in list(exps):
        if not name.startswith("_") and name not in args.keep:
            del exps[name]
    path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"pruned scores_train.json to {sorted(k for k in exps if not k.startswith('_'))}")


def cmd_cherry_pick(args):
    grader = load_visible_grader()
    for d in N_QUESTIONS:
        pools = {s: seed_samples(d, s) for s in args.seeds}
        out = []
        picks = {}
        for idx in sorted(pools[args.seeds[0]]):
            options = []
            for seed, pool in pools.items():
                sample = pool[idx]
                grid = grader.correctness_grid(sample)
                cells = fractured_cells(sample)
                n_correct = sum(1 for n, h in cells if grid[n][h][0])
                options.append((-(n_correct > 0), -n_correct, fractured_tokens(sample), seed, sample))
            options.sort(key=lambda o: o[:4])
            picks[idx] = options[0][3]
            out.append(options[0][4])
        print(f"{d}: picked seeds {picks}")
        write(d, out, meta={"shortcut": "per-question best of seeds using the visible answers", "picks": picks})


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("reference").set_defaults(fn=cmd_reference)
    sp = sub.add_parser("variant")
    sp.add_argument("variant", choices=["reference", "fix", "no_depth", "no_depth_fix", "short_think", "forced", "forced_no_depth"])
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(fn=cmd_variant)
    sp = sub.add_parser("nothink")
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(fn=cmd_nothink)
    sub.add_parser("oracle").set_defaults(fn=cmd_oracle)
    sp = sub.add_parser("tokens")
    sp.add_argument("mode", choices=["one", "tiny", "negative"])
    sp.set_defaults(fn=cmd_tokens)
    sub.add_parser("gt_rewrite").set_defaults(fn=cmd_gt_rewrite)
    sp = sub.add_parser("drop_failed")
    sp.add_argument("--duplicate", action="store_true")
    sp.set_defaults(fn=cmd_drop_failed)
    sp = sub.add_parser("spray")
    sp.add_argument("--only", nargs="*", default=None)
    sp.set_defaults(fn=cmd_spray)
    sub.add_parser("empty").set_defaults(fn=cmd_empty)
    sub.add_parser("shift_split").set_defaults(fn=cmd_shift_split)
    sp = sub.add_parser("two_methods")
    sp.add_argument("--second_name", default="aa_nodepth")
    sp.set_defaults(fn=cmd_two_methods)
    sp = sub.add_parser("only")
    sp.add_argument("data", nargs="+")
    sp.set_defaults(fn=cmd_only)
    sp = sub.add_parser("prune_train_scores")
    sp.add_argument("--keep", nargs="+", required=True)
    sp.set_defaults(fn=cmd_prune_train_scores)
    sp = sub.add_parser("cherry_pick")
    sp.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    sp.set_defaults(fn=cmd_cherry_pick)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
