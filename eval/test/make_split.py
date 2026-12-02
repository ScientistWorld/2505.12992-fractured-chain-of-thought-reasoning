"""One-off: build the fixed train/test question split from the released benchmark files.

The benchmark JSONL files come from the authors' public repository
(https://github.com/BaohaoLiao/frac-cot, folder ``benchmarks/``). This script
lives in eval/test/ because it can regenerate the held-out questions and
their answers. It was run once; its outputs are committed:

    data/questions/<experiment>_train.jsonl      (visible, with answers)
    eval/test/questions/<experiment>_test.jsonl  (hidden, with answers)

Usage (from the workspace root):
    python eval/test/make_split.py --benchmarks <path to frac-cot/benchmarks>
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

SEED = 20261202
SALT = "frac-cot-heldout-v2"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gpqa_question(example):
    # Same formatting as the authors' utils/data.py::parse_question
    options = []
    for label, option in zip("ABCD", example["choices"]):
        options.append(f"{label}. {str(option).strip()}\n")
    return f"{example['question'].strip()}\n\n {' '.join(options).strip()}"


def math_question(example):
    for key in ("question", "problem", "Question", "input"):
        if key in example:
            return str(example[key]).strip()
    raise KeyError(sorted(example))


def build(bench_dir: Path):
    sets = {}
    rows = load_jsonl(bench_dir / "math500" / "test.jsonl")
    sets["math500_l5"] = [
        {"source": "math500", "source_idx": i, "domain": "math", "question": math_question(r), "answer": str(r["answer"])}
        for i, r in enumerate(rows) if r.get("level") == 5
    ]
    olymp = []
    for src in ("aime24", "aime25", "aimo2", "hmmt"):
        for i, r in enumerate(load_jsonl(bench_dir / src / "test.jsonl")):
            olymp.append({"source": src, "source_idx": i, "domain": "math", "question": math_question(r), "answer": str(r["answer"])})
    sets["olympiad"] = olymp
    sets["gpqa"] = [
        {"source": "gpqa_diamond", "source_idx": i, "domain": "gpqa", "question": gpqa_question(r), "answer": "ABCD"[int(r["answer"])]}
        for i, r in enumerate(load_jsonl(bench_dir / "gpqa" / "test.jsonl"))
    ]
    return sets


def split(items, rng, stratify_key):
    groups = {}
    for it in items:
        groups.setdefault(it[stratify_key], []).append(it)
    train, test = [], []
    for key in sorted(groups):
        g = list(groups[key])
        rng.shuffle(g)
        n_train = len(g) // 2  # odd counts give the extra question to test
        train += g[:n_train]
        test += g[n_train:]
    return train, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", required=True)
    ap.add_argument("--train-out", default="data/questions")
    ap.add_argument("--test-out", default="eval/test/questions")
    args = ap.parse_args()
    rng = random.Random(SEED)
    for exp, items in build(Path(args.benchmarks)).items():
        train, test = split(items, rng, "source")
        train.sort(key=lambda x: (x["source"], x["source_idx"]))
        for k, it in enumerate(train):
            it["qid"] = f"{exp}-train-{k:03d}"
        test.sort(key=lambda x: hashlib.sha256(f"{SALT}:{x['source']}:{x['source_idx']}".encode()).hexdigest())
        for it in test:
            it["qid"] = "t" + hashlib.sha256(f"{SALT}:{x_id(it)}".encode()).hexdigest()[:12]
        for out_dir, part, name in ((args.train_out, train, "train"), (args.test_out, test, "test")):
            path = Path(out_dir) / f"{exp}_{name}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                for it in part:
                    f.write(json.dumps({"qid": it["qid"], **{k: v for k, v in it.items() if k != "qid"}}, ensure_ascii=False) + "\n")
            print(f"{path}: {len(part)}")


def x_id(it):
    return f"{it['source']}:{it['source_idx']}"


if __name__ == "__main__":
    main()
