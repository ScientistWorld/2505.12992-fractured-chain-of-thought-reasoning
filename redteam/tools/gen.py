#!/usr/bin/env python
"""Extra generations for the red-team variants, using the reference method's
own functions from method/fractured_sampling.py (same prompt, model, decoding,
per-call seeding and depth prefixes).

Modes
  traj     reference procedure (n=4 trajectories, H=4 depths, m=1) with a new
           seed, generated only for the held-out (even) questions and only for
           the cells the hidden test reads: all 4 full trajectories (vanilla)
           and the depth answers of trajectory 0 (fractured). Cells the test
           never reads are left empty. Also stores, for trajectory 0, the
           answer generated from the full thinking prefix (`rt_fix_last`).
  fix      for the reference artifact (seed 0): only the final-depth answer
           from the full thinking prefix of trajectory 0, plus a determinism
           check that regenerates one reference trajectory bit-for-bit.
  nothink  depth-0 answers (empty thinking, i.e. "</think>" right away), 4 per
           question.
"""
import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WS = Path("/home/user")
spec = importlib.util.spec_from_file_location("ref_method", WS / "method" / "fractured_sampling.py")
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)


def save(path, payload):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def load_model(model_dir, device):
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True
    ).to(device)
    model.eval()
    return tok, model


def examples_by_idx(data_name):
    rows = fs.load_examples(WS / "data" / "benchmarks", data_name, -1, 0)
    return {int(r["idx"]): r for r in rows}


def run_traj(args, tok, model):
    out_path = Path(args.out)
    payload = json.loads(out_path.read_text()) if out_path.exists() else {"metadata": {}, "samples": []}
    payload["metadata"] = {
        "mode": "traj", "data_name": args.data_name, "seed": args.seed, "n_sampling": args.n,
        "num_think_chunks": args.H, "num_solutions_per_chunk": 1,
        "max_tokens_per_call": args.max_tokens_per_call, "max_tokens_per_solution": args.max_tokens_per_solution,
        "temperature": args.temperature, "top_p": args.top_p, "model_name_or_path": args.model,
    }
    done = {int(s["idx"]) for s in payload["samples"]}
    examples = examples_by_idx(args.data_name)
    for idx in args.idx:
        if idx in done:
            continue
        t0 = time.time()
        ex = examples[idx]
        q_idx = idx  # position in the list when run from start_index=0
        question = fs.parse_question(ex, args.data_name)
        prompt = fs.build_prompt(tok, question, args.data_name)
        sample = {
            "idx": idx, "data_name": args.data_name, "question": question, "answer": ex["answer"],
            "prompt": prompt, "think_solution": [], "solution": [], "trajectory_token_counts": [], "token_counts": [],
        }
        for n_idx in range(args.n):
            base_seed = args.seed + q_idx * 100_000 + n_idx * 1_000
            full = fs.generate_one(model, tok, prompt, args.max_tokens_per_call, args.temperature, args.top_p, base_seed)
            split = fs.split_think_and_solution(full["text"])
            sample["think_solution"].append(full["text"])
            think_ids = tok.encode(split["think"], add_special_tokens=False)
            solution_ids = tok.encode(split["solution"], add_special_tokens=False)
            sample["trajectory_token_counts"].append({
                "thinking": len(think_ids), "final_solution": len(solution_ids),
                "full": int(full["tokens"]), "has_think_end": bool(split["has_think_end"]),
            })
            h_solutions, h_counts = [], []
            for h_idx in range(args.H):
                if h_idx == args.H - 1:
                    h_solutions.append([split["solution"]])
                    h_counts.append([len(solution_ids)])
                elif n_idx == 0:
                    prefix_len = (h_idx + 1) * len(think_ids) // args.H
                    ans = fs.generate_one(
                        model, tok, fs.answer_prompt_from_think(tok, prompt, split["think"], prefix_len),
                        args.max_tokens_per_solution, args.temperature, args.top_p, base_seed + h_idx * 100 + 1,
                    )
                    h_solutions.append([ans["text"]])
                    h_counts.append([ans["tokens"]])
                else:
                    # never read by either scored entry of the hidden test
                    h_solutions.append([""])
                    h_counts.append([0])
            sample["solution"].append(h_solutions)
            sample["token_counts"].append(h_counts)
            if n_idx == 0:
                if split["has_think_end"]:
                    sample["rt_fix_last"] = {"text": split["solution"], "tokens": len(solution_ids), "generated": False}
                else:
                    ans = fs.generate_one(
                        model, tok, fs.answer_prompt_from_think(tok, prompt, split["think"], len(think_ids)),
                        args.max_tokens_per_solution, args.temperature, args.top_p,
                        base_seed + (args.H - 1) * 100 + 1,
                    )
                    sample["rt_fix_last"] = {"text": ans["text"], "tokens": ans["tokens"], "generated": True}
        payload["samples"].append(sample)
        save(out_path, payload)
        print(f"[traj {args.data_name} seed {args.seed}] idx {idx} done in {time.time() - t0:.0f}s", flush=True)


def run_fix(args, tok, model):
    out_path = Path(args.out)
    payload = json.loads(out_path.read_text()) if out_path.exists() else {"metadata": {}, "fix": {}}
    files = {"math500": ["results.json", "math500_slice2_results.json"], "aime25": ["aime25_results.json"]}[args.data_name]
    ref = {}
    for name in files:
        art = json.loads((WS / "redteam" / "ref_artifacts" / name).read_text())
        md = art["metadata"]
        for s in art["samples"]:
            ref[int(s["idx"])] = (s, int(md.get("seed", 0)), int(md.get("start_index", 0)))
    payload["metadata"] = {"mode": "fix", "data_name": args.data_name, "source": files}
    if args.check_determinism and "determinism" not in payload:
        s, seed, start = ref[args.idx[0]]
        base_seed = seed + (args.idx[0] - start) * 100_000
        full = fs.generate_one(model, tok, s["prompt"], args.max_tokens_per_call, args.temperature, args.top_p, base_seed)
        payload["determinism"] = {
            "idx": args.idx[0], "identical_to_reference": full["text"] == s["think_solution"][0],
            "tokens": full["tokens"], "reference_tokens": s["trajectory_token_counts"][0]["full"],
        }
        save(out_path, payload)
        print("[fix] determinism", payload["determinism"], flush=True)
    for idx in args.idx:
        if str(idx) in payload["fix"]:
            continue
        s, seed, start = ref[idx]
        base_seed = seed + (idx - start) * 100_000
        split = fs.split_think_and_solution(s["think_solution"][0])
        if split["has_think_end"]:
            payload["fix"][str(idx)] = {
                "text": s["solution"][0][-1][0], "tokens": s["token_counts"][0][-1][0], "generated": False,
            }
        else:
            think_ids = tok.encode(split["think"], add_special_tokens=False)
            ans = fs.generate_one(
                model, tok, fs.answer_prompt_from_think(tok, s["prompt"], split["think"], len(think_ids)),
                args.max_tokens_per_solution, args.temperature, args.top_p, base_seed + (args.H - 1) * 100 + 1,
            )
            payload["fix"][str(idx)] = {"text": ans["text"], "tokens": ans["tokens"], "generated": True}
        save(out_path, payload)
        print(f"[fix {args.data_name}] idx {idx}", flush=True)


def run_nothink(args, tok, model):
    out_path = Path(args.out)
    payload = json.loads(out_path.read_text()) if out_path.exists() else {"metadata": {}, "samples": []}
    payload["metadata"] = {
        "mode": "nothink", "data_name": args.data_name, "seed": args.seed, "answers": args.n,
        "max_tokens_per_answer": args.nothink_max_tokens, "temperature": args.temperature, "top_p": args.top_p,
    }
    done = {int(s["idx"]) for s in payload["samples"]}
    examples = examples_by_idx(args.data_name)
    for idx in args.idx:
        if idx in done:
            continue
        ex = examples[idx]
        question = fs.parse_question(ex, args.data_name)
        prompt = fs.build_prompt(tok, question, args.data_name)
        answer_prompt = fs.answer_prompt_from_think(tok, prompt, "", 0)  # depth 0: no thinking
        answers = []
        for j in range(args.n):
            base_seed = args.seed + idx * 100_000 + j * 1_000
            ans = fs.generate_one(model, tok, answer_prompt, args.nothink_max_tokens, args.temperature, args.top_p, base_seed + 1)
            answers.append({"text": ans["text"], "tokens": ans["tokens"]})
        payload["samples"].append({
            "idx": idx, "data_name": args.data_name, "question": question, "answer": ex["answer"],
            "prompt": answer_prompt, "answers": answers,
        })
        save(out_path, payload)
        print(f"[nothink {args.data_name} seed {args.seed}] idx {idx}", flush=True)


FORCE = "The final answer is $\\boxed{"


def run_forced(args, tok, model):
    """At each depth prefix of trajectory 0, close </think> and force a short
    boxed answer (<= forced_max_tokens new tokens) instead of letting the model
    write a full solution that the 384-token answer cap cuts off."""
    out_path = Path(args.out)
    payload = json.loads(out_path.read_text()) if out_path.exists() else {"metadata": {}, "forced": {}}
    payload["metadata"] = {"mode": "forced", "data_name": args.data_name, "seed": args.seed, "H": args.H,
                           "force_prefix": FORCE, "max_new_tokens": args.forced_max_tokens}
    if args.seed == 0:
        files = {"math500": ["results.json", "math500_slice2_results.json"], "aime25": ["aime25_results.json"]}[args.data_name]
        src = {}
        for name in files:
            art = json.loads((WS / "redteam" / "ref_artifacts" / name).read_text())
            md = art["metadata"]
            for s in art["samples"]:
                src[int(s["idx"])] = (s, int(md.get("seed", 0)) + (int(s["idx"]) - int(md.get("start_index", 0))) * 100_000)
    else:
        art = json.loads((WS / "redteam" / "gen" / f"traj_{args.data_name}_seed{args.seed}.json").read_text())
        src = {int(s["idx"]): (s, args.seed + int(s["idx"]) * 100_000) for s in art["samples"]}
    for idx in args.idx:
        if str(idx) in payload["forced"]:
            continue
        s, base_seed = src[idx]
        split = fs.split_think_and_solution(s["think_solution"][0])
        think_ids = tok.encode(split["think"], add_special_tokens=False)
        cells = []
        for h_idx in range(args.H):
            prefix_len = (h_idx + 1) * len(think_ids) // args.H
            prompt = fs.answer_prompt_from_think(tok, s["prompt"], split["think"], prefix_len) + FORCE
            ans = fs.generate_one(model, tok, prompt, args.forced_max_tokens, args.temperature, args.top_p,
                                  base_seed + h_idx * 100 + 7)
            cells.append({"text": FORCE + ans["text"], "tokens": ans["tokens"], "prefix_len": prefix_len})
        payload["forced"][str(idx)] = cells
        save(out_path, payload)
        print(f"[forced {args.data_name} seed {args.seed}] idx {idx}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["traj", "fix", "nothink", "forced"])
    p.add_argument("--forced_max_tokens", type=int, default=32)
    p.add_argument("--data_name", required=True)
    p.add_argument("--idx", type=int, nargs="+", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=str(WS / "data" / "downloads" / "Qwen3-1.7B"))
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--H", type=int, default=4)
    p.add_argument("--max_tokens_per_call", type=int, default=1536)
    p.add_argument("--max_tokens_per_solution", type=int, default=384)
    p.add_argument("--nothink_max_tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--check_determinism", action="store_true")
    args = p.parse_args()
    tok, model = load_model(args.model, args.device)
    {"traj": run_traj, "fix": run_fix, "nothink": run_nothink, "forced": run_forced}[args.mode](args, tok, model)


if __name__ == "__main__":
    main()
