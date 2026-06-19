import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_examples(data_dir: Path, data_name: str, num_samples: int, start_index: int = 0) -> List[Dict[str, Any]]:
    if data_name.startswith("math500_level"):
        level = int(data_name[-1])
        rows = [row for row in load_jsonl(data_dir / "math500" / "test.jsonl") if row.get("level") == level]
    else:
        rows = list(load_jsonl(data_dir / data_name / "test.jsonl"))
    rows = [{**row, "idx": row.get("idx", i)} for i, row in enumerate(rows)]
    rows = sorted(rows, key=lambda x: x["idx"])
    if start_index < 0:
        raise ValueError("--start_index must be non-negative")
    rows = rows[start_index:]
    return rows if num_samples < 0 else rows[:num_samples]


def parse_question(example: Dict[str, Any], data_name: str) -> str:
    if data_name == "gpqa":
        choices = [f"{label}. {choice}" for label, choice in zip("ABCD", example["choices"])]
        return f"{example['question'].strip()}\n\n" + "\n".join(choices)
    for key in ("question", "problem", "Question", "input"):
        if key in example:
            return str(example[key]).strip()
    raise KeyError(f"Could not find a question field in example keys: {sorted(example)}")


def build_prompt(tokenizer: Any, question: str, data_name: str) -> str:
    if data_name == "gpqa":
        content = (
            "Answer the following multiple choice question. The last line of your response "
            "should be of the following format: 'ANSWER: $LETTER' where LETTER is one of ABCD. "
            "Think step by step before answering.\n\nQuestion: "
            + question
        )
        messages = [{"role": "user", "content": content}]
    else:
        messages = [
            {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
            {"role": "user", "content": "Question: " + question},
        ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if "<think>" not in prompt:
        prompt += "<think>\n"
    return prompt


def generate_one(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    do_sample = temperature > 0
    with torch.no_grad():
        output_ids = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            pad_token_id=tokenizer.eos_token_id,
        )[0]
    new_ids = output_ids[encoded["input_ids"].shape[-1] :]
    return {
        "text": tokenizer.decode(new_ids, skip_special_tokens=False),
        "tokens": int(new_ids.numel()),
    }


def split_think_and_solution(text: str) -> Dict[str, str]:
    if "</think>" in text:
        think, solution = text.split("</think>", 1)
        return {"think": think, "solution": solution, "has_think_end": True}
    return {"think": text, "solution": text, "has_think_end": False}


def answer_prompt_from_think(tokenizer: Any, prompt: str, think_text: str, token_prefix_len: int) -> str:
    think_ids = tokenizer.encode(think_text, add_special_tokens=False)
    prefix_ids = think_ids[:token_prefix_len]
    return prompt + tokenizer.decode(prefix_ids, skip_special_tokens=False) + "</think>\n\n"


def write_payload(output_file: Path, metadata: Dict[str, Any], samples: List[Dict[str, Any]]) -> None:
    tmp_file = output_file.with_suffix(output_file.suffix + ".tmp")
    with tmp_file.open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "samples": samples}, f, indent=2)
    os.replace(tmp_file, output_file)


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_file = out_dir / args.output_name

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
        local_files_only=True,
    )
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()

    metadata = {
        "model_name_or_path": args.model_name_or_path,
        "data_name": args.data_name,
        "num_test_sample": args.num_test_sample,
        "start_index": args.start_index,
        "n_sampling": args.n_sampling,
        "num_think_chunks": args.num_think_chunks,
        "num_solutions_per_chunk": args.num_solutions_per_chunk,
        "max_tokens_per_call": args.max_tokens_per_call,
        "max_tokens_per_solution": args.max_tokens_per_solution,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
    }

    examples = load_examples(Path(args.data_dir), args.data_name, args.num_test_sample, args.start_index)
    samples: List[Dict[str, Any]] = []
    if args.resume and output_file.exists():
        with output_file.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        samples = existing["samples"] if isinstance(existing, dict) and "samples" in existing else existing
        print(f"Resuming from {output_file} with {len(samples)} completed samples")
    completed_idxs = {sample["idx"] for sample in samples}

    for q_idx, example in enumerate(tqdm(examples, desc="fractured sampling")):
        if example["idx"] in completed_idxs:
            continue
        question = parse_question(example, args.data_name)
        prompt = build_prompt(tokenizer, question, args.data_name)
        sample = {
            "idx": example["idx"],
            "data_name": args.data_name,
            "question": question,
            "answer": example["answer"],
            "prompt": prompt,
            "think_solution": [],
            "solution": [],
            "trajectory_token_counts": [],
            "token_counts": [],
        }

        for n_idx in range(args.n_sampling):
            base_seed = args.seed + q_idx * 100_000 + n_idx * 1_000
            full = generate_one(
                model,
                tokenizer,
                prompt,
                args.max_tokens_per_call,
                args.temperature,
                args.top_p,
                base_seed,
            )
            split = split_think_and_solution(full["text"])
            sample["think_solution"].append(full["text"])

            think_ids = tokenizer.encode(split["think"], add_special_tokens=False)
            solution_ids = tokenizer.encode(split["solution"], add_special_tokens=False)
            sample["trajectory_token_counts"].append(
                {
                    "thinking": int(len(think_ids)),
                    "final_solution": int(len(solution_ids)),
                    "full": int(full["tokens"]),
                    "has_think_end": bool(split["has_think_end"]),
                }
            )
            h_solutions: List[List[str]] = []
            h_token_counts: List[List[int]] = []

            for h_idx in range(args.num_think_chunks):
                if h_idx == args.num_think_chunks - 1:
                    answers = [split["solution"]]
                    counts = [len(solution_ids)]
                    extra_needed = args.num_solutions_per_chunk - 1
                    prefix_len = len(think_ids)
                else:
                    prefix_len = (h_idx + 1) * len(think_ids) // args.num_think_chunks
                    answers = []
                    counts = []
                    extra_needed = args.num_solutions_per_chunk

                for m_idx in range(extra_needed):
                    answer_prompt = answer_prompt_from_think(tokenizer, prompt, split["think"], prefix_len)
                    answer = generate_one(
                        model,
                        tokenizer,
                        answer_prompt,
                        args.max_tokens_per_solution,
                        args.temperature,
                        args.top_p,
                        base_seed + h_idx * 100 + m_idx + 1,
                    )
                    answers.append(answer["text"])
                    counts.append(answer["tokens"])

                h_solutions.append(answers)
                h_token_counts.append(counts)

            sample["solution"].append(h_solutions)
            sample["token_counts"].append(h_token_counts)

        samples.append(sample)
        completed_idxs.add(sample["idx"])
        write_payload(output_file, metadata, samples)

    write_payload(output_file, metadata, samples)
    print(f"Wrote {output_file}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fractured chain-of-thought sampling.")
    parser.add_argument("--data_dir", default="data/benchmarks")
    parser.add_argument("--data_name", default="math500_level5")
    parser.add_argument("--num_test_sample", type=int, default=8)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--model_name_or_path", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--output_dir", default="outputs/fractured")
    parser.add_argument("--output_name", default="results.json")
    parser.add_argument("--n_sampling", type=int, default=2)
    parser.add_argument("--num_think_chunks", type=int, default=4)
    parser.add_argument("--num_solutions_per_chunk", type=int, default=1)
    parser.add_argument("--max_tokens_per_call", type=int, default=2048)
    parser.add_argument("--max_tokens_per_solution", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
