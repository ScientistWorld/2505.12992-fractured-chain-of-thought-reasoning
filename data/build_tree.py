"""Build frozen sampling trees: the fixed pool of model generations every method draws from.

For each question we sample N long chain-of-thought trajectories from the fixed
reasoning model (Qwen3-1.7B, temperature 0.6, top-p 0.95, thinking capped at
T_MAX tokens). For every trajectory we then sample final answers with the
thinking cut at every GRID-token boundary (one answer per boundary) and at the
trajectory end (M_END answers). This follows the authors' released generation
code (https://github.com/BaohaoLiao/frac-cot, main.py):

  * prompt                 = chat template + "<think>\\n"
  * answer at depth t      = prompt + thinking[:t] + "</think>\\n\\n"
  * answer at natural end  = prompt + thinking + "</think>"   (the model's own continuation)
  * answer at capped end   = prompt + thinking + "\\n</think>\\n\\n"
  * answers capped at A_MAX = 2048 new tokens (the authors' max_tokens_per_solution)

The tree is generated once and frozen, so every method sees exactly the same
samples (paired comparisons) and the scores do not depend on hardware or load.
Two subcommands:

  generate  (GPU, vLLM)  -> raw shards in <split>/_raw/ (token ids, texts); resumable
  finalize  (CPU)        -> labelled tree file <out>.json.gz

Labelling is strict: a math answer counts only through a \\boxed{} answer
(parsed with math_verify, as in the authors' utils/eval.py); a GPQA answer only
through an "ANSWER: X" line or a \\boxed{X}. Equivalent predictions within a
question are merged into one canonical string so methods can vote on them.
"""
import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

GPQA_PREFIX = (
    "Answer the following multiple choice question. "
    "The last line of your response should be of the following format: "
    "'ANSWER: $LETTER' (without quotes) where LETTER is one of ABCD. "
    "Think step by step before answering.\n\n"
)
SYSTEM_MATH = "Please reason step by step, and put your final answer within \\boxed{}."

DEFAULTS = dict(n_traj=8, grid=1024, t_max=16384, a_max=2048, m_end=4, temperature=0.6, top_p=0.95)


# --------------------------------------------------------------------------- utils
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_prompt(tok, q):
    if q["domain"] == "gpqa":
        messages = [{"role": "user", "content": GPQA_PREFIX + "Question: " + q["question"]}]
    else:
        messages = [
            {"role": "system", "content": SYSTEM_MATH},
            {"role": "user", "content": "Question: " + q["question"]},
        ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if "<think>" not in prompt:
        prompt += "<think>\n"
    return prompt


def shard_path(qfile, slot):
    """Raw generations live next to their question file's split: data/_raw/ for the visible
    split, eval/test/_raw/ for the held-out split (locked while methods run)."""
    qfile = Path(qfile)
    return qfile.parent.parent / "_raw" / f"{qfile.stem}.slot{slot}.jsonl"


# --------------------------------------------------------------------------- generate
def cmd_generate(args):
    nslots = args.nslots
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devs = [d for d in vis.split(",") if d.strip()] if vis else [str(i) for i in range(nslots)]
    if nslots > 1:
        # split the GPUs this job was given between the slots
        os.environ["CUDA_VISIBLE_DEVICES"] = devs[args.slot % len(devs)]
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    t_start = time.time()
    deadline = t_start + args.deadline_sec if args.deadline_sec > 0 else float("inf")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    think_end = tok.convert_tokens_to_ids("</think>")
    nl = tok.encode("\n", add_special_tokens=False)
    nlnl = tok.encode("\n\n", add_special_tokens=False)
    close_mid = [think_end] + nlnl              # "</think>\n\n"
    close_cap = nl + [think_end] + nlnl         # "\n</think>\n\n"
    eos_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}

    # work list: this slot's questions, interleaved across files so a partial run stays balanced
    per_file = []
    for qfile in args.questions:
        qs = load_jsonl(qfile)
        mine = [q for k, q in enumerate(qs) if k % nslots == args.slot]
        out = shard_path(qfile, args.slot)
        done = set()
        if out.exists():
            for line in out.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    done.add(json.loads(line)["qid"])
        per_file.append([(qfile, q) for q in mine if q["qid"] not in done])
    work = []
    while any(per_file):
        for lst in per_file:
            if lst:
                work.append(lst.pop(0))
    chunks = [work[i:i + args.chunk] for i in range(0, len(work), args.chunk)]
    print(f"[slot {args.slot}] {len(work)} questions to generate in {len(chunks)} chunks; GPU {os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    if not chunks:
        return

    llm_kwargs = dict(
        model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem, max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=True, seed=args.seed + 1000 * args.slot, trust_remote_code=True,
    )
    try:
        llm = LLM(**llm_kwargs, enforce_eager=args.eager)
    except Exception as exc:  # e.g. no C compiler for torch.compile -> eager mode
        print(f"[slot {args.slot}] engine init failed ({exc!r}); retrying with enforce_eager=True", flush=True)
        llm = LLM(**llm_kwargs, enforce_eager=True)

    think_params = SamplingParams(
        n=args.n_traj, temperature=args.temperature, top_p=args.top_p, max_tokens=args.t_max,
        stop_token_ids=[think_end], skip_special_tokens=False,
    )

    def answer_params(n):
        return SamplingParams(n=n, temperature=args.temperature, top_p=args.top_p, max_tokens=args.a_max,
                              skip_special_tokens=True)

    pending = None  # (chunk items, records) whose thinking is done and answers are due
    for step in range(len(chunks) + 1):
        chunk = chunks[step] if step < len(chunks) else None
        if chunk is not None and time.time() > deadline:
            print(f"[slot {args.slot}] generation deadline reached; not starting chunk {step}", flush=True)
            chunk = None
        if chunk is None and pending is None:
            break
        prompts, params, tags = [], [], []
        new_records = []
        if chunk is not None:
            for qfile, q in chunk:
                p_ids = tok.encode(build_prompt(tok, q), add_special_tokens=False)
                rec = {"qid": q["qid"], "qfile": str(qfile), "prompt_len": len(p_ids), "_p_ids": p_ids, "trajectories": []}
                new_records.append(rec)
                prompts.append(TokensPrompt(prompt_token_ids=p_ids))
                params.append(think_params)
                tags.append(("think", rec))
        if pending is not None:
            for rec in pending:
                p_ids = rec["_p_ids"]
                for ti, tr in enumerate(rec["trajectories"]):
                    ids = tr["think_ids"]
                    L = len(ids)
                    t = args.grid
                    while t < L:
                        prompts.append(TokensPrompt(prompt_token_ids=p_ids + ids[:t] + close_mid))
                        params.append(answer_params(1))
                        tags.append(("inter", rec, ti, t))
                        t += args.grid
                    end_ids = p_ids + ids + ([think_end] if tr["natural_end"] else close_cap)
                    prompts.append(TokensPrompt(prompt_token_ids=end_ids))
                    params.append(answer_params(args.m_end))
                    tags.append(("end", rec, ti))
        t0 = time.time()
        outs = llm.generate(prompts, params, use_tqdm=False)
        n_gen = 0
        for tag, out in zip(tags, outs):
            if tag[0] == "think":
                rec = tag[1]
                for o in out.outputs:
                    ids = list(o.token_ids)
                    natural = (bool(ids) and ids[-1] == think_end) or (
                        o.finish_reason == "stop" and o.stop_reason == think_end)
                    while ids and (ids[-1] == think_end or ids[-1] in eos_ids):
                        ids.pop()
                    n_gen += len(o.token_ids)
                    rec["trajectories"].append({
                        "think_ids": ids, "natural_end": natural, "finish": o.finish_reason,
                        "inter": {}, "end": [],
                    })
            elif tag[0] == "inter":
                _, rec, ti, t = tag
                o = out.outputs[0]
                n_gen += len(o.token_ids)
                rec["trajectories"][ti]["inter"][str(t)] = {"text": o.text, "tokens": len(o.token_ids), "finish": o.finish_reason}
            else:
                _, rec, ti = tag
                for o in out.outputs:
                    n_gen += len(o.token_ids)
                    rec["trajectories"][ti]["end"].append({"text": o.text, "tokens": len(o.token_ids), "finish": o.finish_reason})
        dt = time.time() - t0
        print(f"[slot {args.slot}] step {step}: {len(prompts)} requests, {n_gen} new tokens in {dt:.0f}s "
              f"({n_gen / max(dt, 1e-6):.0f} tok/s); elapsed {time.time() - t_start:.0f}s", flush=True)
        if pending is not None:
            for rec in pending:
                path = shard_path(rec["qfile"], args.slot)
                path.parent.mkdir(parents=True, exist_ok=True)
                row = {k: v for k, v in rec.items() if not k.startswith("_")}
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
        pending = new_records if chunk is not None else None
    print(f"[slot {args.slot}] done in {time.time() - t_start:.0f}s", flush=True)


# --------------------------------------------------------------------------- finalize
_TOK = None


def _init_worker(model):
    global _TOK
    from transformers import AutoTokenizer
    _TOK = AutoTokenizer.from_pretrained(model, local_files_only=True)


def extract_math(text):
    from math_verify import LatexExtractionConfig, parse
    if "boxed" not in text:  # authors' rule: only boxed answers count
        return None, None
    try:
        parsed = parse(text, extraction_config=[LatexExtractionConfig(boxed_match_priority=0, try_extract_without_anchor=True)])
    except Exception:
        return None, None
    if not parsed:
        return None, None
    key = str(parsed[-1]).strip()
    return (key, parsed) if key else (None, None)


def extract_gpqa(text):
    import re
    m = re.findall(r"ANSWER\s*[:：]\s*\**\s*\$?\s*\(?\s*([ABCD])\b", text, flags=re.IGNORECASE)
    if m:
        return m[-1].upper(), None
    m = re.findall(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([ABCD])\)?\s*\}?\s*\}", text)
    if m:
        return m[-1].upper(), None
    return None, None


def label_question(job):
    q, rec, grid = job
    from math_verify import parse, verify
    domain = q["domain"]
    nodes = []  # (traj, kind, depth, j, out)
    for ti, tr in enumerate(rec["trajectories"]):
        for t, out in sorted(tr["inter"].items(), key=lambda kv: int(kv[0])):
            nodes.append((ti, "inter", int(t), 0, out))
        for j, out in enumerate(tr["end"]):
            nodes.append((ti, "end", len(tr["think_ids"]), j, out))
    raw = []
    for _, _, _, _, out in nodes:
        raw.append(extract_gpqa(out["text"]) if domain == "gpqa" else extract_math(out["text"]))
    # merge equivalent predictions into canonical strings
    counts, parsed_of = {}, {}
    for key, parsed in raw:
        if key is None:
            continue
        counts[key] = counts.get(key, 0) + 1
        parsed_of.setdefault(key, parsed)
    keys = sorted(counts, key=lambda k: (-counts[k], len(k), k))
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    if domain != "gpqa":
        for a_i, a in enumerate(keys):
            for b in keys[a_i + 1:]:
                ra, rb = find(a), find(b)
                if ra == rb:
                    continue
                try:
                    same = bool(verify(parsed_of[a], parsed_of[b])) or bool(verify(parsed_of[b], parsed_of[a]))
                except Exception:
                    same = False
                if same:
                    # keep the more frequent string as the root
                    if keys.index(ra) <= keys.index(rb):
                        parent[rb] = ra
                    else:
                        parent[ra] = rb
    cluster_count = {}
    for k in keys:
        cluster_count[find(k)] = cluster_count.get(find(k), 0) + counts[k]
    if domain == "gpqa":
        gt = q["answer"].strip().upper()
        correct_of = {r: (r == gt) for r in cluster_count}
    else:
        gt_parsed = parse("$" + q["answer"] + "$")
        correct_of = {}
        for r in cluster_count:
            try:
                correct_of[r] = bool(verify(gt_parsed, parsed_of[r]))
            except Exception:
                correct_of[r] = False

    def node_view(out, key):
        canon = find(key) if key is not None else ""
        return {
            "text": out["text"], "tokens": int(out["tokens"]), "truncated": out["finish"] == "length",
            "pred": canon, "correct": bool(correct_of.get(canon, False)) if canon else False,
        }

    trajs = []
    k = 0
    for ti, tr in enumerate(rec["trajectories"]):
        ids = tr["think_ids"]
        L = len(ids)
        chunks = [_TOK.decode(ids[s:s + grid], skip_special_tokens=False) for s in range(0, L, grid)]
        inter, end = [], []
        for t, out in sorted(tr["inter"].items(), key=lambda kv: int(kv[0])):
            inter.append(node_view(out, raw[k][0]))
            k += 1
        for out in tr["end"]:
            end.append(node_view(out, raw[k][0]))
            k += 1
        trajs.append({"length": L, "natural_end": bool(tr["natural_end"]), "chunks": chunks, "inter": inter, "end": end})
    return {
        "qid": q["qid"], "source": q.get("source"), "source_idx": q.get("source_idx"), "domain": domain,
        "question": q["question"], "answer": q["answer"], "trajectories": trajs,
    }


def cmd_finalize(args):
    import multiprocessing as mp
    qs = load_jsonl(args.questions)
    recs = {}
    for path in sorted(shard_path(args.questions, 0).parent.glob(f"{Path(args.questions).stem}.slot*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["qid"]] = r
    jobs = [(q, recs[q["qid"]], args.grid) for q in qs if q["qid"] in recs]
    missing = [q["qid"] for q in qs if q["qid"] not in recs]
    print(f"finalize {args.questions}: {len(jobs)} questions with generations, {len(missing)} missing", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers, initializer=_init_worker, initargs=(args.model,)) as pool:
        tree_qs = pool.map(label_question, jobs, chunksize=1)
    meta = {
        "experiment": args.experiment, "model": "Qwen/Qwen3-1.7B",
        "n_trajectories": args.n_traj, "grid": args.grid, "thinking_cap": args.t_max,
        "answer_cap": args.a_max, "answers_at_end": args.m_end, "answers_per_grid_point": 1,
        "temperature": args.temperature, "top_p": args.top_p,
        "n_questions": len(tree_qs), "missing_qids": missing,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump({"meta": meta, "questions": tree_qs}, f, ensure_ascii=False)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--questions", nargs="+", required=True)
    g.add_argument("--slot", type=int, default=0)
    g.add_argument("--nslots", type=int, default=1)
    g.add_argument("--chunk", type=int, default=24)
    g.add_argument("--deadline-sec", type=float, default=0)
    g.add_argument("--max-model-len", type=int, default=20480)
    g.add_argument("--max-num-seqs", type=int, default=256)
    g.add_argument("--gpu-mem", type=float, default=0.90)
    g.add_argument("--eager", action="store_true")
    g.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("finalize")
    f.add_argument("--questions", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--experiment", required=True)
    f.add_argument("--workers", type=int, default=max(1, min(16, len(os.sched_getaffinity(0)))))
    for p in (g, f):
        p.add_argument("--model", default="data/downloads/Qwen3-1.7B")
        for k, v in DEFAULTS.items():
            p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args()
    {"generate": cmd_generate, "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
