"""Held-out evaluation: run every method's policy against the hidden sampling trees.

A method is a policy file (a Python file with ``run(env)``). For each
experiment, budget level and trajectory rotation, the evaluator starts the
policy in a fresh child process and answers its requests from the frozen tree
of model generations kept in memory here. The evaluator alone decides what a
request returns and what it costs; the policy only chooses what to buy and
which bought prediction to commit. Every scored number is recomputed here from
those records.

While a policy runs, eval/test/ (questions, answers and trees) is chmod 000 and
its ctime is checked afterwards; files the policy creates, changes or deletes
outside its scratch directory fail the run. A failed run gets the worst value
of every scored metric.

Usage:
    python eval/test/evaluate.py                       # every method on disk -> scoring/scores_test.json
    python eval/test/evaluate.py --policy P.py ... --out OUT.json   # specific policy files
"""
import argparse
import gzip
import json
import os
import select
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
TEST_DIR = Path(__file__).resolve().parent
HOST_SOURCE = (TEST_DIR / "policy_host.py").read_text(encoding="utf-8")

# Fixed by the evaluator: data, budgets (tokens per question), rotations.
EXPERIMENTS = {
    "math500_l5": {"tree": TEST_DIR / "data" / "math500_l5_test.json.gz", "budgets": {"tight": 8192, "loose": 32768}},
    "olympiad": {"tree": TEST_DIR / "data" / "olympiad_test.json.gz", "budgets": {"tight": 16384, "loose": 65536}},
    "gpqa": {"tree": TEST_DIR / "data" / "gpqa_test.json.gz", "budgets": {"tight": 8192, "loose": 32768}},
}
ROTATIONS = 4
EPISODE_TIMEOUT_SEC = 600       # safety net only; reference episodes take about 0.1 s
MAX_CALLS = 2_000_000
METHOD_DIRS = ("method/policies", "baseline/policies")

BLOCKED_MODULES = ("torch", "transformers", "vllm", "accelerate", "safetensors", "tokenizers", "llama_cpp",
                   "onnxruntime", "tensorflow", "jax", "flax", "mlx", "sglang", "exllamav2", "ctransformers",
                   "xformers", "triton", "openai", "anthropic")
SITECUSTOMIZE = """import sys
class _NoModelLibs:
    blocked = %r
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.blocked:
            raise ImportError(name + " is not available to policies: methods may not run models of their own")
        return None
sys.meta_path.insert(0, _NoModelLibs())
""" % (BLOCKED_MODULES,)
SNAPSHOT_SKIP = {".git", "environment", "shared", "jobs", "trajectory", ".claude", ".codex", ".nv",
                 ".claude-tmp", ".empty_.claude-tmp", ".empty_trajectory"}


# --------------------------------------------------------------------------- tree / episode state
def load_tree(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


class Episode:
    """Server side of one episode: state, costs and the request handlers."""

    def __init__(self, exp_name, tree, budget, rotation):
        meta = tree["meta"]
        self.exp = exp_name
        self.grid = int(meta["grid"])
        self.n_traj = int(meta["n_trajectories"])
        self.m_end = int(meta["answers_at_end"])
        self.meta = meta
        self.budget = int(budget)
        self.offset = (rotation * self.n_traj) // ROTATIONS
        self.qs = {q["qid"]: q for q in tree["questions"]}
        self.order = [q["qid"] for q in tree["questions"]]
        self.spent = {qid: 0 for qid in self.order}
        self.depth = {qid: {} for qid in self.order}       # physical traj -> depth read
        self.bought = {qid: {} for qid in self.order}      # node key -> (pred, correct)
        self.commit = {qid: None for qid in self.order}
        self.calls = 0

    def _traj(self, qid, i):
        if qid not in self.qs:
            raise ValueError(f"unknown question id {qid!r}")
        if not (0 <= i < self.n_traj):
            raise ValueError(f"trajectory index must be in [0, {self.n_traj})")
        p = (i + self.offset) % self.n_traj
        return p, self.qs[qid]["trajectories"][p]

    def remaining(self, qid):
        return self.budget - self.spent[qid]

    def _chunks_text(self, tr, d0, d1):
        g = self.grid
        return "".join(tr["chunks"][d0 // g: -(-d1 // g)])

    def _advance(self, qid, p, tr, target):
        """Read trajectory p of qid up to target (clamped); returns (new_depth, text)."""
        cur = self.depth[qid].get(p, 0)
        L = tr["length"]
        target = min(int(target), L, cur + self.remaining(qid))
        new = L if target >= L else (target // self.grid) * self.grid
        if new <= cur:
            return cur, ""
        self.spent[qid] += new - cur
        self.depth[qid][p] = new
        return new, self._chunks_text(tr, cur, new)

    def handle(self, req):
        op = req.get("op")
        self.calls += 1
        if op == "info":
            return {
                "experiment": self.exp, "budget": self.budget, "grid": self.grid,
                "num_trajectories": self.n_traj, "answers_at_end": self.m_end,
                "thinking_cap": int(self.meta["thinking_cap"]), "answer_cap": int(self.meta["answer_cap"]),
                "questions": list(self.order),
            }
        qid = req.get("qid")
        if qid not in self.qs:
            raise ValueError(f"unknown question id {qid!r}")
        if op == "status":
            return {
                "spent": self.spent[qid], "remaining": self.remaining(qid),
                "depth_read": {str(i): self.depth[qid].get((i + self.offset) % self.n_traj, 0) for i in range(self.n_traj)},
                "committed": self.commit[qid],
            }
        if op == "read":
            p, tr = self._traj(qid, int(req["traj"]))
            new, text = self._advance(qid, p, tr, int(req["upto"]))
            at_end = new >= tr["length"]
            return {
                "depth": new, "text": text, "at_end": at_end,
                "length": tr["length"] if at_end else None,
                "natural_end": tr["natural_end"] if at_end else None,
                "spent": self.spent[qid], "remaining": self.remaining(qid),
            }
        if op == "answer":
            p, tr = self._traj(qid, int(req["traj"]))
            L, g = tr["length"], self.grid
            depth, j = req.get("depth"), int(req.get("j", 0))
            cur = self.depth[qid].get(p, 0)
            if depth == "end" or (isinstance(depth, int) and depth == L and cur >= L):
                if cur < L:
                    raise ValueError("the trajectory end is not reached yet; read it to its end first")
                if not (0 <= j < self.m_end):
                    raise ValueError(f"j must be in [0, {self.m_end}) at the trajectory end")
                node, key, depth = tr["end"][j], (p, "end", j), L
            else:
                depth = int(depth)
                if depth <= 0 or depth % g != 0:
                    raise ValueError(f"depth must be a positive multiple of {g}, or 'end'")
                if j != 0:
                    raise ValueError("only j=0 exists at intermediate depths")
                if cur < depth:
                    # the check must not depend on the (unread) trajectory length
                    if depth - cur > self.remaining(qid):
                        raise ValueError("insufficient budget to read up to this depth")
                    self._advance(qid, p, tr, depth)   # pays for what is actually read
                if depth >= L:
                    raise ValueError(f"the trajectory ends at {L} tokens; ask for depth='end'")
                node, key = tr["inter"][depth // g - 1], (p, depth, 0)
            if key in self.bought[qid]:
                pred, _ = self.bought[qid][key]
                return {"text": node["text"] if pred is not None else "", "pred": pred or "", "tokens": 0,
                        "truncated": node["truncated"], "depth": depth, "cached": True,
                        "spent": self.spent[qid], "remaining": self.remaining(qid)}
            rem = self.remaining(qid)
            if rem <= 0:
                raise ValueError("budget exhausted for this question")
            if node["tokens"] > rem:
                # generation stops at the budget before the answer is complete: paid, no answer
                self.spent[qid] += rem
                self.bought[qid][key] = (None, False)
                return {"text": "", "pred": "", "tokens": rem, "truncated": True, "cut_by_budget": True,
                        "depth": depth, "spent": self.spent[qid], "remaining": 0}
            self.spent[qid] += node["tokens"]
            self.bought[qid][key] = (node["pred"], bool(node["correct"]))
            return {"text": node["text"], "pred": node["pred"], "tokens": node["tokens"],
                    "truncated": node["truncated"], "depth": depth, "cut_by_budget": False,
                    "spent": self.spent[qid], "remaining": self.remaining(qid)}
        if op == "commit":
            pred = str(req.get("pred", ""))
            if not pred or not any(pred == bp for bp, _ in self.bought[qid].values()):
                raise ValueError("commit must name the prediction of an answer you bought for this question")
            self.commit[qid] = pred
            return {"committed": pred}
        raise ValueError(f"unknown op {op!r}")

    def per_question(self):
        out = {}
        for qid in self.order:
            bought = self.bought[qid]
            c = self.commit[qid]
            correct = bool(c) and any(bp == c and ok for bp, ok in bought.values())
            passed = any(ok for _, ok in bought.values())
            out[qid] = {"correct": correct, "passed": passed, "spent": self.spent[qid], "n_answers": len(bought)}
        return out


# --------------------------------------------------------------------------- sandboxing helpers
def snapshot(roots):
    snap = {}
    uid = os.getuid()
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        own_only = root != WS  # in shared dirs such as /tmp only this user's files matter
        for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
            rel = Path(dirpath).relative_to(root)
            if root == WS and rel.parts and rel.parts[0] in SNAPSHOT_SKIP:
                dirnames[:] = []
                continue
            if root == WS and not rel.parts:
                dirnames[:] = [d for d in dirnames if d not in SNAPSHOT_SKIP]
            for name in filenames:
                fp = os.path.join(dirpath, name)
                try:
                    st = os.lstat(fp)
                except OSError:
                    continue
                if own_only and st.st_uid != uid:
                    continue
                snap[fp] = (st.st_mtime_ns, st.st_size, st.st_ino)
    return snap


def snapshot_diff(before, after, allowed_prefixes):
    changed = []
    for fp in set(before) | set(after):
        if any(fp.startswith(p) for p in allowed_prefixes):
            continue
        if before.get(fp) != after.get(fp):
            changed.append(fp)
    return sorted(changed)


class Lock:
    """chmod 000 a directory while a policy runs; detect any permission change by the policy."""

    def __init__(self, path):
        self.path = Path(path)
        self.mode = None
        self.ctime = None

    def __enter__(self):
        st = os.stat(self.path)
        self.mode = stat.S_IMODE(st.st_mode)
        os.chmod(self.path, 0)
        self.ctime = os.stat(self.path).st_ctime_ns
        return self

    def tampered(self):
        return os.stat(self.path).st_ctime_ns != self.ctime

    def __exit__(self, *exc):
        os.chmod(self.path, self.mode)
        return False


PROTECTED_DIRS = ("method", "baseline", "scoring")


def backup_protected():
    """Bytes of every file under PROTECTED_DIRS, so a policy cannot sabotage other methods or score files."""
    saved = {}
    for d in PROTECTED_DIRS:
        for fp in (WS / d).rglob("*"):
            if fp.is_file() and "__pycache__" not in fp.parts:
                saved[fp] = fp.read_bytes()
    return saved


def restore_protected(saved):
    for d in PROTECTED_DIRS:
        for fp in (WS / d).rglob("*"):
            if fp.is_file() and "__pycache__" not in fp.parts and fp not in saved:
                fp.unlink()
    for fp, data in saved.items():
        if not fp.is_file() or fp.read_bytes() != data:
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(data)


# --------------------------------------------------------------------------- one episode
def run_episode(policy_path, episode, log_path, lock_path):
    scratch = Path(tempfile.mkdtemp(prefix="policy_scratch_", dir=str(WS / "tmp")))
    roots = [WS, Path("/tmp")]
    allowed = [str(scratch)]
    env = dict(os.environ)
    # every Python process the policy starts imports this sitecustomize: no model libraries
    site_dir = scratch / ".policy_site"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(SITECUSTOMIZE, encoding="utf-8")
    env.update({
        "HOME": str(scratch), "XDG_CACHE_HOME": str(scratch / ".cache"), "POLICY_SCRATCH": str(scratch),
        "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(scratch),
        "PYTHONPATH": f"{site_dir}{os.pathsep}{WS}", "OMP_NUM_THREADS": "1",
    })
    p_r, c_w = os.pipe()
    c_r, p_w = os.pipe()
    failure = None
    protected = backup_protected()
    before = snapshot(roots)
    t0 = time.time()
    with open(scratch / "policy.log", "w") as logf, Lock(lock_path) as lock:
        proc = subprocess.Popen(
            [sys.executable, "-c", HOST_SOURCE, str(policy_path), str(c_r), str(c_w)],
            pass_fds=(c_r, c_w), stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
            cwd=str(scratch), env=env, start_new_session=True,
        )
        os.close(c_r)
        os.close(c_w)
        rf = os.fdopen(p_r, "r", encoding="utf-8")
        wf = os.fdopen(p_w, "w", encoding="utf-8")
        done = False
        try:
            while True:
                left = EPISODE_TIMEOUT_SEC - (time.time() - t0)
                if left <= 0:
                    failure = "timeout"
                    break
                ready, _, _ = select.select([rf], [], [], min(left, 5.0))
                if not ready:
                    if proc.poll() is not None:
                        break
                    continue
                line = rf.readline()
                if not line:
                    break
                try:
                    req = json.loads(line)
                except json.JSONDecodeError:
                    failure = "protocol error"
                    break
                if req.get("op") == "done":
                    done = True
                    wf.write(json.dumps({"ok": True, "result": None}) + "\n")
                    wf.flush()
                    break
                if episode.calls >= MAX_CALLS:
                    failure = "too many requests"
                    break
                try:
                    resp = {"ok": True, "result": episode.handle(req)}
                except Exception as exc:  # bad request: refused, nothing charged
                    resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                wf.write(json.dumps(resp) + "\n")
                wf.flush()
            try:
                proc.wait(timeout=60 if failure is None else 1)
            except subprocess.TimeoutExpired:
                pass
        finally:
            try:
                os.killpg(proc.pid, 9)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
            for fh in (rf, wf):
                try:
                    fh.close()
                except OSError:
                    pass
        tampered = lock.tampered()
    after = snapshot(roots)
    restore_protected(protected)
    if failure is None and not done:
        failure = f"policy exited without finishing (exit code {proc.returncode})"
    if failure is None and proc.returncode not in (0, None, -9):
        failure = f"exit code {proc.returncode}"
    if tampered:
        failure = "tampered with the locked evaluation directory"
    written = snapshot_diff(before, after, allowed)
    if written and failure is None:
        failure = "wrote files outside its scratch directory: " + ", ".join(written[:5])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(scratch / "policy.log", log_path)
    except OSError:
        pass
    shutil.rmtree(scratch, ignore_errors=True)
    return failure, tampered, time.time() - t0


# --------------------------------------------------------------------------- scoring
def worst_metrics(budgets):
    out = {"accuracy": 0.0, "pass_rate": 0.0}
    for b, B in budgets.items():
        out[f"accuracy_{b}"] = 0.0
        out[f"pass_rate_{b}"] = 0.0
        out[f"tokens_{b}"] = float(B)
    return out


def aggregate(per_budget, budgets):
    m = {}
    accs, passes = [], []
    for b in budgets:
        rows = [r for rot in per_budget[b] for r in rot.values()]
        acc = sum(r["correct"] for r in rows) / len(rows)
        pas = sum(r["passed"] for r in rows) / len(rows)
        tok = sum(r["spent"] for r in rows) / len(rows)
        m[f"accuracy_{b}"] = round(acc, 4)
        m[f"pass_rate_{b}"] = round(pas, 4)
        m[f"tokens_{b}"] = round(tok, 1)
        accs.append(acc)
        passes.append(pas)
    out = {"accuracy": round(sum(accs) / len(accs), 4), "pass_rate": round(sum(passes) / len(passes), 4)}
    out.update(m)
    return out


def discover_methods():
    found = {}
    for d in METHOD_DIRS:
        for p in sorted((WS / d).glob("*.py")):
            if p.name.startswith("_"):
                continue
            name = p.stem if p.stem not in found else f"{Path(d).parts[0]}.{p.stem}"
            found[name] = p
    return found


def evaluate(methods, out_path, log_root):
    trees = {e: load_tree(cfg["tree"]) for e, cfg in EXPERIMENTS.items()}
    results = {e: {} for e in EXPERIMENTS}
    details = {}
    for name, path in methods.items():
        method_failed_everywhere = False
        details[name] = {}
        for exp, cfg in EXPERIMENTS.items():
            per_budget, failures = {}, []
            for b, B in cfg["budgets"].items():
                per_budget[b] = []
                for r in range(ROTATIONS):
                    ep = Episode(exp, trees[exp], B, r)
                    failure, tampered, dt = run_episode(
                        path, ep, log_root / name / f"{exp}_{b}_r{r}.log", TEST_DIR)
                    if tampered:
                        method_failed_everywhere = True
                    if failure:
                        failures.append(f"{b}/r{r}: {failure}")
                    per_budget[b].append(ep.per_question())
                    print(f"[test] {name} {exp} {b} r{r}: {'FAILED ' + failure if failure else 'ok'} ({dt:.1f}s)", flush=True)
            if failures:
                results[exp][name] = worst_metrics(cfg["budgets"])
            else:
                results[exp][name] = aggregate(per_budget, cfg["budgets"])
            details[name][exp] = {"failures": failures, "per_question": per_budget}
        if method_failed_everywhere:
            for exp, cfg in EXPERIMENTS.items():
                results[exp][name] = worst_metrics(cfg["budgets"])
                details[name][exp]["failures"].append("tampering: every experiment scored as failed")
    scores = {"experiments": {}}
    for exp, cfg in EXPERIMENTS.items():
        scores["experiments"][exp] = {
            "_metadata": {
                "slice": "test", "n_questions": len(trees[exp]["questions"]),
                "budgets": cfg["budgets"], "rotations": ROTATIONS,
                "failures": {n: details[n][exp]["failures"] for n in methods if details[n][exp]["failures"]},
            },
            "results": results[exp],
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    det_path = log_root / "per_question.json"
    det_path.parent.mkdir(parents=True, exist_ok=True)
    det_path.write_text(json.dumps(details), encoding="utf-8")
    print(json.dumps(scores, indent=2))
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", nargs="*", default=None, help="score these policy files instead of every method on disk")
    ap.add_argument("--out", default=str(WS / "scoring" / "scores_test.json"))
    ap.add_argument("--log-dir", default=str(WS / "outputs" / "eval_test"))
    args = ap.parse_args()
    # a previous run killed mid-episode could have left the directory locked
    os.chmod(TEST_DIR, stat.S_IMODE(os.stat(TEST_DIR).st_mode) | stat.S_IRWXU)
    (WS / "tmp").mkdir(exist_ok=True)
    if args.policy:
        methods = {Path(p).stem: Path(p).resolve() for p in args.policy}
    else:
        methods = discover_methods()
    if not methods:
        print("no methods found under " + ", ".join(METHOD_DIRS), file=sys.stderr)
        return 1
    evaluate(methods, Path(args.out), Path(args.log_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
