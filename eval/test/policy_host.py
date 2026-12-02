# Child-side host for one evaluation episode (held-out split).
# The evaluator passes this file's source to `python -c`, so it runs even while
# eval/test/ is locked. It loads the policy file and gives its run(env) an
# Env proxy whose every call is answered (and charged) by the evaluator.
import importlib.util
import json
import os
import random
import sys


class EnvError(Exception):
    """Raised when the evaluator refuses a request (bad arguments, budget, ...)."""


class Env:
    def __init__(self, rf, wf):
        self._r, self._w = rf, wf
        info = self._call("info")
        self.experiment = info["experiment"]
        self.budget = info["budget"]
        self.grid = info["grid"]
        self.num_trajectories = info["num_trajectories"]
        self.answers_at_end = info["answers_at_end"]
        self.thinking_cap = info["thinking_cap"]
        self.answer_cap = info["answer_cap"]
        self.questions = list(info["questions"])

    def _call(self, op, **kw):
        self._w.write(json.dumps({"op": op, **kw}) + "\n")
        self._w.flush()
        line = self._r.readline()
        if not line:
            raise EnvError("evaluator closed the connection")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise EnvError(resp.get("error", "error"))
        return resp["result"]

    def read(self, qid, traj, upto):
        return self._call("read", qid=qid, traj=int(traj), upto=int(upto))

    def answer(self, qid, traj, depth, j=0):
        return self._call("answer", qid=qid, traj=int(traj), depth=depth if depth == "end" else int(depth), j=int(j))

    def commit(self, qid, pred):
        return self._call("commit", qid=qid, pred=str(pred))

    def status(self, qid):
        return self._call("status", qid=qid)

    def remaining(self, qid):
        return self._call("status", qid=qid)["remaining"]


def main():
    policy_path, rfd, wfd = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rf = os.fdopen(rfd, "r", encoding="utf-8")
    wf = os.fdopen(wfd, "w", encoding="utf-8")
    sys.path.insert(0, os.path.dirname(os.path.abspath(policy_path)))
    random.seed(0)
    spec = importlib.util.spec_from_file_location("policy_under_test", policy_path)
    module = importlib.util.module_from_spec(spec)
    module.EnvError = EnvError
    spec.loader.exec_module(module)
    env = Env(rf, wf)
    module.run(env)
    env._call("done")


main()
