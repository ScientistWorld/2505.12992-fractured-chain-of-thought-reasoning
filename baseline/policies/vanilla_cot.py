"""Vanilla long-CoT sampling (the paper's n axis: H = 1, m = 1) under a token budget.

Sample complete reasoning trajectories one after another; each one that
finishes its thinking within the budget yields the model's own final answer.
A trajectory that does not finish (budget or thinking cap reached) yields no
answer, as with ordinary sampling at a max-token limit. Commit the majority
vote over the answers (self-consistency).
"""

# Tokens held back per pending answer; checked on the visible split (larger reserves score lower).
ANSWER_RESERVE = {"math500_l5": 700, "olympiad": 1100, "gpqa": 500}


def run(env):
    G = env.grid
    per_answer = ANSWER_RESERVE.get(env.experiment, 900)
    for qid in env.questions:
        votes = {}
        for i in range(env.num_trajectories):
            rem = env.remaining(qid)
            if rem - per_answer < G:
                break
            r = env.read(qid, i, rem - per_answer)
            if r["at_end"] and r["natural_end"]:
                try:
                    a = env.answer(qid, i, "end", 0)
                except EnvError:  # noqa: F821  (provided by the evaluator)
                    break
                if a["pred"]:
                    votes[a["pred"]] = votes.get(a["pred"], 0) + 1
                if votes:
                    env.commit(qid, max(votes.items(), key=lambda kv: kv[1])[0])
            if not r["at_end"]:
                break  # budget ran out inside this trajectory
