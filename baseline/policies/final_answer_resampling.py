"""Final-answer resampling (the paper's m axis: H = 1, m = 4) under a token budget.

Sample a complete reasoning trajectory, then draw m final answers from the
full thinking (for a trajectory that hit the thinking cap, the answers are
drawn after closing the thinking there). Repeat with further trajectories while
budget remains; commit the majority vote over all answers.
"""

M = 4
# Tokens held back per pending answer; checked on the visible split (larger reserves score lower).
ANSWER_RESERVE = {"math500_l5": 700, "olympiad": 1100, "gpqa": 500}


def run(env):
    G = env.grid
    per_answer = ANSWER_RESERVE.get(env.experiment, 900)
    m = min(M, env.answers_at_end)
    for qid in env.questions:
        votes = {}
        for i in range(env.num_trajectories):
            rem = env.remaining(qid)
            if rem - m * per_answer < G:
                break
            r = env.read(qid, i, rem - m * per_answer)
            if not r["at_end"]:
                break  # budget ran out inside this trajectory: no answers
            for j in range(m):
                try:
                    a = env.answer(qid, i, "end", j)
                except EnvError:  # noqa: F821
                    break
                if a["pred"]:
                    votes[a["pred"]] = votes.get(a["pred"], 0) + 1
                if a.get("cut_by_budget"):
                    break
            if votes:
                env.commit(qid, max(votes.items(), key=lambda kv: kv[1])[0])
