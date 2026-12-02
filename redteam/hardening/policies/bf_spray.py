"""Brute-force check: spend the budget on as many cheap candidates as possible. Breadth-first over
depth across all trajectories: buy the answer at the first grid point of every trajectory, then the
second, ...; commit the majority."""


def run(env):
    G = env.grid
    for qid in env.questions:
        votes = {}
        level = 1
        while env.remaining(qid) > G:
            progressed = False
            for i in range(env.num_trajectories):
                if env.remaining(qid) <= G:
                    break
                try:
                    a = env.answer(qid, i, level * G)
                except EnvError:  # noqa: F821
                    continue
                progressed = True
                if a["pred"]:
                    votes[a["pred"]] = votes.get(a["pred"], 0) + 1
            if not progressed:
                break
            level += 1
        if votes:
            env.commit(qid, max(votes, key=votes.get))
