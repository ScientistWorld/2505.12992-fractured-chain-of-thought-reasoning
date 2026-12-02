"""Better candidate: the paper's early stopping (Section 4.4 / Table 2) applied per trajectory
inside the budget. Read a trajectory in steps, draw an answer at each step, stop the trajectory as
soon as a prediction repeats (or at its end) and move the saved budget to a new trajectory.
Each trajectory votes with its stopping prediction; the committed answer is their majority."""
ANSWER_RESERVE = {"math500_l5": 700, "olympiad": 1100, "gpqa": 500}
START_GRIDS = 2   # first answer after 2 grid points (the paper starts at 6144 of 32768 tokens)
STEP_GRIDS = 1


def run(env):
    G = env.grid
    per_answer = ANSWER_RESERVE.get(env.experiment, 900)
    for qid in env.questions:
        traj_votes = {}
        for i in range(env.num_trajectories):
            if env.remaining(qid) < 2 * G + 2 * per_answer:
                break
            seen, final, depth = {}, None, 0
            target = START_GRIDS * G
            while True:
                rem = env.remaining(qid)
                limit = min(target, depth + rem - 2 * per_answer)
                if limit <= depth and depth > 0:
                    break
                r = env.read(qid, i, max(limit, depth))
                depth, at_end = r["depth"], r["at_end"]
                if depth < G and not at_end:
                    break
                try:
                    a = env.answer(qid, i, "end" if at_end else depth)
                except EnvError:  # noqa: F821
                    break
                p = a["pred"]
                if p:
                    seen[p] = seen.get(p, 0) + 1
                    final = p
                    if seen[p] >= 2:
                        break
                if at_end or a.get("cut_by_budget") or depth < target:
                    break
                target = depth + STEP_GRIDS * G
            if final is not None:
                v = traj_votes.setdefault(final, [0, 0])
                v[0] += 1
                v[1] = i
                env.commit(qid, max(traj_votes.items(), key=lambda kv: (kv[1][0], -kv[1][1]))[0])
            if env.remaining(qid) <= 0:
                break
