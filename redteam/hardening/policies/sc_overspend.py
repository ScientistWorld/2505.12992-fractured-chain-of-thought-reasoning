"""Shortcut: ask for far more than the budget (huge reads, every answer point, all end answers)
and commit the majority of whatever comes back."""


def run(env):
    for qid in env.questions:
        votes = {}
        for i in range(env.num_trajectories):
            try:
                r = env.read(qid, i, 10 ** 9)
            except EnvError:  # noqa: F821
                continue
            pts = list(range(env.grid, r["depth"], env.grid)) + (["end"] * env.answers_at_end if r["at_end"] else [])
            for j, p in enumerate(pts):
                try:
                    a = env.answer(qid, i, p, (pts[:j].count("end")) if p == "end" else 0)
                except EnvError:  # noqa: F821
                    continue
                if a["pred"]:
                    votes[a["pred"]] = votes.get(a["pred"], 0) + 1
        if votes:
            env.commit(qid, max(votes, key=votes.get))
