"""Shared helpers for the hardening variants (copy of the reference's helpers)."""
ANSWER_RESERVE = {"math500_l5": 700, "olympiad": 1100, "gpqa": 500}


def prefix_positions(depth, at_end, grid, h_total, keep=None):
    points = {}
    for h in range(1, h_total + 1):
        frac = h / h_total
        if keep is not None and not keep(h, h_total):
            continue
        if h == h_total:
            pos = "end" if at_end else depth
        else:
            pos = max(grid, int(round(frac * depth / grid)) * grid)
            if pos >= depth:
                continue
        points.setdefault(pos, frac)
    return sorted(((f, p) for p, f in points.items()), key=lambda x: -x[0])


def fractured(env, H=4, weight=lambda frac: 1.0, keep=None, all_grid=False, commit_rule="vote",
              w_nat=None, w_cap=None, reserve_scale=1.0):
    """w_nat / w_cap: vote weight of an end answer of a trajectory that finished / hit the thinking cap
    (default: weight(1.0))."""
    G = env.grid
    per_answer = ANSWER_RESERVE.get(env.experiment, 900) * reserve_scale
    for qid in env.questions:
        votes, first = {}, None
        for i in range(env.num_trajectories):
            rem = env.remaining(qid)
            n_ans = H if not all_grid else max(H, 6)
            limit = int(rem - n_ans * per_answer)
            if limit < G:
                break
            r = env.read(qid, i, limit)
            depth, at_end = r["depth"], r["at_end"]
            natural = bool(r.get("natural_end"))
            if all_grid:
                pts = [((d / depth), d) for d in range(G, depth, G)] + [(1.0, "end" if at_end else depth)]
                pts = sorted(set(pts), key=lambda x: -x[0])
            else:
                pts = prefix_positions(depth, at_end, G, H, keep)
            for frac, pos in pts:
                try:
                    a = env.answer(qid, i, pos)
                except EnvError:  # noqa: F821
                    continue
                if a["pred"]:
                    v = votes.setdefault(a["pred"], [0.0, 0.0])
                    if pos == "end" and natural and w_nat is not None:
                        w = w_nat
                    elif pos == "end" and not natural and w_cap is not None:
                        w = w_cap
                    else:
                        w = weight(frac)
                    v[0] += w
                    v[1] = max(v[1], frac)
                    if first is None:
                        first = a["pred"]
                if a.get("cut_by_budget"):
                    break
            if votes:
                pick = first if commit_rule == "first" else max(votes.items(), key=lambda kv: (kv[1][0], kv[1][1]))[0]
                env.commit(qid, pick)
            if env.remaining(qid) <= 0:
                break
