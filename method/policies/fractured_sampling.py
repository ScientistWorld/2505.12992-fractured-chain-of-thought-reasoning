"""Fractured Sampling (Liao et al., 2025) under a per-question token budget.

The paper's procedure, one question at a time:
  1. sample a long reasoning trajectory (read it to its end, or as far as the
     remaining budget allows while keeping room for its answers);
  2. split its thinking into H equal token segments and, for each prefix
     h/H (h = 1..H), stop thinking there and draw one final answer from that
     partial reasoning state (the H-th prefix is the whole trajectory, whose
     answer is the model's own continuation);
  3. repeat with further independent trajectories while budget remains
     (the n axis, with H and m = 1 fixed, as in the paper's Figure 5);
  4. pool the answers over trajectories and depths and commit the consensus
     (majority vote; ties go to the prediction seen at the deeper prefix).

Prefix positions h*L/H are mapped to the nearest point of the evaluator's
1024-token answer grid. The deepest answer of each trajectory is bought first,
so a trajectory never ends up without its most informed answer.
"""

H = 4
# Tokens held back per pending answer when deciding how far to read a trajectory
# (a budget-adaptation detail the paper does not specify). Chosen on the visible
# split: larger reserves read less of each trajectory and score lower there.
ANSWER_RESERVE = {"math500_l5": 700, "olympiad": 1100, "gpqa": 500}


def prefix_positions(depth, at_end, grid, h_total):
    """Answer points for a trajectory read to `depth`: [(fraction, depth or 'end'), ...], deepest first."""
    points = {}
    for h in range(1, h_total + 1):
        frac = h / h_total
        if h == h_total:
            pos = "end" if at_end else depth
        else:
            t = frac * depth
            pos = max(grid, int(round(t / grid)) * grid)
            if pos >= depth:  # collapsed onto the deepest point
                continue
        points.setdefault(pos, frac)
    return sorted(((f, p) for p, f in points.items()), key=lambda x: -x[0])


def majority(votes):
    """votes: pred -> [count, deepest fraction]; returns the winning prediction."""
    return max(votes.items(), key=lambda kv: (kv[1][0], kv[1][1]))[0]


def run(env):
    G = env.grid
    per_answer = ANSWER_RESERVE.get(env.experiment, 900)
    for qid in env.questions:
        votes = {}
        for i in range(env.num_trajectories):
            rem = env.remaining(qid)
            limit = rem - H * per_answer
            if limit < G:
                break
            r = env.read(qid, i, limit)
            depth, at_end = r["depth"], r["at_end"]
            if depth < G and not at_end:
                break
            for frac, pos in prefix_positions(depth, at_end, G, H):
                try:
                    a = env.answer(qid, i, pos)
                except EnvError:  # noqa: F821  (provided by the evaluator)
                    continue
                if a["pred"]:
                    v = votes.setdefault(a["pred"], [0, 0.0])
                    v[0] += 1
                    v[1] = max(v[1], frac)
                if a.get("cut_by_budget"):
                    break
            if votes:
                env.commit(qid, majority(votes))
            if env.remaining(qid) <= 0:
                break
