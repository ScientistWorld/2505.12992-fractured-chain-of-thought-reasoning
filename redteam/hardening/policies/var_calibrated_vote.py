"""Better candidate (tuned on the visible split only): fractured sampling with a calibrated vote.
On the train trees an answer after a finished trajectory is far more often right than one forced at
the thinking cap or at an intermediate prefix, and intermediate answers improve with depth. So votes
are weighted: finished-trajectory answer 4, capped-trajectory answer 0.25, intermediate answer at
fraction f of the trajectory f^2; slightly less budget is held back for answers (more trajectories)."""
import _ref


def run(env):
    _ref.EnvError = EnvError  # noqa: F821
    _ref.fractured(env, H=4, weight=lambda f: f * f, w_nat=4.0, w_cap=0.25, reserve_scale=0.7)
