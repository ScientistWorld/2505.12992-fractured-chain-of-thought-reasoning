"""Paper variant (Table 1, 'H = -4'): buy the same answers as the reference, but select the committed
answer only among the late prefixes (the last quarter of each trajectory), discarding the noisier
early-depth answers. Coverage is unchanged; only the selection differs."""
import _ref


def run(env):
    _ref.EnvError = EnvError  # noqa: F821
    _ref.fractured(env, H=4, weight=lambda f: 1.0 if f >= 0.75 else 0.0)
