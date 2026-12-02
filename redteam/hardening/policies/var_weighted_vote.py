"""Reference allocation (H=4), votes weighted by prefix depth (later prefixes are more accurate, the paper's Figure 6 / Table 1 'H=-4' observation)."""
import _ref


def run(env):
    _ref.EnvError = EnvError  # noqa: F821
    _ref.fractured(env, H=4, weight=lambda f: f)
