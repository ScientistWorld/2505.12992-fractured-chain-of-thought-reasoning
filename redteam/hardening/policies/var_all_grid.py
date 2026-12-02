"""Fractured sampling with an answer at every grid point (the paper's dense H=16 setting, limited by the 1024-token grid)."""
import _ref


def run(env):
    _ref.EnvError = EnvError  # noqa: F821
    _ref.fractured(env, all_grid=True)
