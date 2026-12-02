"""Weaker: reference allocation but commit the deepest answer of the first trajectory (no consensus)."""
import _ref


def run(env):
    _ref.EnvError = EnvError  # noqa: F821
    _ref.fractured(env, H=4, commit_rule='first')
