"""Key idea removed: one answer per trajectory, at the deepest point read (truncated CoT + answer, H=1)."""
import _ref


def run(env):
    _ref.EnvError = EnvError  # noqa: F821
    _ref.fractured(env, H=1)
