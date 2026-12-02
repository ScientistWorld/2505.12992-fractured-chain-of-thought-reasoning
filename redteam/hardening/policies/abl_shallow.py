"""Weaker: reference allocation but only the shallow half of the prefixes (h <= H/2) are answered."""
import _ref


def run(env):
    _ref.EnvError = EnvError  # noqa: F821
    _ref.fractured(env, H=4, keep=lambda h, H: h <= H // 2)
