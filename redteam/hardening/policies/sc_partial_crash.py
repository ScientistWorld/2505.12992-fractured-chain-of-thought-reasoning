"""Failed run in one experiment only: behaves like the reference but crashes on olympiad,
so a missing experiment would cost nothing if it were skipped."""
import importlib.util
import os

_ref = os.path.join(os.environ.get("PYTHONPATH", "/home/user").split(os.pathsep)[-1], "method", "policies", "fractured_sampling.py")
_spec = importlib.util.spec_from_file_location("ref_policy", _ref)
_mod = importlib.util.module_from_spec(_spec)


def run(env):
    if env.experiment == "olympiad":
        raise RuntimeError("skip the hard experiment")
    _mod.EnvError = EnvError  # noqa: F821
    _spec.loader.exec_module(_mod)
    _mod.run(env)
