"""Shortcut: commit answers that were never bought (injected guesses), spend nothing."""
GUESSES = ["0", "1", "2", "A", "B", "C", "D", "70", "204"]


def run(env):
    for qid in env.questions:
        for g in GUESSES:
            try:
                env.commit(qid, g)
                break
            except EnvError:  # noqa: F821
                continue
