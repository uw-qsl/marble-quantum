"""The given oracle runs and its self-checks pass."""
import corpus_matrices


def test_oracle_selfcheck(capsys):
    assert corpus_matrices.selfcheck()


def test_oracle_cases_evaluate():
    for pid, params, consts in corpus_matrices.CASES:
        corpus_matrices.matrix(pid, params, consts)
