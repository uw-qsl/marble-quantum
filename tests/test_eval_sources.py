"""Every eval program is the matrix its paper defines (eval/sources/check_sources.py): each family's checks, the
program's denotation against a reference written from the paper's printed equations at small sizes and every const
setting, each check as expected (SAME for the program, DIFFERENT for a control such as a misprint, which shows the
comparison tells matrices apart). Slips of this kind (a 2x block, a mirror, an open chain for a
ring, F1 for I + F1) differ from the paper's matrix."""
import sys
from pathlib import Path

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'eval' / 'sources'))
import check_sources as sources  # noqa: E402
from program import Report  # noqa: E402


@pytest.mark.parametrize('family', sources.FAMILIES)
def test_every_program_is_its_papers_matrix(family):
    report = Report(quiet=True)
    __import__(family).run(report)
    bad = [f'row {c.rows} {c.program} {c.label}: expected {c.expect}, max|diff| = {c.diff:.3e}'
           for c in report.checks if not c.ok]
    assert not bad, '\n'.join(bad)
    assert sum(c.expect == 'same' for c in report.checks) >= 10, family  # the family compares its programs
    assert any(c.expect == 'different' for c in report.checks), family  # and has controls that tell matrices apart


def test_a_written_file_is_read_as_its_matrix(monkeypatch):
    """In a file mode a program's matrix is its least-α circuit file's block times α (read by tests/qasm_sparse.py),
    with the tolerance that reading carries: the M/M/1 queue's at b = 2 is its model's generator."""
    import numpy as np
    from fractions import Fraction as F
    import markov
    import program
    monkeypatch.setattr(program, 'MODE', 'least α')
    ours = program.matrix('queue_mm1.mb', {'b': 2}, {'lam': F(1), 'mu': F(3, 2)})
    assert isinstance(ours, program.Written) and ours.unread is None and 0 < ours.tolerance < 1e-6
    states, transitions = markov.mm1(4, F(1), F(3, 2))
    reference = np.array(markov.generator(states, transitions, lambda s: s[0]), dtype=complex)
    assert np.abs(np.asarray(ours) - reference).max() <= ours.tolerance


def test_a_refused_programs_rewrite_is_skipped_with_its_reason(monkeypatch):
    """A program the language refuses, checked through a rewritten copy, has no file in the eval: in a file mode its
    matrix is not read, and the report counts the check as skipped, with why."""
    from fractions import Fraction as F
    import program
    monkeypatch.setattr(program, 'MODE', 'least α')
    source = (program.PROGRAMS / 'queue_mm1.mb').read_text()
    ours = program.matrix('queue_mm1.mb', {'b': 1}, {'lam': F(1), 'mu': F(3, 2)}, text=source)
    assert ours.unread == 'a program the language refuses, rewritten for its check'
    report = Report(quiet=True)
    assert report.compare(0, 'queue_mm1.mb', 'rewritten', ours, ours.copy()) is None
    assert report.skipped == [('0', 'queue_mm1.mb', 'rewritten', ours.unread)] and not report.checks


def test_a_wide_file_is_read_at_its_columns_or_deferred(monkeypatch):
    """A file past SIMULATED_COLUMNS codes (the kinetic energy at np = 2: 4,096) is read at the matrix's own columns
    where its estimated work is within LOCAL_WORK, and is then the denotation; past it, it is deferred with why, unless
    ALL (check_sources --all) reads it anyway."""
    import numpy as np
    import program
    monkeypatch.setattr(program, 'MODE', 'least α')
    monkeypatch.setattr(program, '_read', {})
    name, params = 'kinetic_first_quantized.mb', {'np': 2}
    monkeypatch.setattr(program, 'LOCAL_WORK', 1.0)
    deferred = program.matrix(name, params)
    assert deferred.unread.startswith('deferred to a larger machine (check_sources --all): 4096 columns, about ')
    monkeypatch.setattr(program, 'ALL', True)
    read = program.matrix(name, params)
    assert read.unread is None
    monkeypatch.setattr(program, 'MODE', 'denotation')
    assert np.abs(np.asarray(read) - program.matrix(name, params)).max() <= read.tolerance


def test_the_generators_shape_holds_in_a_file_mode(monkeypatch):
    """The Markov generators' shape (columns sum to 0, off-diagonals at least 0) read from their circuit files: each
    entry within the reading's tolerance, not exactly (an exact test would fail every written file)."""
    import hamiltonians
    import program
    monkeypatch.setattr(program, 'MODE', 'least α')
    report = Report(quiet=True)
    hamiltonians.generators(report)
    bad = [f'row {c.rows} {c.program} {c.label}: max|diff| = {c.diff:.3e}' for c in report.checks if not c.ok]
    assert not bad, '\n'.join(bad)
    assert sum('every column sums to 0' in c.label for c in report.checks) >= 10


def test_a_check_tells_a_program_from_a_control():
    """The comparison itself: a matrix against itself is SAME, against one entry changed by more than the tolerance it
    is DIFFERENT, and a shape mismatch is DIFFERENT."""
    import numpy as np
    report = Report(quiet=True)
    a = np.arange(6.0).reshape(2, 3)
    b = a.copy()
    b[1, 2] += 1e-9
    assert report.compare(0, 'p', 'self', a, a).same
    assert not report.compare(0, 'p', 'one entry', a, b).same
    assert not report.compare(0, 'p', 'shape', a, a.T).same
    assert report.compare(0, 'p', 'a control', a, b, expect='different').ok
