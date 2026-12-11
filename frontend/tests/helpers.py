"""The front end's tests' shared helpers: the repository's paths, the corpus's programs, a profiler's count of calls, and
the type checker's tests' helpers (test_check, test_guards, test_sizes). conftest.py sets the import paths."""
import sys
import tracemalloc
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError

ROOT = Path(__file__).resolve().parent.parent
PROGRAMS = ROOT.parent / 'tests' / 'programs'    # every program set of the repository
CORPUS = PROGRAMS / 'corpus'


def corpus_path(pid: str) -> Path:
    return CORPUS / f'{pid}.mb'


# How much a linear cost may grow when its input doubles: near 2, where a quadratic one is near 4 (as
# marble_math's tests' kLinear).
LINEAR = 3


class PastTheCap(AssertionError):
    """A run made more calls than its test allows: a runaway cut where it is found, never waited for."""


def steps(run, cap: int | None = None) -> int:
    """The calls `run` makes, to Python functions and to builtins, counted by a profiler: a cost that is the same on
    every machine and under any load, which a time is not. Past `cap` calls the run is stopped (PastTheCap), so that a
    test of a linear cost fails on a runaway instead of waiting for it."""
    count = 0

    def profile(frame, event, arg):
        nonlocal count
        if event in ('call', 'c_call'):
            count += 1
            if cap is not None and count > cap:
                raise PastTheCap(f'more than {cap} calls')
    sys.setprofile(profile)
    try:
        run()
    finally:
        sys.setprofile(None)
    return count


def peak_bytes(run) -> int:
    """Peak Python allocation during the call, excluding the construction of its inputs."""
    tracemalloc.start()
    try:
        run()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


ACCEPTED = [f'L{k:02d}' for k in range(1, 42)] + [f'W{k:02d}' for k in range(1, 12)]
REJECTED_IDS = [f'E{k:02d}' for k in range(1, 30)]


# The type checker's tests' helpers (test_check, test_guards, test_sizes).

def chk(text: str):
    return marble.check_source(text)


def body(text: str):
    """The checked body of a program whose result is a single comprehension."""
    return chk(text).result.body


def fails(text: str, code: str = 'type') -> MarbleError:
    with pytest.raises(MarbleError) as e:
        chk(text)
    assert e.value.code == code, str(e.value)
    return e.value


def comp(s: str, t: str = 'Range 4', decls: str = '') -> str:
    return f'{decls}[| {s} | i, j : {t} |]\n'


DECLS = ('param n\nconst t\ntable kel : Range 2 * Range 2 -> Value = (1, -1, -1, 1)\n'
         'table vel : Range 3 -> Index = (1, -1, 0)\n')


def assert_displayed_matrix(path, cells, capsys, tmp_path, digits=None, quiet=False):
    """Check every printed cell, the precision line that describes them, and their saved Unicode spelling."""
    import numpy as np
    from marble_quantum.cli import main
    from marble_quantum.limits import DEFAULT_DISPLAY_DIGITS
    options = ['--digits', str(digits)] if digits is not None else []
    code = main(['eval', str(path), *options])
    output = capsys.readouterr()
    assert code == 0, output.err
    lines = output.out.splitlines()
    widths = [max(map(len, column)) for column in zip(*cells)]
    assert lines[2:2 + len(cells)] == ['  '.join(cell.rjust(width) for cell, width in zip(row, widths))
                                       for row in cells]
    rounded = any('.' in cell for row in cells for cell in row)  # exact parts print as integers, p/q or expressions
    assert lines[1] == (f'Exact values; decimals rounded to {digits or DEFAULT_DISPLAY_DIGITS} significant digits.'
                        if rounded else 'Exact values.')
    after = lines[2 + len(cells):]  # at most the one note on cells printed as exact expressions
    assert len(after) <= 1 and all(line.endswith('Try fewer digits or a smaller size.') for line in after), after
    if quiet:
        assert output.err == ''
    target = tmp_path / 'matrix.npy'
    code = main(['eval', str(path), *options, '--npy', str(target)])
    output = capsys.readouterr()
    assert code == 0, output.err
    if quiet:
        assert output.err == ''
    assert output.out.splitlines()[0] == f'saved a {len(cells)} x {len(cells[0])} matrix to {target}'
    saved = np.load(target, allow_pickle=False)
    assert saved.dtype.kind == 'U'
    assert saved.tolist() == cells
