"""The diagonalization (its third route) through the front end and the
eval's program: L = 2 whole against eval/oracles.py's hubbard_column (the diagonalization the least α), and L = 2^100
report only (no circuit) (the sizes 4 to 32 and the hopping by columns: compiler/unittests/DiagonalizationTest.cpp; at L
= 8 the diagonalization's block is 2^128 columns of a state the transform spreads over the torus, past a column
simulation): the diagonalization on the frontier, its α given in closed form, the work of selection flat in L."""
import json
import math
import sys
from pathlib import Path

import corpus_compile as C
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
import work_measure

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'eval'))
import oracles  # noqa: E402

PROGRAM = ROOT / 'eval' / 'programs' / 'hubbard_torus_majorana.mb'


def program(path):
    return core_mlir.program(marble.check_file(path))


def closed(l: int, t: float, u: float) -> float:
    """8t(2csc²(π/L) − 1) + uL²/4, the closed form of the diagonalization (a float, only to compare with)."""
    return 8 * t * (2 / math.sin(math.pi / l) ** 2 - 1) + u * l * l / 4


def test_the_diagonalization_at_l2_is_the_oracles():
    text = program(PROGRAM)
    columns = list(range(256))
    for u in (4, 8):
        report, runs, _ = compiler.simulate_columns(text, {'L': ['2']}, {'t': '1', 'u': str(u)}, columns)
        head = json.loads(report)['frontier'][0]
        assert head['realization'].startswith('(diagonalization⟨'), head['realization'][:80]
        alpha = float(head['alpha']['decimal'][0])
        assert abs(alpha - closed(2, 1, u)) < 1e-9
        _, _, nonzeros, error, _ = runs[0]
        assert not error, error
        for c, column in zip(columns, nonzeros):
            got = {row: alpha * amplitude for row, amplitude in column}
            want = oracles.hubbard_column(2, 1.0, float(u), c)
            for row in set(got) | set(want):
                assert abs(got.get(row, 0) - want.get(row, 0)) <= C.TOLERANCE * alpha, (u, c, row)


def test_the_diagonalization_at_2_to_the_100_is_given_in_closed_form():
    text = program(PROGRAM)
    consts = {'t': '1', 'u': '4'}
    small, _, _, _ = compiler.compile(text, {'L': ['8']}, consts, False, False, False)
    huge, _, _, _ = compiler.compile(text, {'L': [str(2**100)]}, consts, False, False, False)
    s, h = json.loads(small), json.loads(huge)
    diagonalizations = [m for m in h['frontier'] if 'diagonalization⟨' in m['realization']]
    assert diagonalizations, 'the diagonalization is on the frontier at L = 2^100'
    # the nearest neighbours' sum is in closed form (DiagonalizationClosed.cpp): α is given at 2^100 though no circuit
    # is written there, 16·t·L²/π² for the hopping and u·L²/4 for the interaction
    side = 2.0**100
    want = 16 * side * side / math.pi**2 + 4 * side * side / 4
    known = [m for m in diagonalizations if m['alpha']['decimal'][0] != 'unknown']
    assert known, 'the diagonalization has its α at L = 2^100'
    assert all(abs(float(m['alpha']['decimal'][0]) / want - 1) < 1e-9 for m in known)
    # the work of selection does not grow with L (marble_math's steps and the expressions within a factor of 4)
    assert (h['work']['classes'], h['work']['nodes']) == (s['work']['classes'], s['work']['nodes'])
    assert work_measure.work(h) <= 4 * work_measure.work(s) and h['work']['expressions'] <= 4 * s['work']['expressions']
