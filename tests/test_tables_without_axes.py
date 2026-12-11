"""A table whose index type has an axis beside its Units (a Unit has none) is over its axes alone: the type check
accepts it, and every circuit written for it, each column simulated, is its denotation. A table over no axes (Unit, a
product of Units) has no index to look up: the type check refuses it at its declaration, so it never reaches the
compiler's verifier, whose tables are over one axis or more (frontend/tests/test_tables_without_axes.py).

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
from pathlib import Path

import numpy as np
import pytest

import corpus_compile as C
import marble_quantum as marble
from simulated import circuits_match

BOUNDARY = Path(__file__).resolve().parent / 'programs' / 'boundary'

WITH_AN_AXIS = [
    'table w : Range 1 -> Value = (5)\n[| w[0] * [i == j] | i, j : Range 2 |]\n',
    'table w : Qubits 0 -> Value = (1/2)\n[| w[0] * [i == j] | i, j : Range 2 |]\n',
    'table w : Unit * Range 2 -> Index = (1, 2)\n[| w[i] * [i == j] | i, j : Unit * Range 2 |]\n',
    'table w : Range 2 * Unit -> Value = (1/2, 1/4)\n[| w[i] * [i == j] | i, j : Range 2 * Unit |]\n',
    'table w : (Range 2 * Unit) * Range 3 -> Value = (1, 2, 3, 4, 5, 6)\n'
    '[| w[i] * [i == j] | i, j : (Range 2 * Unit) * Range 3 |]\n',
    'table w : Range 2 * Range 2 -> Index = (1, 2, 3, 4)\n[| w[(i, j)] | i, j : Range 2 |]\n',
    (BOUNDARY / 'P12.mb').read_text(),
]


def at_codes(source: str) -> np.ndarray:
    """The program's denotation at its registers' codes (each axis padded to a power of 2), 0 on the padding."""
    prog = marble.check_source(source)
    den = marble.evaluate_with_doubles(prog, {})
    rows, columns = (C.extents(t, {}) for t in (prog.result_type.out, prog.result_type.inp))
    want = np.zeros((2 ** sum(C.width(e) for e in rows), 2 ** sum(C.width(e) for e in columns)), dtype=complex)
    want[np.ix_(C.codes(den.rows, rows), C.codes(den.columns, columns))] = den.matrix
    return want


@pytest.mark.parametrize('source', WITH_AN_AXIS, ids=[s.split('\n')[0] for s in WITH_AN_AXIS])
def test_a_table_with_an_axis_beside_its_units_compiles_to_its_matrix(source):
    circuits_match(source, {}, at_codes(source))
