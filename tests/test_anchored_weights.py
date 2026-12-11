"""Weights that depend on the index on an anchored family:
the eval's operator written with the two idioms the table-size help names (a periodic table read at the
index, a modular hash of the index), compiled with the weights as an anchored family and simulated against the dense
denotation, and its cost compared with the loader's: efficient, with the rotations polynomial in the qubits.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

TABLE = '(0.31, -0.72, 0.15, 0.94, -0.48, 0.66, -0.09, 0.53, -0.87, 0.24)'
HASH = '(((137 * p * p + 59 * p + 11) mod 101) / 101 - 1/2)'
HEISENBERG = '(sum p : Range (n - 1). X(p) @ X(p + 1) + Y(p) @ Y(p + 1) + Z(p) @ Z(p + 1))'
PROGRAMS = {
    'field, a periodic table': (f'param n >= 1\ntable hz : Range 10 -> Value = {TABLE}\nuse pauli(Qubits n)\n'
                                'sum p : Range n. hz[p mod 10] * Z(p)\n'),
    'field, a modular hash': f'param n >= 1\nuse pauli(Qubits n)\nsum p : Range n. {HASH} * Z(p)\n',
    'Heisenberg in a periodic field': (f'param n >= 2\ntable hz : Range 10 -> Value = {TABLE}\nuse pauli(Qubits n)\n'
                                       f'{HEISENBERG} + (sum p : Range n. hz[p mod 10] * Z(p))\n'),
    'Heisenberg in a hashed field': (f'param n >= 2\nuse pauli(Qubits n)\n'
                                     f'{HEISENBERG} + (sum p : Range n. {HASH} * Z(p))\n'),
    'a field on the bonds': (f'param n >= 2\ntable hz : Range 10 -> Value = {TABLE}\nuse pauli(Qubits n)\n'
                             'sum p : Range (n - 1). hz[p mod 10] * (X(p) @ X(p + 1) + Z(p))\n'),
}


@pytest.mark.parametrize('name', sorted(PROGRAMS))
def test_the_circuit_is_the_denotation(name):
    prog = marble.check_source(PROGRAMS[name])
    for n in (2, 3, 4, 5):
        text, runs, _ = compiler.simulate_columns(core_mlir.program(prog), {'n': [str(n)]}, {}, list(range(2 ** n)))
        report = json.loads(text)
        best = report['frontier'][0]  # the headline, whose circuit is the one simulated (runs[0])
        assert best['headline'] in ('both', 'least α'), best['headline']
        assert 'anchored' in best['realization'], (n, best['realization'])
        rows, cols, nonzeros, error, _ = runs[0]
        assert not error, error
        alpha = float(best['alpha']['decimal'][0])
        want = marble.evaluate_with_doubles(prog, {'n': n}, {}).matrix
        got = np.zeros_like(want)
        for c, nz in enumerate(nonzeros):
            for r, a in nz:
                got[r, c] = alpha * a
        assert np.max(np.abs(got - want)) < 1e-8, (name, n)


def test_the_alpha_is_the_sum_of_the_weights():
    prog = core_mlir.program(marble.check_source(PROGRAMS['field, a periodic table']))
    text, _, _, _ = compiler.compile(prog, {'n': ['4', '13', '100', str(2 ** 100)]}, {}, False, False, False)
    best = json.loads(text)['frontier'][0]
    field = [0.31, -0.72, 0.15, 0.94, -0.48, 0.66, -0.09, 0.53, -0.87, 0.24]
    for k, n in enumerate((4, 13, 100)):
        want = sum(abs(field[p % 10]) for p in range(n))
        assert abs(float(best['alpha']['decimal'][k]) - want) < 1e-8 * want
    # 2^100 index values: the periodic sum costs one period and a remainder, not 2^100 terms
    assert abs(float(best['alpha']['decimal'][3]) / 2 ** 100 - 0.499) < 1e-6


def test_the_rotations_are_polynomial_in_the_qubits():
    """R: two preparations of 2^W - 1 rotations on the index's W = w(n) qubits, against the loader's 2^(n + 8)."""
    prog = core_mlir.program(marble.check_source(PROGRAMS['field, a periodic table']))
    text, _, _, _ = compiler.compile(prog, {'n': ['8', '100']}, {}, True, False, False)
    best = json.loads(text)['frontier'][0]
    assert best['efficient'] is True
    assert '2^w(n)' in best['r']['expression'], best['r']['expression']


@pytest.mark.parametrize('name', sorted(PROGRAMS))
def test_the_certificates_bounds_hold(name):
    from test_certificate_soundness import check
    check(marble.check_source(PROGRAMS[name]), [{'n': n} for n in (2, 3, 4, 5, 6)], {})
