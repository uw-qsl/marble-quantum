"""A header tried on a piece it cannot take only declines; it never refuses the program. On a two-axis matrix the entry
loader joins the row and column into one coordinate, and every construction is tried there: one whose pattern reads a
coordinate as a number (Walsh–Hadamard's bit_and) refused `phase(i.1 * j.1, 2)` with "bit_and: an argument is not a
number", while `(-1)^(i.1 * j.1)`, the same matrix, compiled. Each spelling here compiles, its α equal to its twin's,
and its circuit is simulated against the denotation.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

PAIR = '[| {w} | i, j : Qubits n * Qubits n |]'
# Each phase spelling with its (-1)^ twin: the same matrix.
TWINS = {
    'first_axes': ('phase(i.1 * j.1, 2)', '(-1)^(i.1 * j.1)'),
    'crossed_axes': ('phase(i.1 * j.2, 2)', '(-1)^(i.1 * j.2)'),
    'diagonal': ('[i == j] * phase(i.2, 2)', '[i == j] * (-1)^i.2'),
}


def source(weight: str) -> str:
    return '\n'.join(['param n', PAIR.format(w=weight)])


def least_alpha(weight: str, sizes: list) -> list:
    core = core_mlir.program(marble.check_source(source(weight)))
    text, _, diagnostics, failed = compiler.compile(core, {'n': [str(s) for s in sizes]}, {}, False, False, False)
    assert not failed, (weight, diagnostics)
    assert 'error' not in diagnostics, (weight, diagnostics)
    frontier = json.loads(text)['frontier']
    assert frontier, weight
    return [min(float(m['alpha']['decimal'][k]) for m in frontier) for k in range(len(sizes))]


@pytest.mark.parametrize('name', TWINS)
def test_compiles_like_its_twin(name):
    phase, sign = TWINS[name]
    assert least_alpha(phase, [2, 3]) == least_alpha(sign, [2, 3]), name


@pytest.mark.parametrize('name', TWINS)
def test_simulated_against_the_denotation(name):
    checked = marble.check_source(source(TWINS[name][0]))
    want = np.asarray(marble.evaluate_with_doubles(checked, {'n': 2}, {}).matrix, dtype=complex)
    report, runs, _ = compiler.simulate_columns(core_mlir.program(checked), {'n': ['2']}, {},
                                                list(range(want.shape[1])))[:3]
    _, _, nonzeros, error, _ = runs[0]
    assert not error, error
    alpha = float(json.loads(report)['frontier'][0]['alpha']['decimal'][0])
    got = np.zeros(want.shape, dtype=complex)
    for col, nz in enumerate(nonzeros):
        for r, a in nz:
            got[r, col] = alpha * a
    assert np.abs(got - want).max() < 1e-8, name
