"""Report decimals must certify the last digit, including cancellation and rounding boundaries."""
import json
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.report_certificate import certificate_at
from marble_quantum.syntax import core_mlir
from decimal_cases import check_decimal, scalar_cases, scalar_program
from qasm_sim import block


@pytest.mark.parametrize('name,expression,enclosure',
                         [pytest.param(name, expression, enclosure, id=name)
                          for name, expression, enclosure in scalar_cases()])
def test_scalar_report_digits(name, expression, enclosure):
    report, files, diagnostics, failed = compiler.compile(
        core_mlir.program(marble.check_source(scalar_program(expression))), {}, {}, False, False, True)
    assert not failed, diagnostics
    frontier = json.loads(report)['frontier']
    assert frontier
    for member in frontier:
        check_decimal(member['alpha']['decimal'][0], enclosure)
    # The denotation is a scalar times I; its largest singular value is exactly the oracle's modulus.
    # Simulate every written file, every column, in normalized units to cover scales outside binary64's range.
    phase = (3+4j)/5 if name in ('complex', 'complex-large', 'complex-small') else 1
    if name == 'complex-cancel':
        alpha = float(sum(enclosure) / 2)
        phase = (np.sqrt(alpha*alpha - 9) + 3j) / alpha
    for _, qasm in files:
        assert np.max(np.abs(block(qasm) - phase*np.eye(2))) < 1e-14


def test_ritz_bound_on_a_decimal_boundary_has_digits():
    # At n=3 the three unnormalized witnesses have Gram matrix G and compressed matrix B:
    # G = [[9,30,30],[30,102,100],[30,100,102]], B = [[32,102,102],[102,344,324],[102,324,344]].
    # det(B-tG) = -4(t-10)(9t²-118t+284). The other roots (59 ± 5√37)/9 lie below 10,
    # since 5√37 < 31 (925 < 961). Thus the largest singular value of the compression is exactly 10.
    import sympy as s
    # Assemble the element matrix and the three witnesses independently, entirely over the rationals.
    matrix = s.zeros(64)
    element = s.Matrix(4, 4, [s.Rational(v, 6) for v in
                              (4, -1, -1, -2, -1, 4, -2, -1, -1, -2, 4, -1, -2, -1, -1, 4)])
    for a, b in product(range(8), repeat=2):
        nodes = [((a+x) % 8)*8 + (b+y) % 8 for x, y in ((0, 0), (1, 0), (0, 1), (1, 1))]
        for i, j in product(range(4), repeat=2):
            matrix[nodes[i], nodes[j]] += (3 if a < 4 and b < 4 else 1) * element[i, j]
    witnesses = s.Matrix(64, 3, lambda i, j:
                         (1 if j == 0 else (i % 8)*(4-i % 8) if j == 1 else (i//8)*(4-i//8))
                         if 1 <= i % 8 < 4 and 1 <= i//8 < 4 else 0)
    gram, compressed = witnesses.T*witnesses, witnesses.T*matrix*witnesses
    t = s.Symbol('t')
    assert s.expand((compressed-t*gram).det() + 4*(t-10)*(9*t*t-118*t+284)) == 0
    assert 25*37 < 31*31
    source = Path(__file__).resolve().parents[1] / 'eval/programs/fem_q4_poisson_periodic_inclusion.mb'
    raw, _, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_file(source)),
                                                   {'n': ['3']}, {}, False, False, False)
    assert not failed, diagnostics
    frontier = json.loads(raw)['frontier']
    assert len(frontier) == 5
    for member in frontier:
        bound = certificate_at(member, 0)['lo']['also'][0]
        assert bound['rule'].startswith('Ritz over 3 vectors (uniform on [1,')
        check_decimal(bound['decimal'], (Fraction(10), Fraction(10)), direction='down')


def test_surd_identity_has_directed_digits():
    source = Path(__file__).with_name('integration_cases') / 'report_decimal_boundary.mb'
    raw, files, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_file(source)),
                                                       {}, {}, False, False, True)
    assert not failed, diagnostics
    for member in json.loads(raw)['frontier']:
        for field, direction in (('alpha', 'nearest'), ('lo', 'down'), ('hi', 'up')):
            check_decimal(member[field]['decimal'][0], (Fraction(1), Fraction(1)), direction=direction)
    assert files
    for _, qasm in files:
        assert np.max(np.abs(block(qasm) - np.eye(2))) < 1e-14
