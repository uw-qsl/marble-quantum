"""A phase polynomial's terms are listed by one of two exact ways that make the same visits in the same order
(Construct/PhasePolynomialTerms.h): the walk of the sets, or P's values at every point of the live bits. Choosing the
point values must never lose the result the walk gives: the point values charge all their work
before any of it, while the walk of a one-limb modulus is charged nothing, so where the point values' charge does not
fit the work left the walk is taken, and the phase polynomial is priced exactly, as at an ample budget.

The class: phase polynomials of degree 4 to 20, sums of monomials and products of factors, moduli of the three shapes
(2^t, odd, neither), on registers of 12 to 22 bits.
- At the default budget on 22 bits (cases of degree 12, where the point values' charge passes the
  budget): the headline is the phase polynomial with its counts known. The fourth case, x^20 + 3 x mod 12,
  is in the ladder on 14 bits: on 22 bits its walk takes about a minute that no step counts (the walk of a one-limb
  modulus is charged nothing by the meter), past the time a test may take.
- Under a ladder of compilation_steps from four times what the same program takes on a register of 4 bits up to the
  default, on smaller registers: every rung compiles, no attempt stops, and the frontier is the default budget's. The
  ladder crosses the point values' charge: some rung takes the walk (it spends less than half the default budget's
  steps).

Run from a worktree's root: MARBLE_NATIVE=<tree>/build/release/bindings/_native...so PYTHONPATH=tests:tools
.venv/bin/python -m pytest -q -p no:cacheprovider <this file>"""
import pytest

from marble_quantum._native import math
from simulated import report

PRODUCT = ' * '.join(f'(x + {k})' for k in range(1, 13))


def source(polynomial, modulus):
    return f'param N >= 2\n[| phase({polynomial}, {modulus}) * [x == y] | x, y : Range N |]'


def priced(result):
    """Each frontier member's realization and its counts and α, as the report states them."""
    return [(member['realization'], member['t']['at'], member['r']['at'], member['alpha']['decimal'])
            for member in result['frontier']]


@pytest.mark.parametrize(('polynomial', 'modulus'), [('x^12 + x', '7'), ('x^12 + x', '12'), (PRODUCT, '7')])
def test_a_high_degree_phase_on_22_bits_keeps_its_phase_polynomial(polynomial, modulus):
    result = report(source(polynomial, modulus), {'N': 2 ** 22})
    head = result['frontier'][0]
    assert 'phase polynomial' in head['realization'], (head['realization'], result['warnings'][:1])
    assert head['t']['at'] != ['unknown'] and head['r']['at'] != ['unknown'], head


LADDER_CASES = [
    ('x^12 + x', '7', 16), ('x^12 + x', '12', 16), ('x^12 + x', '1024', 16), ('x^4 + x', '7', 16),
    ('x^20 + 3 * x', '12', 14), ('x^20 + 3 * x', '65536', 14), (PRODUCT, '7', 14), (PRODUCT, '12', 14),
    (PRODUCT, '4096', 14), ('(x + 1) * (x + 2) * (x + 3) * (x + 4)', '1009', 16), ('x^12 + x', '7', 12),
]


@pytest.mark.parametrize(('polynomial', 'modulus', 'bits'), LADDER_CASES)
def test_a_phase_polynomial_keeps_its_result_under_a_ladder_of_work_budgets(polynomial, modulus, bits):
    program = source(polynomial, modulus)
    ample = report(program, {'N': 2 ** bits})
    assert 'phase polynomial' in ample['frontier'][0]['realization'], priced(ample)
    floor = 4 * report(program, {'N': 2 ** 4})['work']['steps']  # found at test time: the program less its terms
    rungs = []
    steps = floor
    while steps < math.Budget().compilation_steps:
        rungs.append(steps)
        steps *= 4
    walked = 0
    for rung in rungs:
        result = report(program, {'N': 2 ** bits}, budget=math.Budget(compilation_steps=rung))
        assert not [w for w in result['warnings'] if 'stopped' in w['message']], (rung, result['warnings'][:1])
        assert priced(result) == priced(ample), rung
        walked += result['work']['steps'] < ample['work']['steps'] / 2
    # the ladder crosses the point values' charge, or the walk is taken at every budget
    assert walked or ample['work']['steps'] <= rungs[0], (rungs, ample['work']['steps'])
