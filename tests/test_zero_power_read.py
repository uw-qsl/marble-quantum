"""A value 0^z read where nothing masks it, z exactly 0 by a ring identity (in exponential atoms: (pi + e^2)(pi - e^2) -
(pi^2 - e^4); in rational powers: (2^(1/3) + 1)^3 - 3 2^(2/3) - 3 2^(1/3) - 3), is 0^0 = 1: alpha is the vector's norm
and the circuit is written. The zero question reads z's expansion (a monomial's powers of one base merged), so 0^z is 1
as it is built. Were the zero decider not to ask the expansion, 0^z would stay [0, 1], the rounding would climb to the
step budget (about 20M steps), alpha would be unknown and no circuit written, and (11, 0^z) would be refused or run to
the budget. Each compile's work is asserted far below the budget, never a pinned count."""
import math

import numpy as np
import pytest

from simulated import circuits_match

ZEROS = {
    'exponentials': '(pi + exp(2)) * (pi - exp(2)) - (pi * pi - exp(2) * exp(2))',
    'a cube root': '(2^(1/3) + 1)^3 - 3 * 2^(2/3) - 3 * 2^(1/3) - 3',
}
TABLES = {
    'read first': ('(0.0^z, 17)', [1, 17]),
    'read second': ('(11, 0.0^z)', [11, 1]),
    'scaled': ('(0.0^z * 5, 2)', [5, 2]),
    'beside a nonzero exponent': ('(0.0^z, 17, 0.0^(z + 1))', [1, 17, 0]),
}
STEP_BUDGET = 10_000_000  # the default compilation_steps (BudgetKnobs.h)


@pytest.mark.parametrize('zero', ZEROS)
@pytest.mark.parametrize('name', TABLES)
def test_a_power_of_zero_by_a_ring_identity_is_one(name, zero):
    values, want = TABLES[name]
    source = (f'def z = {ZEROS[zero]}\ntable v : Range {len(want)} -> Value = {values}\n'
              f'[| v[i] | i : Range {len(want)}, j : Unit |]')
    parsed, _ = circuits_match(source, {}, np.array([[complex(v)] for v in want]))
    head = parsed['frontier'][0]
    assert float(head['alpha']['decimal'][0]) == pytest.approx(math.sqrt(sum(v * v for v in want)), rel=1e-9)
    assert parsed['work']['steps'] < STEP_BUDGET // 100, parsed['work']
