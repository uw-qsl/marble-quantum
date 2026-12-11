"""A decimal of an exact zero is decided, not climbed for for an algebraic atom of degree above two
too: sqrt((2^(1/3) + 1)^3 - 3 * 2^(2/3) - 3 * 2^(1/3) - 3) + [i == j] took 19,984,583 steps (43 s
of CPU, the whole of tests/test_soundness_review.py's unwritable-angle test) while its neighbours took
2,163 and 7,887: the formal expansion merged a monomial's square roots and its exponentials, not its rational powers,
and the zero decider never asked the expansion.

The property: the work is flat in what the budget allows. Each value below is 0 by a
ring identity once a monomial's powers of one base merge (a^3 = 2 for a = 2^(1/3), 2^(1/3)·2^(1/6) = 2^(1/2), a^4 =
2·a, e^(1/3)·e^(2/3) = e); its compile takes the same steps under a step budget and under twice it, and a small share
of either."""
import json

import pytest

import native_override  # noqa: F401  (the build MARBLE_NATIVE names, before marble loads one)
import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir

ZEROS = {
    'a cube root, (a + 1)^3': '(2^(1/3) + 1)^3 - 3 * 2^(2/3) - 3 * 2^(1/3) - 3',
    'a cube root, (a + 1)(a^2 - a + 1)': '(2^(1/3) + 1) * (2^(2/3) - 2^(1/3) + 1) - 3',
    'a cube root of 5, (a - 1)^3': '(5^(1/3) - 1)^3 - 4 + 3 * 5^(2/3) - 3 * 5^(1/3)',
    'a cube root, (a + 1)^4: a whole part': '(2^(1/3) + 1)^4 - 6 * 2^(1/3) - 6 * 2^(2/3) - 9',
    'unlike denominators': '(2^(1/3) + 1) * (2^(1/6) + 1) - 2^(1/2) - 2^(1/3) - 2^(1/6) - 1',
    'exponentials, (e^(1/3) + 1)^3': '(exp(1/3) + 1)^3 - exp(1) - 3 * exp(2/3) - 3 * exp(1/3) - 1',
    'a square root and a fourth power of a fourth root': '(3^(1/2) + 1) * (3^(1/2) - 1) - 2 + (3^(1/4))^4 - 3',
    'square roots': '(sqrt(2) + sqrt(3))^2 - 5 - 2 * sqrt(6)',
}
# The two step budgets the climb ran to (the compilation's and a size's certificate: 10,145,075 steps at
# compilation_steps = 150,000 alone), both set small, so that a compile that climbs to them ends in about a second;
# the neighbours take 2,163 and 7,887 steps, far inside the smaller one.
SMALLER, LARGER = 150_000, 300_000


def steps_within(body, steps):
    core = core_mlir.program(marble.check_source(f'[| sqrt({body}) + [i == j] | i, j : Qubits 1 |]\n'))
    out = compiler.compile(core, {}, lower=False, budget=math.Budget(compilation_steps=steps, certificate_steps_per_size=steps))
    report = json.loads(out[0])
    return report['work']['steps'], [m['alpha']['decimal'] for m in report['frontier']]


@pytest.mark.parametrize('name', ZEROS)
def test_a_zero_by_a_ring_identity_in_a_roots_powers_takes_the_same_work_under_any_budget(name):
    try:
        smaller, larger = steps_within(ZEROS[name], SMALLER), steps_within(ZEROS[name], LARGER)
    except compiler.CompilerError as error:
        pytest.fail(f'{name}: {str(error)[:200]}')
    assert smaller == larger, (name, smaller, larger)
    assert smaller[0] < SMALLER // 4, (name, smaller)
