"""The work of deciding whether an angle is a rational multiple of π (marble_math's ExactExprs::pi_multiple_of) does not
grow with the size an argument's powers carry. Building an algebraic number from the digits of 2^(np − 1) for the
kinetic energy's angle arccos(½·√(2P − 2) / √(P − 1)), P = 2^(np − 1), is work linear in np (1.18M steps at np = 10^6;
leaving it undecided takes about 990 steps).

The class: arccos, arctan and arg of √(c·a) / √a, a a sum with a power of 2 kept open (a = 2^(np − 1) − 1 and two
others), np = 10^3 .. 10^6. √(c·a)/√a is √c by a symbolic cancellation, the angle a size-free constant, so the turn is
decided (π/4, π/6, π/3, π/3) at work flat in np. An argument that depends on np (arccos(1/√(2^np + 1))) has no such
form: the decision declines, the work flat as well."""
from fractions import Fraction

import growth
import pytest

import native_override  # noqa: F401  first: MARBLE_NATIVE
from marble_quantum._native import math as native

LADDER = [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6]
RADICANDS = ['(2^({n} - 1) - 1)', '(2^({n} - 1) + 1)', '(3 * 2^{n} - 5)']

# (angle written with a radicand a, c, the multiple of π)
FAMILY = [
    ('arccos(sqrt(2 * {a}) / (2 * sqrt({a})))', Fraction(1, 4)),
    ('arccos(sqrt(3 * {a}) / (2 * sqrt({a})))', Fraction(1, 6)),
    ('arctan(sqrt(3 * {a}) / sqrt({a}))', Fraction(1, 3)),
    ('arg(1 + I * sqrt(3 * {a}) / sqrt({a}))', Fraction(1, 3)),
]
DEPENDS = ['arccos(1 / sqrt(2^{n} + 1))', 'arctan(2^{n} + 1)', 'arccos(1 / (2^{n} + 1))']


def decide(text):
    budget = native.Budget()
    budget.number_bits = 1024  # the compiler's digit limit for a power it writes (kEnclosureBits.back()): past it, open
    x = native.ExactExpressions(budget)
    angle = x.parse(text)
    before = x.work_spent
    holds, multiple = angle.pi_multiple()
    return holds, multiple, x.work_spent - before


@pytest.mark.parametrize('radicand', RADICANDS)
@pytest.mark.parametrize('form, want', FAMILY, ids=[f[0].split('(')[0] + str(f[1]) for f in FAMILY])
def test_a_root_quotient_over_a_power_is_decided_at_work_flat_in_the_size(form, want, radicand):
    results = [decide(form.format(a=radicand.format(n=n))) for n in LADDER]
    for n, (holds, multiple, _) in zip(LADDER, results):
        assert holds == native.Tri.true_ and multiple == want, (n, holds, multiple)
    works = [w for *_, w in results]
    assert growth.order(list(zip(LADDER, works))) <= 0.25, works


@pytest.mark.parametrize('form', DEPENDS)
def test_an_argument_that_depends_on_the_size_is_declined_at_work_flat_in_the_size(form):
    results = [decide(form.format(n=n)) for n in LADDER]
    for n, (holds, _, _) in zip(LADDER, results):
        assert holds != native.Tri.true_, n
    works = [w for *_, w in results]
    assert growth.order(list(zip(LADDER, works))) <= 0.25, works
