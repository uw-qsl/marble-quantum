"""Questions about products and sums of comparisons, against the canonical form as the oracle. Two sums of products of
one comparison and weights are equal exactly where their canonical forms are, in both orders, and a sum reads exactly
the variables of its canonical form: a summand's weight kept as its factors must not stand for the sum's weight. The
domains put the point that refutes an equality outside each comparison's support (x = 3 or 29), so the comparison
products decide alone."""
import itertools
import random
import re

import pytest

from marble_quantum._native import math


def _program(domain, scope_spec):
    ctx = math.Context(math.Domain(domain))
    formulas = math.Formulas()
    scope = {name: [ctx.parse(extent) for extent in extents] for name, extents in scope_spec}
    return ctx, formulas, scope


def _canonical(ctx, f, scope):
    return str(math.canonical(ctx, f, scope))


_WEIGHTS = ['N', 'N + 1', 'N + 2', '2', '$y', '$y + 1', '$y + 5', '2 - $y', 'N * $y', '3']
_PREDICATES = ['[$x == 0]', '[$x < 3]', '[$x == $y]']


def _sums(rng, count):
    for _ in range(count):
        predicate = rng.choice(_PREDICATES)
        terms = [f'({rng.choice(_WEIGHTS)}) * {predicate}' for _ in range(rng.randint(1, 3))]
        signs = [rng.choice([' + ', ' - ']) for _ in terms[1:]]
        yield predicate, terms[0] + ''.join(s + t for s, t in zip(signs, terms[1:]))


@pytest.mark.parametrize('domain', ['N >= 5', 'N >= 40'])
def test_equality_of_sums_of_comparison_products_is_canonical_equality(domain):
    ctx, formulas, scope = _program(domain, [('x', ['N']), ('y', ['N'])])
    rng = random.Random(7)
    by_predicate = {}
    for predicate, text in _sums(rng, 120):
        by_predicate.setdefault(predicate, []).append(text)
    problems = []
    for texts in by_predicate.values():
        for a_text, b_text in itertools.combinations(texts[:25], 2):
            a, b = math.parse_formula(formulas, a_text), math.parse_formula(formulas, b_text)
            same = _canonical(ctx, a, scope) == _canonical(ctx, b, scope)
            if math.formula_equal(ctx, a, b, scope) != same or math.formula_equal(ctx, b, a, scope) != same:
                problems.append((a_text, b_text, same))
    assert not problems, problems[:5]


def test_reads_of_a_sum_of_comparison_products_are_its_canonical_forms():
    ctx, formulas, scope = _program('N >= 5', [('x', ['N']), ('y', ['N'])])
    rng = random.Random(11)
    problems = []
    for _, text in _sums(rng, 200):
        f = math.parse_formula(formulas, text)
        canonical = _canonical(ctx, f, scope)
        expected = {name for name in ('x', 'y') if re.search(r'\$' + name + r'\b', canonical)}
        got = {name for name, _ in math.reads(ctx, f, scope)}
        if got != expected:
            problems.append((text, canonical, got))
    assert not problems, problems[:5]


def test_a_sum_whose_first_summand_matches_is_not_equal_to_that_summand():
    """Each pair's canonical forms differ (asserted first): [N - 7 == 0] is undecided on N >= 5, where [N - 3 == 0]
    would be 0 and make both sides 0."""
    ctx, formulas, scope = _program('N >= 5', [('x', ['N']), ('y', ['N'])])
    for a_text, b_text in [('(N + 1) * [$x == 0] + (N + 1) * [$x == 0]', '(N + 1) * [$x == 0]'),
                           ('($y + 1) * [$x < 3] - ($y + 5) * [$x < 3]', '($y + 1) * [$x < 3]'),
                           ('N * [N - 7 == 0] + 2 * [N - 7 == 0]', 'N * [N - 7 == 0]')]:
        a, b = math.parse_formula(formulas, a_text), math.parse_formula(formulas, b_text)
        assert _canonical(ctx, a, scope) != _canonical(ctx, b, scope), (a_text, b_text)
        assert not math.formula_equal(ctx, a, b, scope), (a_text, b_text)
        assert not math.formula_equal(ctx, b, a, scope), (b_text, a_text)

#A bracket its scope proves is 1 equals 1 under every scope : the point that refutes an equality lies in the scope and
#the domain, also where an extent can be at most 0 on the domain's minima. The last scope is a control.
@pytest.mark.parametrize('domain,extent', [
    ('n >= 1, m >= 1', 'n - m'),
    ('n >= 1, m >= 1, n - m >= 1', 'n - m'),
    ('n >= 9, m >= 1', 'n - m'),
    ('N >= 0', 'N^2 - 26*N + 169'),
    ('a >= 1, b >= 1', 'a * b - b'),
])
def test_a_bracket_its_range_proves_is_equal_to_one_under_every_scope(domain, extent):
    ctx, formulas, scope = _program(domain, [('x', [extent])])
    bracket = math.parse_formula(formulas, f'[$x < {extent}]')
    one = math.parse_formula(formulas, '1')
    assert _canonical(ctx, bracket, scope) == '1'
    assert math.formula_equal(ctx, bracket, one, scope)
    assert math.formula_equal(ctx, one, bracket, scope)

#The point is moved into the domain's constraints: a constraint on parameters the formulas do not read (the n - m a
#Range(n - m) writes) keeps unequal products linear in their factors, as in the domain of minima alone.
def _equal_steps(domain, k):
    ctx = math.Context(math.Domain(domain))
    formulas = math.Formulas()
    a = math.parse_formula(formulas, ' * '.join(f'($x + {j})' for j in range(17, 17 + k)))
    b = math.parse_formula(formulas, ' * '.join(f'($x + {j})' for j in range(18, 18 + k)))
    before = ctx.work_spent
    assert math.formula_equal(ctx, a, b, {'x': [ctx.parse('N')]}) is False
    return ctx.work_spent - before


def test_a_constraint_on_other_parameters_keeps_unequal_products_linear():
    constrained = 'N >= 1, n >= 1, m >= 1, n - m >= 1'
    low, high = _equal_steps(constrained, 64), _equal_steps(constrained, 128)
    assert high <= 2.5 * max(low, 1) + 64, (low, high)  # upper-half slope at most about 1.3
    assert high <= 4 * _equal_steps('N >= 1, n >= 1, m >= 1', 128) + 64
