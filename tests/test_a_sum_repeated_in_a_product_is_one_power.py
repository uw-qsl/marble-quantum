"""One value, one form: a product's equal sums are one power where normalization writes formulas (Written.h), so a
value spelled as k copies costs what its power costs. `sq(sq(sq(sq(sq(i + 1)))))` with `def sq(x) = x * x`
(32 copies of i + 1 once the front end expands the definition) took 385,186 steps and 2.6 s where `(i + 1)^32` took
about 2,000: scale split cut the copies one at a time, each partial expansion i^a·(i + 1)^m a class of its own, and
its side condition multiplied the rest out again for every class. The same held for a scale's copies,
`(i + 1) * sq(...(n + 1))`.

Two spellings of one value are compared with each other, at two exponents far apart, never with a number measured on
one machine: the same normal form, and the same frontier within twice the power's steps. Both are compiled under that
allowance (an optional candidate's share is taken from it, so the power is held to it too), so that a regression is
refused at once instead of running for minutes. A sum read on both sides keeps its copies, which distribution
multiplies out into a route the power does not have.

Only the entry's product region is written so, never an operation's argument: a rule that reads a phase's or a sign's
exponent writes it for its own next reading. The side cut writes phase((x + 1)·(x + 1) + -1, N); written as
phase((x + 1)^2 + -1, N), the cut would cut again; each such exponent here is cut once and then no more."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir

import growth_families as G

EXPONENTS = (8, 256)  # 2^3 and 2^8: k copies of a sum, and the same power
POINT = {'n': 4}


def core(source: str) -> str:
    return core_mlir.program(marble.check_source(source))


def compiled(source: str, steps: int | None = None) -> tuple[int, list]:
    """The steps and the frontier (headline, realization, alpha) at POINT, lowering off; under `steps` as the
    compilation's and each attempt's allowance where given."""
    budget = None
    if steps is not None:
        budget = math.Budget()
        budget.compilation_steps = steps
        budget.attempt_steps = steps
    text, _, _, _ = compiler.compile(core(source), {p: [str(v)] for p, v in POINT.items()}, {}, False, False, False,
                                     budget)
    report = json.loads(text)
    frontier = [(m.get('headline'), m['realization'], m['alpha']['decimal']) for m in report['frontier']]
    return report['work']['steps'], frontier


def normal(source: str) -> str:
    return compiler.normalize(core(source), {p: str(v) for p, v in POINT.items()})


def by_definition(k: int, base: str, scale: str = '') -> str:
    """`scale` times `base` squared log2(k) times through `def sq(x) = x * x`, on the diagonal (growth_families)."""
    return G.diagonal(scale + G.nested(base, G.levels(k), lambda s: f'sq({s})'), definitions=G.SQUARE)


SPELLINGS = {  # the value as k copies through a definition, and as its power
    'a sum read on the row': (lambda k: by_definition(k, 'i + 1'), lambda k: G.diagonal(f'(i + 1)^{k}')),
    'a sum read on neither side, as a scale': (lambda k: by_definition(k, 'n + 1', '(i + 1) * '),
                                               lambda k: G.diagonal(f'(i + 1) * (n + 1)^{k}')),
}


@pytest.mark.parametrize('k', EXPONENTS)
@pytest.mark.parametrize('name', SPELLINGS)
def test_copies_of_a_sum_cost_what_its_power_costs(name, k):
    copies, power = (spell(k) for spell in SPELLINGS[name])
    assert normal(copies) == normal(power)
    allowance = 2 * compiled(power)[0]
    _, power_frontier = compiled(power, allowance)
    try:
        _, copies_frontier = compiled(copies, allowance)
    except compiler.CompilerError as error:
        pytest.fail(f'{k} copies refused within twice the power\'s steps ({allowance}): {str(error)[:300]}')
    assert copies_frontier == power_frontier


def test_copies_of_a_sum_read_on_both_sides_keep_their_multiplied_out_route():
    """Distribution multiplies (i - j)·(i - j) out into pieces of one side each, a route with no loader; the power
    (i - j)^2 has none. Grouping such copies would lose it."""
    _, frontier = compiled('param n\n[| (i - j) * (i - j) | i, j : Qubits n |]\n')
    assert any('loader' not in realization for _, realization, _ in frontier), frontier


# Exponents holding a product with a repeated sum, on the diagonal and in every column. As a phase each is cut once by
# the side cut, and the cut of the cut's own output must cut nothing (the Writer regroups (x + 1)(x + 1) as a power:
# a rule that cut its own output again would not end). The first count is asserted too: with the rule gone, or cutting
# nothing here, the second count would be 0 for no reason.
REPEATED = ['(x + 1) * (x + 1)', '(x + 2) * (x + 2) * (x + 2)', '(x - 1) * (x - 1) * (x + 3)',
            '(x + 1) * (x + 1) * (x + 1) * (x + 1)', '(2 * x + 1) * (2 * x + 1) + 3']
# What the side cut does not cut, recorded so that a change shows: a sign (-1)^e of any of them, and the phase
# of a power beside its base.
NOT_CUT = [f'(-1)^({exponent})' for exponent in [*REPEATED, '(x + 1)^2 * (x + 1)']] + ['phase((x + 1)^2 * (x + 1), N)']


def side_cut_twice(factor, diagonal):
    bracket = ' * [x == y]' if diagonal else ''
    once, first = compiler.apply_rule(core(f'param N >= 2\n[| {factor}{bracket} | x, y : Range N |]\n'), 'side cut')
    twice, second = compiler.apply_rule(once, 'side cut')
    return first, second, twice


@pytest.mark.parametrize('diagonal', [True, False], ids=['diagonal', 'every column'])
@pytest.mark.parametrize('exponent', REPEATED)
def test_the_side_cut_of_its_own_output_cuts_nothing(exponent, diagonal):
    first, second, twice = side_cut_twice(f'phase({exponent}, N)', diagonal)
    assert first == 1, (exponent, first)
    assert second == 0, twice


@pytest.mark.parametrize('diagonal', [True, False], ids=['diagonal', 'every column'])
@pytest.mark.parametrize('factor', NOT_CUT)
def test_what_the_side_cut_leaves_it_leaves_twice(factor, diagonal):
    first, second, twice = side_cut_twice(factor, diagonal)
    assert (first, second) == (0, 0), (factor, first, twice)
