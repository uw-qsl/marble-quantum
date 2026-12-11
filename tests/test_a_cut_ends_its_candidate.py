"""A cut candidate leaves the other candidates' completed prices available.

Three stencils are compiled at a grid of lowered step, memory and bit allowances.
The sweep compares their completed prices with the prices at default budgets
and checks that the expected candidate cuts are observed. The stencils, a queue
generator and a transverse-field ring are also checked at consecutive budgets
on both sides of the least allowance that compiles.

The headline needs an exact α. Rounding that price also uses the shared
compilation allowances. If that work stops, the exact price remains available
and the pricing warning names the setting that stopped its decimal display.
"""
import json

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler, math as M
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir

PROGRAMS = native_override._ROOT / 'eval' / 'programs'
UNKNOWN = 'unknown'
SYMBOL = 'symbol⟨circulant⟩'
# (file, consts, n, the head's alpha with room (the symbol route's), the budgets whose sweep cuts a candidate before
# the compilation's own refusal: every one of each)
CASES = [
    ('advection_diffusion_periodic.mb', {'a': '4', 'b': '1'}, 3, '4.618802154', {'compilation_steps', 'number_bits'}),
    ('first_derivative_order4_periodic.mb', {}, 3, '1.372221980', {'compilation_steps', 'number_bits'}),
    ('second_derivative_order4_periodic.mb', {}, 3, '5.333333333', {'compilation_steps', 'number_bits'}),
]
# each budget, and the measure of the compilation with room it is lowered from (its report's work)
RESOURCES = {'compilation_steps': 'steps', 'number_bits': 'bits'}
STEP = 2 ** (-1 / 8)  # an eighth of a halving
LOWEST = 2 ** -12  # past which no case still compiles
# (file, sizes, consts) of each program compiled at every budget value next to the least that compiles: the stencils,
# and two that are no stencil
SCANNED = [(name, {'n': [str(n)]}, consts) for name, consts, n, _, _ in CASES] + [
    ('queue_mm1.mb', {'b': ['2']}, {'lam': '1', 'mu': '3/2'}),
    ('tfim_ring.mb', {'n': ['3']}, {'J': '1', 'h': '3/4'}),
]
BELOW, FROM = 4, 24  # the values scanned below the least that compiles, and from it


def report_under_budget(core, sizes, consts, budget):
    """The report, or None for a located budget refusal."""
    try:
        report, _, _, failed = compiler.compile(core, sizes, consts, False, False, False, budget)
    except compiler.CompilerError as e:
        assert not is_compiler_fault(str(e)) and '(the budget)' in str(e), str(e)
        return None
    assert not failed
    return json.loads(report)


def priced_frontier(report, resource, value):
    members = report['frontier']
    where = (resource, value)
    assert members[0]['alpha']['at'][0] != UNKNOWN, where
    for member in members:
        alpha = member['alpha']
        exact, decimal = alpha['at'][0], alpha['decimal'][0]
        if exact == UNKNOWN:
            assert decimal == UNKNOWN, (where, member['realization'])
        elif decimal == UNKNOWN:
            assert resource == 'compilation_steps', (where, member['realization'])
            assert any(w['code'] == 'pricing'
                       and "The priced result's decimal display" in w['message']
                       and f'Raise {resource} to at least' in w['message']
                       for w in report['warnings']), (where, member['realization'], report['warnings'])
    return members


def budget_of(resource, value):
    """The default budget with `resource` set to `value`."""
    budget = M.Budget()
    setattr(budget, resource, value)
    return budget


@pytest.mark.parametrize('resource', RESOURCES)
@pytest.mark.parametrize('name, consts, n, alpha, cuts', CASES, ids=[c[0] for c in CASES])
def test_a_cut_candidate_leaves_the_others_priced(name, consts, n, alpha, cuts, resource):
    core = core_mlir.program(marble.check_file(PROGRAMS / name))
    sizes = {'n': [str(n)]}
    reference = report_under_budget(core, sizes, consts, M.Budget())
    roomy = reference['frontier']
    assert roomy[0]['realization'] == SYMBOL and roomy[0]['alpha']['decimal'] == [alpha]
    with_room = {m['realization']: m['alpha'] for m in roomy}

    def check(report, value):
        members = priced_frontier(report, resource, value)
        for member in members:
            if expected := with_room.get(member['realization']):
                actual = member['alpha']
                for field in ('at', 'decimal'):
                    assert actual[field][0] in (expected[field][0], UNKNOWN), (resource, value, member['realization'])
        return {m['realization'] for m in members} != set(with_room)

    cut = False
    share = 1.0
    ample = reference['work'][RESOURCES[resource]]
    while share > LOWEST:
        share *= STEP
        value = max(1, int(ample * share))
        report = report_under_budget(core, sizes, consts, budget_of(resource, value))
        if report is None:
            break
        cut = check(report, value) or cut
    # The grid steps over a run of budgets narrower than its step, and a candidate's cut can be such a run just above
    # the compilation's own refusal (second_derivative_order4's work cut the symbol route on 3% of the budgets, between
    # two values of the grid, once the decider took the order of powers before any expansion). Where a cut comes before
    # the refusal, the least budget that compiles has it: that value, found by bisection on the build under test, is
    # compiled too, and where an expected cut is still not seen, the values just above it.
    least = least_that_compiles(core, sizes, consts, resource, ample)
    for value in range(least, least + (FROM if resource in cuts else 1)):
        if cut and value > least:
            break
        report = report_under_budget(core, sizes, consts, budget_of(resource, value))
        if report is not None:
            cut = check(report, value) or cut
    assert cut == (resource in cuts), resource


def least_that_compiles(core, sizes, consts, resource, compiles):
    """The least value of `resource`'s budget that compiles, by bisection between 0 (refused) and `compiles` (a value
    that compiles): the value one below it is refused."""
    refused = 0
    while compiles - refused > 1:
        middle = (refused + compiles) // 2
        if report_under_budget(core, sizes, consts, budget_of(resource, middle)) is None:
            refused = middle
        else:
            compiles = middle
    return compiles


@pytest.mark.parametrize('resource', RESOURCES)
@pytest.mark.parametrize('name, sizes, consts', SCANNED, ids=[s[0] for s in SCANNED])
def test_every_budget_next_to_the_least_that_compiles_prices_the_head_or_refuses(name, sizes, consts, resource):
    core = core_mlir.program(marble.check_file(PROGRAMS / name))
    reference = report_under_budget(core, sizes, consts, M.Budget())
    least = least_that_compiles(core, sizes, consts, resource, reference['work'][RESOURCES[resource]])
    for value in range(max(1, least - BELOW), least + FROM):
        report = report_under_budget(core, sizes, consts, budget_of(resource, value))
        if report is not None:
            priced_frontier(report, resource, value)
