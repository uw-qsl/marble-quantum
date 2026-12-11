"""A result's count claim is read once, with its prices at each size, and a budget never weakens it silently.

The report says of each result at each size whether its counts are its circuit's own (`countsAre`: exact) or upper
bounds on them, and the ladder ranks exact counts before upper bounds among results equal in α, α·cost and qubits.
corpus:L14 under stage_step_limits(900) is the case: its one result's counts must not be reported as upper bounds where
the ordinary compile reports them exact, with nothing in `selectionNotFinished` (a claim read again for the report, in a
scope of the size's guard that the α·cost's rounding has used up, with the cut dropped; an exact claim needs no work at
all). So, at every rung of a ladder of small budgets, for each corpus program: a result whose counts the ordinary
compile reports exact at a size is reported exact there too, unless the size has no values (`unknown`) or a budget's
stop is recorded in `selectionNotFinished`."""
import json

import pytest

import corpus_compile as C
from selection_coverage import stage_step_limits
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir

# Each budget from the least that compiles the small programs to past what they spend, so that a size's guard runs out
# at every stage of the report in some program: its prices, its certificate, the α·cost's rounding, its claim.
LADDER = (600, 700, 800, 900, 1_000, 1_100, 1_200, 1_400, 1_700, 2_000, 2_500, 3_000)


def compiled(name, limits=None):
    prog, values, explore = C.checked(name), C.consts(name), C.exploratory(name)
    point = C.target_points(name)[0]
    budget = math.Budget(**limits) if limits else math.Budget()
    try:
        text, _, _, failed = compiler.compile(core_mlir.program(prog), {p: [str(v)] for p, v in point.items()}, values,
                                              False, explore, False, budget)
    except compiler.CompilerError:
        return None
    return None if failed else json.loads(text)


def weakened_silently(report, ordinary):
    """The (result, size) whose counts the ordinary compile reports exact and `report` upper bounds, with no stop of
    selection recorded."""
    if report['selectionNotFinished']:
        return []
    exact = {(m['realization'], k) for m in ordinary['frontier'] for k, said in enumerate(m['countsAre'])
             if said == 'exact'}
    return [(m['realization'], k) for m in report['frontier'] for k, said in enumerate(m['countsAre'])
            if said == 'upper bounds' and (m['realization'], k) in exact]


@pytest.mark.parametrize('name', C.names())
def test_a_budget_never_weakens_a_count_claim_silently(name):
    ordinary = compiled(name)
    if ordinary is None:
        pytest.skip(f'{name} does not compile at its least size')
    found = []
    for steps in LADDER:
        report = compiled(name, stage_step_limits(steps))
        if report is not None:
            found += [(steps, *w) for w in weakened_silently(report, ordinary)]
    assert not found, found


def test_l14s_claim_is_the_ordinary_one_where_the_cost_rounding_used_up_the_sizes_guard():
    """The reproducer: the α·cost's rounding takes the size's guard to its end, and the claim is still the ordinary
    compile's. (It was exact when this was found; the shift fibres' move onto the output is priced as a bound now, so
    the ordinary claim is upper bounds, and the ladder above holds the exact claims of the other programs.)"""
    report = compiled('L14', stage_step_limits(900))
    ordinary = compiled('L14')
    assert report is not None and ordinary is not None
    assert not report.get('selectionNotFinished'), report['selectionNotFinished']
    assert [m['countsAre'] for m in report['frontier']] == [m['countsAre'] for m in ordinary['frontier']], \
        report['frontier']
