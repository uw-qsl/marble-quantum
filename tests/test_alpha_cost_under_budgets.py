"""A result's α·cost the report could not price at a size says why: the stop is recorded with the setting that removes it.

The report gives each result's α·cost at each size (`alphaCost`): its exact expression, (α)·cost, built from α and the
counts with no work, and its decimal, rounded in the shared work allowance. corpus:L14 under stage_step_limits(900) once
left it `unknown` with its α, T and R known, and nothing in `selectionNotFinished` or the warnings: the cut was dropped.
Now the expression is never lost, and a budget that cuts the decimal's rounding leaves the decimal `unknown` with a
`pricing` warning that names the setting to raise. So, at every rung of a ladder of small budgets, for each corpus
program: where a result's α, T and R are known at a size, its α·cost expression is known, and where its decimal is not,
a warning or a stop names the setting."""
import json

import pytest

import corpus_compile as C
from selection_coverage import stage_step_limits
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir

LADDER = (600, 700, 800, 900, 1_000, 1_100, 1_200, 1_400, 1_700, 2_000, 2_500, 3_000)


def compiled(name, limits):
    prog, values, explore = C.checked(name), C.consts(name), C.exploratory(name)
    point = C.target_points(name)[0]
    try:
        text, _, _, failed = compiler.compile(core_mlir.program(prog), {p: [str(v)] for p, v in point.items()}, values,
                                              False, explore, False, math.Budget(**limits) if limits else math.Budget())
    except compiler.CompilerError:
        return None
    return None if failed else json.loads(text)


def unpriced_without_a_record(report):
    """The (result, size, what) whose α, T and R are known and whose α·cost expression is not, or whose α·cost decimal
    is not while no warning or stop names a setting."""
    named = any('--budget ' in entry['advice'] for entry in report['selectionNotFinished']) or \
        any(w['code'] == 'pricing' and '--budget ' in w['message'] for w in report['warnings'])
    known = lambda m, field, cell, k: m[field][cell][k] != 'unknown'  # noqa: E731
    out = []
    for m in report['frontier']:
        for k in range(len(m['alphaCost']['at'])):
            if not all(known(m, field, 'at', k) for field in ('alpha', 't', 'r')):
                continue
            if not known(m, 'alphaCost', 'at', k):
                out.append((m['realization'], k, 'expression'))
            elif not known(m, 'alphaCost', 'decimal', k) and not named:
                out.append((m['realization'], k, 'decimal'))
    return out


@pytest.mark.parametrize('name', C.names())
def test_an_unpriced_alpha_cost_names_the_setting_that_stopped_it(name):
    found = []
    for steps in LADDER:
        report = compiled(name, stage_step_limits(steps))
        if report is not None:
            found += [(steps, *u) for u in unpriced_without_a_record(report)]
    assert not found, found


def test_l14s_alpha_cost_is_kept_where_the_rounding_used_up_the_work():
    """The reproducer: at the rung where its α·cost was dropped, L14's α·cost is the one it has with room, expression
    and decimal."""
    limited = compiled('L14', stage_step_limits(900))
    roomy = compiled('L14', {})
    assert limited is not None and roomy is not None
    assert [m['alphaCost'] for m in limited['frontier']] == [m['alphaCost'] for m in roomy['frontier']], \
        (limited['frontier'], limited['warnings'])
