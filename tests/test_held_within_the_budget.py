"""Every word a result keeps was charged, and no charge was dropped: a word kept is charged at the price of building
a word (kHeldNodeOps = 16 operations, 1,024 to a step) to the meter of the work that keeps it, under that scope's own
limit, so a result's held words, priced, fit the steps its report says were charged; and a result that is the same at
a smaller budget was charged no fewer steps there (a charge refused and dropped would leave the smaller budget's steps
short, as a refusal that no scope read once did during certification; a smaller budget may cost more, a decision cut
short and taken another way).

Generator: the nested products of a diagonal, V @ (V + V @ (V + ...)) d deep (their certification keeps about 20 times
the words the rest of the compilation keeps), and plain neighbours, each compiled at the least compilation_steps that
gives a result (found by bisection), a few above it, and the default budget."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum._native import math as native_math
from marble_quantum.syntax import core_mlir

HELD_NODE_OPS = 16
STEP_OPS = 1024
# a Context's own entries made before the compilation begins (two fallbacks, two zeros) are charged nothing
SETUP_WORDS = 8

DIAGONAL = 'param N >= 2\ndef V = [| [i == j] * (i + 1) | i, j : Range N |]\n'
TRIANGLE = 'param N >= 2\ndef U = [| [i <= j] | i, j : Range N |]\n'


def nested(header, name, depth):
    return header + f'{name} @ ({name} + ' * depth + name + ')' * depth + '\n'


PROGRAMS = [
    pytest.param(nested(DIAGONAL, 'V', 3), id='nested diagonal 3'),
    pytest.param(nested(DIAGONAL, 'V', 5), id='nested diagonal 5'),
    pytest.param(nested(DIAGONAL, 'V', 8), id='nested diagonal 8'),
    pytest.param(nested(TRIANGLE, 'U', 3), id='nested triangle 3'),
    pytest.param(TRIANGLE + ' @ '.join(['U'] * 12) + '\n', id='chain of 12'),
    pytest.param('param N >= 2\n[| [i == j] * sqrt(i + 2) | i, j : Range N |]\n', id='square-root diagonal'),
]


def compile_under(source, steps=None):
    budget = native_math.Budget()
    if steps is not None:
        budget.compilation_steps = steps
    try:
        text, *_ = compiler.compile(core_mlir.program(marble.check_source(source)), {'N': ['2']}, {}, False, False,
                                    False, budget=budget)
    except Exception as error:  # a refusal of the budget
        assert 'compilation_steps' in str(error) or 'steps of work (the budget)' in str(error), str(error)[:400]
        return None
    return json.loads(text)


def least_budget_with_a_result(source):
    hi = 1
    while compile_under(source, hi) is None:
        hi *= 2
    lo = hi // 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if compile_under(source, mid) is None:
            lo = mid
        else:
            hi = mid
    return hi


def same_result(a, b):
    return a['work']['held'] == b['work']['held'] and a.get('frontier') == b.get('frontier')


@pytest.mark.parametrize('source', PROGRAMS)
def test_a_result_holds_what_was_charged_and_no_charge_is_dropped(source):
    unbounded = compile_under(source)
    assert unbounded is not None
    least = least_budget_with_a_result(source)
    for steps in (least, least + least // 4, 2 * least, None):
        report = unbounded if steps is None else compile_under(source, steps)
        assert report is not None, steps
        work = report['work']
        assert work['held'] * HELD_NODE_OPS <= work['steps'] * STEP_OPS + SETUP_WORDS * HELD_NODE_OPS, (
            f'a result under {steps} steps holds {work["held"]} words, '
            f'{work["held"] * HELD_NODE_OPS / STEP_OPS:.0f} steps of storage, against {work["steps"]} steps charged')
        if same_result(report, unbounded):
            assert work['steps'] >= unbounded['work']['steps'], (
                f'the same result charged {work["steps"]} steps under {steps} and {unbounded["work"]["steps"]} under '
                f'the default budget (least budget {least}): a charge was dropped')
