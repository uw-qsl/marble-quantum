"""The questions normalization asks of marble_math about a formula under its scope (Normalize/Queries.h), counted in the
report's work: `questionsAskedOfMath`, those put to the library, and `questionsAnsweredFromMemory`, those answered
from the queries' memory, each pure question (what a formula reads, its reading, range and canonical form, its
factors, two formulas' equality, ...) being answered once per scope, formula and arguments.

On the bracket ladder of tests/test_bracket_signs_work.py (an entry of k comparisons: controls; half of them of both
sides beside a weight of both sides; every one of both sides), at n = 200 through 128 comparisons, the questions asked
grow at most linearly in the formulas the compile holds (its formulaSize), by the order over the upper half of the
ladder and from 32 to 128 by the order of the top three rungs and of the last doubling (decisions 114 and 121); for
controls and half those formulas grow linearly in k, so the questions asked do too. Before the memory, every rule's
match asked again what the factors of each copy of the entry read: some 54 questions a factor a node. Where every
comparison reads both sides, each of the k copies of the entry holds its k factors with their components numbered
again, so the formulas themselves grow near k^2 (2,964 / 8,840 / 29,424 / 105,920 at 16 / 32 / 64 / 128): what is left
is the term language's (the copies sharing their unopened factors), not the queries'.

On a nest of k sums around one comprehension (through 512), the questions asked grow at most linearly in k.

Counts only, never time; every compile here is the program's default budget."""
import functools

import pytest

import growth_targets
from simulated import report
from test_bracket_signs_work import FAMILIES, LADDER, LADDER_SIZE, LINEAR_WORK_ORDER, TOP

QUESTIONS = ('questionsAskedOfMath', 'questionsAnsweredFromMemory')
NESTS = (32, 64, 128, 256, 512)


@functools.cache
def work(family, count):
    return report(FAMILIES[family][0](count), {'n': LADDER_SIZE})['work']


def nest(depth):
    """k sums around a comprehension that reads none of their indices: each sum a scale of 2 once normalized."""
    sums = ''.join(f'sum a{m} : Range 2. ' for m in range(depth))
    return f'param N >= 2\n{sums}[| [i == j] | i, j : Range N |]\n'


def assert_linear(points, what):
    """The order over the upper half of the ladder, of its top three rungs and of its last doubling: at most linear."""
    order = growth_targets.order(points)
    assert order is not None and order <= LINEAR_WORK_ORDER, (what, points, order)
    top = points[-len(TOP):]
    for rungs in (top, top[-2:]):
        slope = growth_targets.slope(rungs)
        assert slope is not None and slope <= LINEAR_WORK_ORDER, (what, rungs, slope)


@pytest.mark.parametrize('family', ('controls', 'half', 'allboth'))
def test_the_questions_asked_grow_at_most_linearly_in_the_comparisons(family):
    asked = [(count, work(family, count)['questionsAskedOfMath']) for count in LADDER]
    assert asked[0][1] > 0, asked
    assert_linear(asked, family)


@pytest.mark.parametrize('family', ('allboth', 'controls', 'half'))
def test_the_questions_asked_grow_at_most_linearly_in_the_formulas_held(family):
    asked = [(work(family, count)['formulaSize'], work(family, count)['questionsAskedOfMath']) for count in LADDER]
    assert all(formulas > 0 for formulas, _ in asked), asked
    # The lower rungs can hold different forms, so order this ladder by what it measures.
    assert_linear(sorted(asked), family)


@pytest.mark.parametrize('family', ('allboth', 'controls', 'half'))
def test_a_question_asked_again_is_answered_from_memory(family):
    """Every rung asks some question again: the memory answers it, and the report counts both."""
    for count in LADDER:
        counts = work(family, count)
        assert all(isinstance(counts[field], int) for field in QUESTIONS), counts
        assert counts['questionsAnsweredFromMemory'] > 0, (family, count, counts)


def test_the_questions_of_a_nest_of_sums_grow_at_most_linearly_in_its_depth():
    asked = [(depth, report(nest(depth), {'N': 8})['work']['questionsAskedOfMath']) for depth in NESTS]
    assert asked[0][1] > 0, asked
    assert_linear(asked, 'nest')
