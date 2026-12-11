"""Exact values built through the API can be deeper than values read from text."""
from __future__ import annotations

import subprocess
import sys

import pytest


DEPTH = 100_000

OPERATIONS = {
    'text': lambda value, one, arena: value.text(),
    'shared text': lambda value, one, arena: value.shared_text(),
    'zero': lambda value, one, arena: value.is_zero(),
    'display': lambda value, one, arena: value.display(10),
    'display details': lambda value, one, arena: value.display_details(10),
    'certified decimal': lambda value, one, arena: value.as_certified_decimal(10),
    'equality': lambda value, one, arena: (value.equals(value), value.equals(one)),
    'addition': lambda value, one, arena: value + one,
    'subtraction': lambda value, one, arena: value - one,
    'multiplication': lambda value, one, arena: value * one,
    'division': lambda value, one, arena: value / one,
    'power': lambda value, one, arena: value.power(arena.number(2)),
    'negation': lambda value, one, arena: -value,
    'square root': lambda value, one, arena: value.sqrt(),
    'exponential': lambda value, one, arena: value.exp(),
    'logarithm': lambda value, one, arena: value.log(),
    'conjugation': lambda value, one, arena: value.conjugate(),
    'parts': lambda value, one, arena: value.parts(),
    'rational': lambda value, one, arena: value.rational(),
    'real order': lambda value, one, arena: value.real_less(one),
    'integer': lambda value, one, arena: value.as_integer(),
    'floor': lambda value, one, arena: value.floor_of_real(),
    'sum': lambda value, one, arena: arena.sum([one, value]),
    'matrix product': lambda value, one, arena: arena.matrix_product([[value]], [[one]]),
    'destruction': lambda value, one, arena: None,
}


SPELLINGS = {
    'addition': '1 + {}', 'subtraction': '-1 + {}', 'sum': '1 + {}',
    'multiplication': '{}', 'division': '{}', 'power': '{}^2', 'negation': '(-1) * {}',
    'square root': 'sqrt({})', 'exponential': 'exp({})', 'conjugation': 'conj({})',
}


@pytest.mark.parametrize('operation', OPERATIONS)
def test_deep_exact_value(operation):
    result = subprocess.run(
        ['perl', '-e', 'alarm 120; exec @ARGV', '--', sys.executable, __file__, operation, str(DEPTH)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'returned'


def exercise(operation, depth):
    import native_override  # noqa: F401
    from marble_quantum._native import math

    budget = math.Budget()
    budget.text_size = 2 * DEPTH
    arena = math.ExactExpressions(budget)
    one = arena.number(1)
    value = arena.number(2)
    for _ in range(depth):
        value = value.exp()
    spelling = 'exp(' * depth + '2' + ')' * depth
    if operation in {'integer', 'floor'}:
        with pytest.raises(math.EvaluationError) as refused:
            OPERATIONS[operation](value, one, arena)
        error = refused.value.args[0]
        assert error.kind == 'undecided'
        assert error.message.startswith('the floor of ')
    else:
        answer = OPERATIONS[operation](value, one, arena)
        if operation in SPELLINGS:
            assert isinstance(answer, math.ExactExpression)
            assert answer.text() == SPELLINGS[operation].format(spelling)
        elif operation == 'logarithm':
            assert isinstance(answer, math.ExactExpression)
            assert answer.text() == spelling[4:-1]
        elif operation in {'text', 'shared text', 'display'}:
            assert answer == spelling
        elif operation == 'display details':
            text, rounded, refusal = answer
            assert text == spelling and rounded is False
            assert_resource(refusal, 'decision_steps', math)
        elif operation == 'certified decimal':
            assert_resource(answer, 'decision_steps', math)
        elif operation == 'equality':
            assert answer == (math.Tri.true_, math.Tri.unknown)
        elif operation in {'zero', 'real order'}:
            assert answer == math.Tri.unknown
        elif operation == 'parts':
            real, imaginary = answer
            assert real.text() == spelling and imaginary.rational() == 0
        elif operation == 'matrix product':
            [[entry]] = answer
            assert entry.text() == spelling
        else:
            assert operation in {'rational', 'destruction'} and answer is None
    print('returned')


def assert_resource(error, name, math):
    assert isinstance(error, math.Error)
    assert error.kind == 'out of a resource'
    assert error.resource == name
    assert f'Raise {name}' in error.message


@pytest.mark.parametrize('spare', (0, 25, 100))
def test_public_query_after_global_exhaustion_names_compilation_steps(spare):
    """The query is refused once the budget is spent, and every query after it, naming compilation_steps. The budget is
    what building the value costs (read at test time, so it holds on any platform and at any price of storage) plus
    `spare` steps: with none, the budget ends where the building does, and the query is the first thing refused."""
    result = subprocess.run(
        ['perl', '-e', 'alarm 30; exec @ARGV', '--', sys.executable, __file__, 'exhaustion', str(spare)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def built_value(math, budget):
    """An arena under `budget`, its zero, and exp applied 1,000 times to 2."""
    arena = math.ExactExpressions(budget)
    zero, value = arena.number(0), arena.number(2)
    for _ in range(1_000):
        value = value.exp()
    return arena, zero, value


def check_global_exhaustion(spare):
    import native_override  # noqa: F401
    from marble_quantum._native import math

    # the steps building the value costs, at the default budget (far above them): every charge is the same at any budget
    # it fits, so building it again under exactly these steps (and `spare` more) is not refused
    building, _, _ = built_value(math, math.Budget())
    budget = math.Budget()
    budget.compilation_steps = building.work_spent + spare
    arena, zero, value = built_value(math, budget)
    assert arena.work_spent == building.work_spent
    with pytest.raises(math.EvaluationError) as stopped:
        value.is_zero()
    assert_resource(stopped.value.args[0], 'compilation_steps', math)
    with pytest.raises(math.EvaluationError) as later:
        zero.equals(zero)
    assert_resource(later.value.args[0], 'compilation_steps', math)


if __name__ == '__main__':
    if sys.argv[1] == 'exhaustion':
        check_global_exhaustion(int(sys.argv[2]))
    else:
        exercise(sys.argv[1], int(sys.argv[2]))
