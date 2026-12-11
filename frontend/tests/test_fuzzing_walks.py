"""The frontend's fuzzing oracles and minimizer visit deep syntax in order."""
import sys
from pathlib import Path

import pytest

from marble_quantum.syntax import ast, core
from marble_quantum.types import rtypes


@pytest.fixture
def fuzzing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    from fuzzing import program_checks, shrink
    return program_checks.subexpressions, shrink.variants


@pytest.mark.parametrize('depth', [1, 2, max(1200, 2 * sys.getrecursionlimit())])
def test_oracle_visits_every_operand_in_order(fuzzing, depth):
    subexpressions, _ = fuzzing
    leaf = core.Var('i')
    body = leaf
    expected = [leaf]
    for _ in range(depth):
        body = core.VNeg(body)
        expected.append(body)
    env = {'i': rtypes.UNIT}
    visits = list(subexpressions(body, env))
    assert [id(node) for node, _ in visits] == [id(node) for node in reversed(expected)]
    assert all(scope == env for _, scope in visits)


def test_oracle_keeps_the_scope_for_each_sibling(fuzzing):
    subexpressions, _ = fuzzing
    plain = rtypes.Range(rtypes.Size.from_value(2))
    outer, inner = {'k': plain}, {'k': rtypes.UNIT}
    left, right = core.Var('k'), core.Var('k')
    bound = core.VSum('k', rtypes.UNIT, left)
    root = core.VBin('+', bound, right)
    visits = list(subexpressions(root, outer))
    assert [(id(node), scope) for node, scope in visits] == [
        (id(root), outer), (id(bound), outer), (id(left), inner), (id(right), outer),
    ]


@pytest.mark.parametrize('depth', [1, 2, max(1200, 2 * sys.getrecursionlimit())])
def test_minimizer_can_replace_a_deep_tuple_field(fuzzing, depth):
    _, variants = fuzzing
    node = ast.TRange(ast.Num(2))
    unit = ast.TUnit()
    for _ in range(depth):
        node = ast.TProduct((node, unit))
    first = next(variants(node))
    for _ in range(depth):
        first, other = first.components
        assert other is unit
    assert first == ast.TRange(ast.Num(0))


def test_minimizer_visits_the_root_then_the_tuple_fields(fuzzing):
    _, variants = fuzzing
    two, three = ast.Num(2), ast.Num(3)
    zero, one = ast.Num(0), ast.Num(1)
    assert list(variants(ast.Tuple((two, three)))) == [
        one, zero, ast.Tuple((zero, three)), ast.Tuple((one, three)),
        ast.Tuple((two, zero)), ast.Tuple((two, one)), ast.Tuple((two, two)),
    ]



@pytest.mark.parametrize('walk', ['oracle', 'minimizer'])
def test_fuzz_walks_use_bounded_python_stack(fuzzing, walk):
    def measure(depth):
        peak = 0

        def profile(frame, event, _):
            nonlocal peak
            if event == 'call':
                height = 0
                while frame is not None:
                    height += 1
                    frame = frame.f_back
                peak = max(peak, height)

        sys.setprofile(profile)
        try:
            if walk == 'oracle':
                test_oracle_visits_every_operand_in_order(fuzzing, depth)
            else:
                test_minimizer_can_replace_a_deep_tuple_field(fuzzing, depth)
        finally:
            sys.setprofile(None)
        return peak

    assert measure(128) < 2 * measure(32)
