"""Stack-safe checking and printing across syntax, register types and subset conditions."""
import subprocess
import sys

import pytest

import marble_quantum as marble
from marble_quantum.syntax import core, core_mlir, parser, printer
from marble_quantum.types import rtypes
from marble_quantum.types.subsets import to_guards
from helpers import LINEAR, steps


@pytest.mark.parametrize('depth', [1, 2, 1200])
def test_nested_subset_conditions_become_guards(depth):
    condition = '(sum k : {x : Range 1 | ' * depth + 'x == 0' + '}. 1) == 1' * depth
    program = marble.check_source(f'[| [{condition}] | i, j : Range 1 |]')
    nodes = list(core.walk(program.result))
    assert sum(isinstance(node, core.ISum) for node in nodes) == depth
    assert sum(isinstance(node, core.Bracket) for node in nodes) == depth + 1


@pytest.mark.parametrize('depth', [1, 2, max(1200, 2 * sys.getrecursionlimit())])
def test_guard_conversion_of_typed_subset_conditions(depth):
    base = rtypes.Range(rtypes.Size.from_value(1))
    one = core.IntLit(1, ty=core.SCALAR_INDEX)
    zero = core.IntLit(0, ty=core.SCALAR_INDEX)
    condition = core.Eq(core.Var('x', ty=core.SCALAR_INDEX), zero, ty=core.BOOL)
    for _ in range(depth):
        subset = rtypes.Subset('x', base, condition)
        total = core.ISum('k', subset, one, ty=core.SCALAR_INDEX)
        condition = core.Eq(total, one, ty=core.BOOL)
    matrix = core.Comp(core.Bracket(condition, ty=core.VALUE), 'i', base, 'j', base, ty=core.MatT(base, base))

    guarded = to_guards(matrix, lambda name: name + '_fresh')
    condition = guarded.body.cond
    for _ in range(depth):
        assert isinstance(condition, core.Eq) and condition.right == one
        total = condition.left
        assert isinstance(total, core.ISum) and total.rtype is base
        assert total.body.op == '*' and total.body.right == one
        condition = total.body.left.cond
    assert condition == core.Eq(core.Var('k'), zero)


def test_nested_source_and_core_walks_have_linear_work():
    def walk(depth):
        source = 'param N >= 2\ndef U = [| [i <= j] | i, j : Range N |]\n'
        source += 'U @ (U + ' * depth + 'U' + ')' * depth
        surface = parser.parse_program(source)
        assert parser.parse_program(printer.program(surface)) == surface
        checked = marble.check_source(source)
        assert core_mlir.program(checked).count(' = marble.matmul ') == depth

    walk(1)  # Load the grammar before counting.
    small, large = (steps(lambda: walk(depth)) for depth in (64, 128))
    assert large < LINEAR * small


def test_import_preserves_the_interpreters_recursion_limit():
    code = ('import sys; before = sys.getrecursionlimit(); import marble_quantum as marble; '
            'assert sys.getrecursionlimit() == before')
    subprocess.run([sys.executable, '-c', code], check=True)
