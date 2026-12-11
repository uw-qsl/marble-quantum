"""Binder scopes share enclosing bindings through expansion and type checking."""
import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError, Sources
from marble_quantum.expand.defs import Expander
from marble_quantum.expand.scope import Env
from marble_quantum.syntax import ast, core, parser
from marble_quantum.types.check import Checker, Scope
from helpers import LINEAR, peak_bytes, steps


def distinct_binders(depth):
    body = ast.BinOp('+', ast.Name('b0'), ast.Name(f'b{depth - 1}'))
    for level in reversed(range(depth)):
        body = ast.SumE((ast.Binder(f'b{level}', ast.TRange(ast.Num(2))),), body)
    return body


def check_binders(phase, depth):
    term = distinct_binders(depth)
    if phase == 'expansion':  # a fresh expander each time: one remembers each node's expansion
        def expanded():
            expander = Expander(Sources(), None)
            return expander.expr(term, Env(expander.start(ast.Program((), term), 'test.mb')))
        return expanded
    return lambda: Checker(None).check_expression(term, Scope({}))


@pytest.mark.parametrize('phase', ['expansion', 'checking'])
def test_distinct_binder_scopes_cost_linear_work_and_allocation(phase):
    def measure(depth):
        walk = check_binders(phase, depth)
        result = walk()
        for level in range(depth):
            name = result.binders[0].name if phase == 'expansion' else result.var
            assert name == f'b{level}'
            result = result.body
        if phase == 'expansion':
            assert result == ast.BinOp('+', ast.Name('b0'), ast.Name(f'b{depth - 1}'))
        else:
            assert result == core.IBin('+', core.Var('b0'), core.Var(f'b{depth - 1}'))
        return steps(walk), peak_bytes(walk)

    small, large = measure(400), measure(800)
    assert small[0] < large[0] < LINEAR * small[0], (small, large)
    assert small[1] < large[1] < LINEAR * small[1], (small, large)


@pytest.mark.parametrize('form', ['sum', 'prod'])
def test_a_shadowed_binder_is_restored_for_the_next_operand(form):
    source = f'[| ({form} k : Range 2. (({form} k : Range 2 * Range 3. k.1) + k)) | i, j : Unit |]'
    outer = marble.check_source(source).result.body.operand
    assert outer.body.left.body == core.Proj(core.Var('k'), 1)
    assert outer.body.right == core.Var('k')
    assert outer.body.right.ty == core.SCALAR_INDEX


def test_binder_type_and_sibling_do_not_see_a_body_binding():
    for source in (
        '[| sum k : Range k. k | i, j : Unit |]',
        '[| (sum k : Range 2. k) + k | i, j : Unit |]',
    ):
        with pytest.raises(MarbleError, match=r'`k` is not defined'):
            marble.check_source(source)



@pytest.mark.parametrize('phase', ['expansion', 'checking'])
def test_scope_is_restored_after_a_failed_child(phase):
    program = parser.parse_program('[| sum k : Range 2. absent | i, j : Range 2 |]')
    term = program.result
    if phase == 'expansion':
        expander = Expander(Sources(), None)
        env = Env(expander.start(program, 'test.mb'))
        def walk(expression):
            return expander.expr(expression, env)
    else:
        checker, scope = Checker(None), Scope({})
        def walk(expression):
            return checker.check_expression(expression, scope)

    with pytest.raises(MarbleError, match='absent'):
        walk(term)
    for name in ('i', 'j', 'k'):
        with pytest.raises(MarbleError, match=f'`{name}` is not defined'):
            walk(ast.Name(name))
