"""evaluate against the front end's evaluator of the denotation.

The oracle is the front end's evaluator (marble.semantics.denotation), never anything computed in C++: random Index
expressions with opaque operations, binders and table lookups are evaluated by both at random points, including
div 0, mod 0, negative shifts, parity of negatives and negative powers.
"""
import numpy as np
import pytest
from hypothesis import assume, example, given, strategies as st

from marble_quantum._native import math
from marble_quantum.diagnostics import MarbleError
from marble_quantum.semantics.denotation import Evaluator
from marble_quantum.semantics.integer_arithmetic import narrow
from marble_quantum.syntax import core as C
from marble_quantum.types import rtypes as R
from marble_quantum.types.size import Size
from mathgen import PARAMS, TABLE, TUPLE_VAR, VARS, build, index_expressions, table_lookup

BINARY = {'mod': 'mod', 'div': 'div', 'xor': 'xor', 'and': '&', 'shr': '>>', 'shl': '<<'}


def to_core(tree, binders=()):
    """The tree as the front end's core AST; binders are (name, number of ranges), innermost last."""
    kind = tree[0]
    if kind == 'int':
        return C.IntLit(tree[1])
    if kind == 'param':
        return C.Param(tree[1])
    if kind == 'var':
        return C.Proj(C.Var(tree[1]), tree[2][0]) if tree[2] else C.Var(tree[1])
    if kind == 'bound':
        name, count = binders[-tree[1]]
        return C.Var(name) if count == 1 else C.Proj(C.Var(name), min(tree[2][0] if tree[2] else 1, count))
    if kind in ('add', 'sub', 'mul'):
        return C.IBin({'add': '+', 'sub': '-', 'mul': '*'}[kind], to_core(tree[1], binders), to_core(tree[2], binders))
    if kind == 'neg':
        return C.INeg(to_core(tree[1], binders))
    if kind == 'powk':
        return C.IPow(to_core(tree[1], binders), C.IntLit(tree[2]))
    if kind == 'op':
        name, args = tree[1], [to_core(a, binders) for a in tree[2]]
        if name == 'parity':
            return C.Parity(args[0])
        if name == 'pow':
            return C.IPow(args[0], args[1])
        if name == 'lookup':
            return C.ILookup('t', args[0])
        return C.IBin(BINARY[name], args[0], args[1])
    if kind in ('isum', 'iprod'):
        name = f'b{len(binders)}'
        ranges = [R.Range(Size.from_value(k)) for k in tree[1]]
        rtype = ranges[0] if len(ranges) == 1 else R.Product(tuple(ranges))
        body = to_core(tree[2], binders + ((name, len(tree[1])),))
        return (C.ISum if kind == 'isum' else C.IProd)(name, rtype, body)
    raise AssertionError(kind)


def front_end_value(tree, params, variables):
    evaluator = Evaluator(None, params, {})
    evaluator.tables['t'] = (R.Range(Size.from_value(len(TABLE))), 'Index', narrow(np.array(TABLE, dtype=object)))
    value = evaluator.scalar(to_core(tree), variables)
    return int(value)


class Refused(Exception):
    """marble_math refused an operation over its budget while building the expression."""


def library_value(tree, params, variables):
    ctx = math.Context()
    try:
        p = build(ctx, tree)
    except TypeError as error:  # an Error value (over the budget) met an operator
        raise Refused from error
    if isinstance(p, math.Error):
        raise Refused
    values = {ctx.param(name): v for name, v in params.items()}
    for name in VARS:
        values[ctx.var(name)] = variables[name]
    for k, v in enumerate(variables[TUPLE_VAR], start=1):
        values[ctx.var(TUPLE_VAR, [k])] = v
    return ctx.evaluate(p, values, table_lookup)


# A variable is a natural (its type is a product of Ranges), as marble_math's decider takes it; negative operands come
# from the expressions' arithmetic, and the examples' from offsets.
points = st.fixed_dictionaries({
    'params': st.fixed_dictionaries({name: st.integers(0, 4) for name in PARAMS}),
    'vars': st.fixed_dictionaries({'i': st.integers(0, 10), 'j': st.integers(0, 10),
                                   TUPLE_VAR: st.tuples(st.integers(0, 10), st.integers(0, 10))}),
})


def less(name, k):
    """The variable `name` less k: a negative operand from a natural."""
    return ('sub', ('var', name, ()), ('int', k))


@given(index_expressions(), points)
@example(('op', 'div', (('var', 'i', ()), ('int', 0))), {'params': {'N': 1, 'M': 0, 'L': 2}, 'vars': {'i': 7, 'j': 0, 'u': (0, 0)}})
@example(('op', 'mod', (less('i', 10), ('param', 'M'))), {'params': {'N': 1, 'M': 0, 'L': 2}, 'vars': {'i': 3, 'j': 0, 'u': (0, 0)}})
@example(('op', 'shr', (less('i', 10), less('j', 6))), {'params': {'N': 1, 'M': 0, 'L': 2}, 'vars': {'i': 5, 'j': 3, 'u': (0, 0)}})
@example(('op', 'parity', (less('i', 10),)), {'params': {'N': 1, 'M': 0, 'L': 2}, 'vars': {'i': 3, 'j': 0, 'u': (0, 0)}})
@example(('op', 'pow', (less('i', 2), less('j', 4))), {'params': {'N': 1, 'M': 0, 'L': 2}, 'vars': {'i': 1, 'j': 1, 'u': (0, 0)}})
@example(('op', 'pow', (('var', 'i', ()), less('j', 4))), {'params': {'N': 1, 'M': 0, 'L': 2}, 'vars': {'i': 3, 'j': 2, 'u': (0, 0)}})
def test_evaluate_agrees_with_the_front_ends_denotation(tree, point):
    variables = {name: point['vars'][name] for name in VARS}
    variables[TUPLE_VAR] = point['vars'][TUPLE_VAR]
    try:
        expected = front_end_value(tree, dict(point['params']), variables)
    except MarbleError:
        assume(False)  # the denotation refused a value too large for its test evaluator
    try:
        got = library_value(tree, point['params'], variables)
    except Refused:
        assume(False)
    assume(not isinstance(got, math.Error) or got.code != math.ErrorCode.budget_exceeded)
    assert not isinstance(got, math.Error), got
    assert got == expected, (tree, point)


@pytest.mark.parametrize('text, values, expected', [
    ('div($i, 0) + mod($i, 0)', {'i': 7}, 0 + 7),
    ('mod($i - 10, 3) + div($i - 10, 3)', {'i': 3}, 2 - 3),
    ('shr($i - 10, $j - 4) + shl($i - 10, $j - 4)', {'i': 5, 'j': 2}, -20 - 2),
    ('parity($i - 10) + parity($j - 10)', {'i': 3, 'j': 4}, 1 + 0),
    ('pow($i - 2, $j - 4)', {'i': 1, 'j': 1}, -1),
    ('pow($i - 2, $j - 4)', {'i': 2, 'j': 1}, 0),  # 1/0 = 0
])
def test_the_named_cases(text, values, expected):
    ctx = math.Context()
    p = ctx.parse(text)
    assert ctx.evaluate(p, {ctx.var(name): v for name, v in values.items()}) == expected


def test_an_integer_power_below_0_is_the_convention():
    """2^-1 at a position is 0, as s / 0 = 0 (the numbers convention): compile refuses a point a true path reaches."""
    ctx = math.Context()
    assert ctx.evaluate(ctx.parse('pow($i, $j - 2)'), {ctx.var('i'): 2, ctx.var('j'): 1}) == 0
