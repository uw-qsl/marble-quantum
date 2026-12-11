"""Python operations on surface syntax, checked syntax and the trees they contain."""
import sys

import pytest

from marble_quantum.diagnostics import Frame, Span, Uses
from marble_quantum.syntax import ast, core
from marble_quantum.types import rtypes


@pytest.mark.parametrize('depth', [1, 2, 500, 1200])
@pytest.mark.parametrize('stage', ['surface', 'checked'])
def test_ast_repr_keeps_the_dataclass_spelling(depth, stage):
    if stage == 'surface':
        leaf = ast.Name('i')
        node = leaf
        for _ in range(depth):
            node = ast.BinOp('+', node, leaf)
        expected = "BinOp(op='+', left=" * depth + "Name(name='i')" + ", right=Name(name='i'))" * depth
    else:
        leaf = core.Var('i', ty=core.SCALAR_INDEX)
        node = leaf
        for _ in range(depth):
            node = core.IBin('+', node, leaf, ty=core.SCALAR_INDEX)
        node = core.Conv(node, ty=core.VALUE)
        expected = "Conv(operand=" + (
            "IBin(op='+', left=" * depth + "Var(name='i')" + ", right=Var(name='i'))" * depth
        ) + ")"
    try:
        text = repr(node)
    except RecursionError:
        pytest.fail('repr raised RecursionError', pytrace=False)
    assert text == expected
    assert str(node) == text


def test_repr_formats_tuple_fields_and_respects_field_flags():
    surface = ast.Tuple((ast.Call('f', (ast.Num(2),)), ast.Call('g', ())))
    assert repr(surface) == "Tuple(items=(Call(name='f', args=(Num(value=2),)), Call(name='g', args=())))"
    typed = core.Tuple((core.IntLit(2, ty=core.SCALAR_INDEX),))
    assert repr(typed) == 'Tuple(items=(IntLit(value=2),))'
    assert hash(surface) == hash((surface.items,))
    assert hash(typed) == hash((typed.items,))


@pytest.mark.parametrize('depth', [1, 2, 1200])
def test_nested_registers_and_use_paths_keep_their_representation(depth):
    register = rtypes.UNIT
    frame = Frame('U', Span('p.mb', 1, 1, 1, 2, 0, 1))
    uses = (frame,)
    for _ in range(depth):
        register = rtypes.Product((register, rtypes.UNIT))
        uses = Uses.join(uses, (frame,))

    unit = 'Product(components=())'
    register_text, uses_text = repr(register), repr(uses)
    assert register_text == 'Product(components=(' * depth + unit + f', {unit}))' * depth
    frame_tuple = f'({frame!r},)'
    assert uses_text == 'Uses(first=' * depth + frame_tuple + f', last={frame_tuple})' * depth


def index_shape(depth, leaf):
    out = leaf
    for _ in range(depth):
        out = (out, ())
    return core.IndexT(out)


@pytest.mark.parametrize('depth', [0, 1, 2, max(1200, 2 * sys.getrecursionlimit()), 100_000])
def test_independently_built_index_shapes_compare_and_hash(depth):
    first, same = (index_shape(depth, 'scalar') for _ in range(2))
    different = index_shape(depth, ())
    assert first == same
    assert hash(first) == hash(same)
    assert first != different
    assert different != first
    assert repr(first) == 'IndexT(shape=' + '(' * depth + "'scalar'" + ', ())' * depth + ')'
    if depth <= 2:
        assert hash(first) == hash((first.shape,))
