"""Exercise every concrete class through the readers and printers that accept its sort."""
import doctest
from dataclasses import fields, replace
from fractions import Fraction

import pytest

import marble_quantum as marble
from marble_quantum._native import math
from marble_quantum.syntax import ast as A, core as C, core_mlir, core_mlir_ops, core_text
from marble_quantum.syntax import formula_shapes, formula_size, formula_text, parser, printer
from helpers import PROGRAMS


def concrete(base):
    return {child for cls in base.__subclasses__() for child in ({cls} | concrete(cls))}


def check_traversal(module, node):
    # Generic traversal visits dataclass fields and tuples in declaration order. Bookkeeping is never a child.
    base = A.Node if module is A else C.Core
    children = []
    for field in fields(node):
        if field.compare:
            value = getattr(node, field.name)
            items = value if isinstance(value, tuple) else (value,)
            children.extend(item for item in items if isinstance(item, base))
    assert list(module.children(node)) == children
    assert module.map_children(node, lambda x: x) is node
    copies = module.map_children(node, replace)
    assert list(module.children(copies)) == children
    assert all(a is not b for a, b in zip(module.children(copies), children, strict=True))
    walked = list(module.walk(node))
    assert walked[0] is node and len({id(n) for n in walked}) == len(walked)
    assert set(map(id, children)) <= set(map(id, walked))


def test_every_surface_node_is_parsed_printed_and_walked():
    sources = (
        (parser.parse_library, 'library L(T)\nuse lib(T) as q\n'),
        (parser.parse_program, 'param n >= 1\nconst a\ntable t : Range 2 -> Value = (0.5, im)\n'
         'type T = {x : Qubits n * Unit | not x.1 < 2 or x.1 == 1 and x.1 == 0}\n'
         'def f(x) = sum k : T. prod j : Unit. if [x == j] then -t[k] else sqrt(pi)\n'
         "dsum m : Range 2. [| f((m, m).1) + 1 | i, j : T |]' kron A\n"))
    visited = set()
    for parse, source in sources:
        surface = parse(source)
        assert parse(printer.source(surface)) == surface
        for n in A.walk(surface):
            visited.add(type(n))
            check_traversal(A, n)
    # every surface class but an exact value's held leaf (marble.python.exact_expressions.Held, a node of its
    # expressions, never parsed)
    from marble_quantum.python.exact_expressions import Held
    assert visited == concrete(A.Node) - {Held}


def core_examples():
    i, j = C.Var('i', ty=C.SCALAR_INDEX), C.IntLit(2, ty=C.SCALAR_INDEX)
    a = C.Const('a', ty=C.VALUE)
    cond = C.Lt(i, j)
    pair = C.Tuple((i, j))
    axis = marble.type_from_text('Range 2')
    matrix = C.Comp(a, 'i', axis, 'j', axis, ty=C.MatT(axis, axis))
    return [
        i, j, C.Param('N'), C.IBin('div', i, j), C.IPow(i, j), C.INeg(i), C.Parity(i), pair, C.Proj(pair, 2),
        C.ILookup('t', i), C.ISum('i', axis, i), C.IProd('i', axis, i),
        cond, C.Eq(i, j), C.Le(i, j), C.And(cond, cond), C.Or(cond, cond), C.Not(cond),
        a, C.DecLit(Fraction(3, 2)), C.Im(), C.Pi(), C.Conv(i), C.Bracket(cond), C.VBin('/', a, j), C.VPow(a, j),
        C.VNeg(a), C.Sqrt(a), C.Exp(a), C.Log(a), C.Conj(a), C.Phase(i, j), C.If(cond, a, a),
        C.VSum('i', axis, a), C.VProd('i', axis, a), C.VLookup('u', i),
        matrix, C.MAdd(matrix, matrix), C.Scale(a, matrix), C.MatMul(matrix, matrix), C.Kron((matrix, matrix)),
        C.DSum('k', axis, matrix), C.Adjoint(matrix), C.MSum('k', axis, matrix), C.Transpose(matrix),
    ]


def test_every_core_node_has_a_surface_form_and_a_dialect_form():
    examples = core_examples()
    assert {type(n) for n in examples} == concrete(C.Core)
    for n in examples:
        check_traversal(C, n)
        assert parser.parse_expr(core_text.text(n)) == core_text.surface(n)
        # select consumes projections and tuples. Every other node is the selected leaf.
        if not isinstance(n, (C.Tuple, C.Proj)):
            part, remaining = formula_shapes.select(n, 1)
            assert part is n and remaining == [1]
        if isinstance(n, C.MATRIX_NODES):
            ty = n.ty or next(x.ty for x in C.walk(n) if isinstance(x, C.Comp))
            op = core_mlir._Builder().make(replace(n, ty=ty), 'loc(unknown)')
            assert op.ty == ty and op.loc == 'loc(unknown)'
        else:
            expr = C.Bracket(n) if isinstance(n, C.BOOL_NODES) else n
            quoted = formula_size.formula(math.Formulas(), expr)
            assert quoted.startswith('"') and quoted.endswith('"')
            read = math.parse_formula(math.Formulas(), formula_text.text(expr))
            assert 0 < formula_size._size(expr, {})[0] <= math.text_size(read)[0], type(n).__name__


@pytest.mark.parametrize('type_text', ['Unit', 'Unit * Unit', 'Unit * Range 2', '(Unit * Range 2) * Unit', 'Range 2'])
def test_core_binder_types_print_as_surface_types(type_text):
    register = marble.type_from_text(type_text)
    assert core_text.type_surface(register) == parser.parse_type(type_text)
    assert printer.type_(core_text.type_surface(register)) == type_text


def test_checked_program_with_unit_axes_prints_as_source():
    checked = marble.check_file(PROGRAMS / 'boundary' / 'P9.mb')
    assert parser.parse_expr(core_text.text(checked.result)) == core_text.surface(checked.result)


def test_unknown_binary_condition_cannot_turn_into_or():
    class NewConnective:
        left = right = C.Eq(C.IntLit(0), C.IntLit(1))
    with pytest.raises(TypeError, match='NewConnective'):
        formula_text.Printer({}).condition(NewConnective())


def test_locations_documentation_runs():
    examples = doctest.DocTestFinder().find(core_mlir_ops.Locations)
    runner = doctest.DocTestRunner()
    for example in examples:
        runner.run(example)
    failed, attempted = runner.summarize()
    assert attempted and not failed


@pytest.mark.parametrize('length', [7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 128, 129])
def test_literal_and_name_payloads_agree_with_native_text_size(length):
    for n in (C.Param('a' * length), C.Const('z' * length), C.IntLit(1 << (length - 1)),
              C.DecLit(Fraction(1, 1 << (length - 1)))):
        read = math.parse_formula(math.Formulas(), formula_text.text(n))
        assert formula_size._size(n, {})[0] == math.text_size(read)[0]


@pytest.mark.parametrize('sign', (-1, 1))
def test_decimal_limit_matches_the_native_reader(sign):
    budget = math.Budget()
    math._set_budget_option(budget, "number_bits", "64")
    cases = [(f'0e{sign * 10**7}', Fraction(0)), (f'0e{sign * 10**30}', Fraction(0)),
             (f'1e{sign * 10}', Fraction(10) ** (sign * 10)), (f'1e{sign * 100}', None),
             (f'1e{sign * 10**30}', None)]
    for literal, expected in cases:
        read = math.parse_formula(math.Formulas(), literal, budget)
        if expected is not None:
            assert isinstance(read, math.Formula)
            assert printer.exact_decimal(literal, budget=budget) == expected
        else:
            assert isinstance(read, math.Error) and read.resource == 'number_bits'
            with pytest.raises(marble.MarbleError, match='number_bits'):
                printer.exact_decimal(literal, budget=budget)


def test_redundant_parentheses_cost_reader_depth_and_interrupt_flat_sums():
    arena = math.Formulas()
    flat = ' + '.join(['x'] * 405)
    grouped = '(' * 404 + 'x' + ' + x)' * 404
    assert isinstance(math.parse_formula(arena, flat), math.Formula)
    assert math.parse_formula(arena, grouped).resource == 'formula-depth'
    budget = math.Budget(value_size=4)
    assert isinstance(math.parse_formula(arena, 'a+b+c', budget), math.Formula)
    assert math.parse_formula(arena, '(a+b)+c', budget).resource == 'value_size'


def test_text_count_stays_bounded_on_shared_graphs():
    from marble_quantum.limits import MAX_REPORTED_TEXT_NODES
    # The estimate is a lower bound and can exceed the largest accepted text budget.
    maximum = math.budget_maximum('text_size')
    assert math.Budget(text_size=maximum).text_size == maximum < MAX_REPORTED_TEXT_NODES
    for value in (maximum + 1, MAX_REPORTED_TEXT_NODES, MAX_REPORTED_TEXT_NODES + 1):
        with pytest.raises(ValueError, match=rf'Budget\.text_size.*{maximum}.*{value}'):
            math.Budget(text_size=value)
    n = C.IntLit(1)
    for k in range(MAX_REPORTED_TEXT_NODES.bit_length() + 2):
        assert formula_size._size(n, {})[0] == min(MAX_REPORTED_TEXT_NODES, (2 ** (k + 1)) - 1)
        n = C.IBin('-', n, n)
