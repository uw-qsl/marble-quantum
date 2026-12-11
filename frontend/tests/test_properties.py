"""Property-based tests (hypothesis): the denotation's Index arithmetic against a reference, and printer round trips."""
import itertools
import re
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import marble_quantum as marble
from marble_quantum.semantics import numbers as N
from marble_quantum.semantics.denotation import Evaluator
from marble_quantum.semantics.exact import Env
from marble_quantum.syntax import ast as A
from marble_quantum.syntax import core as C
from marble_quantum.syntax import printer
from marble_quantum.syntax.parser import parse_expr

# ---------------------------------------------------------------- the denotation's Index arithmetic is exact

BIG = ['4611686018427387904', '12345678901234567890', '9223372036854775807']
index_leaf = st.sampled_from(['i', 'j', '0', '1', '2', '3', '7', *BIG])
small = st.sampled_from(['0', '1', '3', '-2', 'i', 'j', '(i - j)'])
exponent = st.sampled_from(['0', '1', '2', '3'])  # natural: an Index power (a negative one is a number's, below)


def index_ops(children, exponents=exponent):
    return st.one_of(
        st.tuples(st.sampled_from(['+', '-', '*', 'mod', 'div', 'xor', '&']), children, children)
          .map(lambda t: f'({t[1]} {t[0]} {t[2]})'),
        st.tuples(st.sampled_from(['>>', '<<']), children, small).map(lambda t: f'({t[1]} {t[0]} {t[2]})'),
        st.tuples(children, exponents).map(lambda t: f'({t[0]})^{t[1]}'),
        children.map(lambda c: f'(-{c})'),
        children.map(lambda c: f'parity({c})'),
    )


index_expr = st.recursive(index_leaf, index_ops, max_leaves=10)
# with negative exponents, the number power's fractions under the operations of numbers: small leaves, so
# that a Value's double holds them (the denotation's precision, marble.semantics.numbers)
number_expr = st.recursive(
    st.sampled_from(['i', 'j', '0', '1', '2', '3', '7']),
    lambda c: st.one_of(
        st.tuples(st.sampled_from(['+', '-', '*']), c, c).map(lambda t: f'({t[1]} {t[0]} {t[2]})'),
        st.tuples(c, st.sampled_from(['0', '1', '2', '(-1)', '(-2)', '(i - j)'])).map(lambda t: f'({t[0]})^{t[1]}'),
        c.map(lambda x: f'(-{x})')),
    max_leaves=6)


def reference(e, env):
    """Python integers, written independently of the evaluator; a power below 0 the exact fraction
    (of a negative exponent it is the number power)."""
    if isinstance(e, C.IntLit):
        return e.value
    if isinstance(e, C.Var):
        return env[e.name]
    if isinstance(e, C.Conv):
        return reference(e.operand, env)
    if isinstance(e, (C.INeg, C.VNeg)):
        return -reference(e.operand, env)
    if isinstance(e, C.Parity):
        return bin(abs(reference(e.operand, env))).count('1') % 2
    if isinstance(e, (C.IPow, C.VPow)):
        a, k = reference(e.base, env), reference(e.exp, env)
        if k >= 0:
            return a ** k
        return Fraction(0) if a == 0 else Fraction(1) / Fraction(a) ** -k
    a, b = reference(e.left, env), reference(e.right, env)
    if e.op == '+':
        return a + b
    if e.op == '-':
        return a - b
    if e.op == '*':
        return a * b
    if e.op == 'mod':
        return a if b == 0 else a % b
    if e.op == 'div':
        return 0 if b == 0 else a // b
    if e.op == 'xor':
        return a ^ b
    if e.op == '&':
        return a & b
    s = b if e.op == '<<' else -b
    return a << s if s >= 0 else a >> -s


DIV_ZERO = ['i div 0', 'i mod 0', '-(i div 0)', '(i div 0) + j']  # found by hypothesis


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(index_expr)
@example(DIV_ZERO[0])
@example(DIV_ZERO[1])
@example(DIV_ZERO[2])
@example(DIV_ZERO[3])
@example('parity((12345678901234567890 * (i >> 3)))')  # a big literal times a grid of zeros
@example('(12345678901234567890)^(i - i)')
@example('(((4611686018427387904)^2)^3)^3')
@example('-(((4611686018427387904)^2)^3)^3')
def test_denotation_index_arithmetic_matches_reference(text):
    check_against_reference(text)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(number_expr)
@example('(4 + (i)^(-1))')
@example('((i)^(i - j))^(i - j)')  # 5^25, past a double's integers
def test_denotation_of_number_powers_matches_reference(text):
    check_against_reference(text)


def check_against_reference(text):
    prog = marble.check_source(f'[| {text} | i, j : Range 8 |]\n')
    body = prog.result.body
    e = body.operand if isinstance(body, C.Conv) else body  # an Index exactly, not its promotion's double
    ev = Evaluator(prog, {}, {})
    ev.setup()
    names = sorted(C.free_vars(e))
    got = ev.grid(e, {n: prog.result.row_type for n in names})
    assert np.shape(got) == (8,) * len(names)
    got = np.asarray(got, dtype=object).reshape(-1) if names else [got]
    want = [reference(e, dict(zip(names, vals))) for vals in itertools.product(range(8), repeat=len(names))]
    if isinstance(e.ty, C.ValueT):  # a number power below 0 made it a number: its double, within the rounding
        assert all(abs(complex(x) - complex(w)) <= 1e-9 * max(1.0, abs(complex(w))) for x, w in zip(got, want))
    else:  # exact below 2^53; past it an integer made of a number is its double's (5^25 floored)
        relative = Fraction(N.RELATIVE)
        assert all(int(x) == w if abs(w) < 2 ** 53 else abs(int(x) - w) <= relative * abs(w)
                   for x, w in zip(got, want))


@pytest.mark.parametrize('text', DIV_ZERO)
def test_denotation_index_value_keeps_its_variables_axes(text):
    """The evaluator itself, not only grid's broadcast: `e div 0` has the dividend's axes."""
    prog = marble.check_source(f'[| [{text} == 0] | i, j : Range 8 |]\n')
    e = prog.result.body.cond.left
    ev = Evaluator(prog, {}, {})
    ev.setup()
    i, j = np.arange(8).reshape(8, 1), np.arange(8).reshape(1, 8)
    got = ev.evaluate_node(e, Env({'i': i, 'j': j}, 2))
    want = (8, 8) if 'j' in text else (8, 1)
    assert np.shape(got) == want


# ---------------------------------------------------------------- the printer round-trips arbitrary syntax

leaf = st.sampled_from(['i', 'j', 'x', '0', '2', '0.5', '1e-3', 'im', 'pi', 'n'])
types = st.sampled_from(['Range 2', 'Qubits n', 'Range (n + 1)', 'Range 2 * Range 3', '(Range 2 * Range 2) * Unit',
                         '{z : Range 4 | z < 2}'])


# Surface operators by precedence, tightest first, from the language grammar.
BINARY_LEVELS = (('^',), ('*', '/', 'div', 'mod', '@', 'kron'), ('+', '-'), ('<<', '>>'), ('&',), ('xor',),
                 ('==', '!=', '<', '<=', '>', '>='), ('and',), ('or',))
BINARY_OPERATORS = [op for level in BINARY_LEVELS for op in level]


def any_ops(children):
    binary = st.sampled_from(BINARY_OPERATORS)
    return st.one_of(
        st.tuples(binary, children, children).map(lambda t: f'({t[1]} {t[0]} {t[2]})'),
        children.map(lambda c: f'(-{c})'),
        children.map(lambda c: f'(not {c})'),
        children.map(lambda c: f"({c})'"),
        children.map(lambda c: f'({c}).2'),
        children.map(lambda c: f'[{c}]'),
        st.tuples(children, children).map(lambda t: f'({t[0]}, {t[1]})'),
        st.tuples(children, children).map(lambda t: f'tbl[{t[0]}, {t[1]}]'),
        st.tuples(children, children).map(lambda t: f'f({t[0]}, {t[1]})'),
        st.tuples(children, children).map(lambda t: f'phase({t[0]}, {t[1]})'),
        children.map(lambda c: f'sqrt({c})'),
        children.map(lambda c: f'log({c})'),
        children.map(lambda c: f'transpose({c})'),
        st.tuples(st.sampled_from(['a', 'b']), children).map(lambda t: f'{t[0]}.f({t[1]})'),
        st.tuples(children, children, children).map(lambda t: f'(if {t[0]} then {t[1]} else {t[2]})'),
        st.tuples(st.sampled_from(['sum', 'prod', 'dsum']), types, children)
          .map(lambda t: f'({t[0]} k : {t[1]}. {t[2]})'),
        st.tuples(children, types).map(lambda t: f'[| {t[0]} | r, c : {t[1]} |]'),
    )


any_expr = st.recursive(leaf, any_ops, max_leaves=12)


@settings(max_examples=400, deadline=None)
@given(any_expr)
def test_printer_round_trip(text):
    e = parse_expr(text)
    printed = printer.expr(e)
    assert parse_expr(printed) == e
    assert printer.expr(parse_expr(printed)) == printed

def binary_text(op, left, right):
    return f'{left}^{right}' if op == '^' else f'{left} {op} {right}'


@pytest.mark.parametrize('outer', BINARY_OPERATORS)
def test_every_operator_pair_and_both_nestings(outer):
    levels = {op: level for level, ops in enumerate(BINARY_LEVELS) for op in ops}
    for inner in BINARY_OPERATORS:
        for right in (False, True):
            child = binary_text(inner, 'a', 'b')
            def joined(child):
                return binary_text(outer, 'c', child) if right else binary_text(outer, child, 'c')
            tree = parse_expr(joined(f'({child})'))
            # Comparisons never chain. A power associates right; the other binary operators associate left.
            parentheses = levels[inner] > levels[outer]
            if levels[inner] == levels[outer]:
                parentheses = inner in BINARY_LEVELS[6] or outer == 'kron' or (not right if outer == '^' else right)
            if outer in ('+', '-') and inner in ('mod', 'div'):
                parentheses = True
            if not right and inner == 'kron' and isinstance(tree, A.BinOp):
                parentheses = True
            expected = joined(f'({child})' if parentheses else child)
            assert printer.expr(tree) == expected
            assert parse_expr(expected) == tree


@pytest.mark.parametrize('op', BINARY_OPERATORS)
def test_each_operator_in_unary_forms_and_binders(op):
    child = binary_text(op, 'a', 'b')
    for form, needs_parens in [
        ('-{}', op != '^'), ('not {}', op in ('and', 'or')), ("{}'", True), ('{}.1', True),
        ('[{}]', False), ('sqrt({})', False), ('[| {} | k : Unit |]', False),
        ('sum k : Unit. {}', False), ('prod k : Unit. {}', False), ('dsum k : Unit. {}', False),
        ('if {} then a else b', False), ('if a then {} else b', False), ('if a then b else {}', False),
    ]:
        tree = parse_expr(form.format(f'({child})'))
        printed = printer.expr(tree)
        assert printed == form.format(f'({child})' if needs_parens else child)
        assert parse_expr(printed) == tree


@settings(max_examples=60, deadline=None)
@given(st.sampled_from(['mod', 'div', 'xor', 'kron', 'and', 'or']), any_expr, any_expr)
def test_infix_call_advice_round_trips_arbitrary_operands(operator, left, right):
    """Use the same syntax generator as the printer, including nested calls, tuples and binders."""
    call = f'{operator}({left}, {right})'
    with pytest.raises(marble.MarbleError) as failure:
        parse_expr(f'1 + {call}')
    want = parse_expr(f'1 + (({left}) {operator} ({right}))')
    for suggestion in re.findall(r'`([^`]+)`', failure.value.message):
        try:
            if parse_expr(f'1 + {suggestion}') == want:
                return
        except marble.MarbleError:
            pass
    pytest.fail(failure.value.message)



FORMULA_INFIX = [op for op in BINARY_OPERATORS if op in {'+', '-', '*', '/', 'div', 'mod', '<<', '>>', '&', 'xor', '^'}]


def formula_term(op, left, right):
    if op == '^':
        return C.IPow(left, right, ty=C.SCALAR_INDEX)
    if op == '/':
        return C.VBin(op, left, right, ty=C.VALUE)
    return C.IBin(op, left, right, ty=C.SCALAR_INDEX)


def check_formula_text(arena, node, explicitly_grouped):
    from marble_quantum._native import math
    from marble_quantum.syntax import formula_text
    reference = math.parse_formula(arena, explicitly_grouped)
    assert isinstance(reference, math.Formula), reference
    assert math.parse_formula(arena, formula_text.text(node)) == reference


@pytest.mark.parametrize('outer', FORMULA_INFIX)
def test_formula_operator_nesting_reads_back_in_the_math_arena(outer):
    from marble_quantum._native import math
    arena = math.Formulas()
    a, b, c = [C.Var(name, ty=C.SCALAR_INDEX) for name in 'abc']
    for inner in FORMULA_INFIX:
        child = formula_term(inner, a, b)
        nested = f'($a {inner} $b)'
        check_formula_text(arena, formula_term(outer, child, c), f'{nested} {outer} $c')
        check_formula_text(arena, formula_term(outer, c, child), f'$c {outer} {nested}')
    child = formula_term(outer, a, b)
    check_formula_text(arena, C.INeg(child), f'-($a {outer} $b)')
    for spelling, comparison in [('==', C.Eq), ('<', C.Lt), ('<=', C.Le)]:
        check_formula_text(arena, C.Bracket(comparison(child, c)), f'[($a {outer} $b) {spelling} $c]')
        check_formula_text(arena, C.Bracket(comparison(c, child)), f'[$c {spelling} ($a {outer} $b)]')
    assert math.formula_precedence('integer') < math.formula_precedence('pow') < math.formula_precedence('neg')


def test_formula_operator_nesting_in_conditions():
    from marble_quantum._native import math
    arena = math.Formulas()
    a, b, c = [C.Var(name, ty=C.SCALAR_INDEX) for name in 'abc']
    p, q, r = C.Lt(a, b), C.Eq(b, c), C.Le(c, a)
    for word, connective in [('and', C.And), ('or', C.Or)]:
        child = connective(p, q)
        grouped = f'($a < $b {word} $b == $c)'
        check_formula_text(arena, C.Bracket(C.Not(child)), f'[not {grouped}]')
        for outer, join in [('and', C.And), ('or', C.Or)]:
            check_formula_text(arena, C.Bracket(join(child, r)), f'[{grouped} {outer} $c <= $a]')
            check_formula_text(arena, C.Bracket(join(r, child)), f'[$c <= $a {outer} {grouped}]')
