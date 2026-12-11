"""The type checker, subsets into guards, tables and names."""
from fractions import Fraction

import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError, Sources, render
from marble_quantum.syntax import core as C
from marble_quantum.syntax.core import BoolT, IndexT, MatT, ValueT
from marble_quantum.types import rtypes as R
from helpers import DECLS, body, chk, comp, corpus_path, fails


# ---------------------------------------------------------------- one negative test per typing rule

NEGATIVE = [
    # Index
    ('arithmetic needs scalar Index operands', '[(i, j) + 1 == 0]'),
    ('shift by a tuple', '[i << (i, j) == 0]'),
    ('Index power with a tuple base', '[(i, j)^2 == 0]'),
    ('negation of a Bool', '-(i == j)'),
    ('parity of a pair', '[parity((i, j)) == 0]'),
    ('tuple of a Value', '[(i, t) == (i, j)]'),
    ('projection of a scalar', '[i.1 == 0]'),
    ('projection out of range', '[(i, j).3 == 0]'),
    ('lookup with the wrong shape', 'kel[i]'),
    # Bool
    ('equality of different shapes', '[i == (j, j)]'),
    ('less-than on pairs', '[(i, j) < (j, i)]'),
    ('and of Indices', '[i and j]'),
    ('or of a Value', '[t or i == j]'),
    ('not of an Index', '[not i]'),
    # Value
    ('bracket of an Index', '[i]'),
    ('arithmetic with a Bool', '(i == j) + 1'),
    ('if on a Value', 'if t then 1 else 0'),
    ('if with a Bool branch', 'if i == j then i == j else 1'),
    ('sqrt of a Bool', 'sqrt(i == j)'),
    ('exp of a pair', 'exp((i, j))'),
    ('Value sum of a Bool', 'sum k : Range 2. k == 0'),
    ('Value prod of a Bool', 'prod k : Range 2. k == 0'),
    ('division of Bools', '(i == j) / 2'),
    # Matrix
    ('comprehension body that is a Bool', 'i == j'),
    ('comprehension body that is a pair', '(i, j)'),
]


@pytest.mark.parametrize('what,body_text', NEGATIVE, ids=[n[0] for n in NEGATIVE])
def test_negative_typing_rule(what, body_text):
    fails(comp(body_text, decls=DECLS))


# A power and a phase take numbers; an Index power is one whose exponent is a natural. What takes Indices
# only is in test_promotion.py.
NUMBERS = [
    ('Value power with a Value exponent', '0.5 ^ 0.5', C.VPow),
    ('phase of a Value', 'phase(0.5, 2)', C.Phase),
    ('phase modulus a const', 'phase(i, t)', C.Phase),
    ('a negative exponent', '2 ^ (i - j)', C.VPow),
    ('a natural exponent', '2 ^ (i + j)', C.IPow),
]


@pytest.mark.parametrize('what,body_text,node', NUMBERS, ids=[n[0] for n in NUMBERS])
def test_numbers_in_every_numeric_operation(what, body_text, node):
    prog = marble.check_source(comp(body_text, decls=DECLS))
    body = prog.result.body
    body = body.operand if isinstance(body, C.Conv) else body
    assert isinstance(body, node), (what, body)


M2 = '[| 1 | i, j : Range 2 |]'
M3 = '[| 1 | i, j : Range 3 |]'

MATRIX_NEGATIVE = [
    ('sum of different types', f'{M2} + {M3}'),
    ('difference of different types', f'{M2} - {M3}'),
    ('matrix plus a Value', f'{M2} + 1'),
    ('product with mismatched middle types', f'{M2} @ {M3}'),
    ('@ with a Value', f'{M2} @ 2'),
    ('* of two matrices', f'{M2} * {M2}'),
    ('scalar multiple by a Bool', f'sum k : Range 2. (k == 0) * {M2}'),
    ('kron of a Value', f'{M2} kron 2'),
    ('dsum of a Value', 'dsum a : Range 2. 1'),
    ('adjoint of a Value', "[| 1' | i, j : Range 2 |]"),
    ('prod over matrices', f'prod k : Range 2. {M2}'),
    ('matrix divided by a Value', f'{M2} / 2'),
    ('matrix power', f'{M2} ^ 2'),
    ('result that is not a matrix', '1'),
    ('unary minus on a Bool inside', '[| -(i == j) | i, j : Range 2 |]'),
]


@pytest.mark.parametrize('what,text', MATRIX_NEGATIVE, ids=[n[0] for n in MATRIX_NEGATIVE])
def test_negative_matrix_rule(what, text):
    fails(text + '\n')


@pytest.mark.parametrize('pid', ['E03', 'E06', 'E07', 'E08', 'E13', 'E15'])
def test_corpus_type_errors(pid):
    with pytest.raises(MarbleError) as e:
        marble.check_file(corpus_path(pid))
    assert e.value.code == 'type'


def test_promotion_rule_is_named():
    err = fails(comp('[(i, t) == (i, j)]', decls=DECLS))
    assert 'promotion rule' in err.message
    err = fails(comp('if t then 1 else 0', decls=DECLS))
    assert 'promotion rule' in err.message


def test_type_error_names_both_types():
    err = fails(f'{M2} + {M3}\n')
    assert 'Range 2 <- Range 2' in err.message and 'Range 3 <- Range 3' in err.message


# ---------------------------------------------------------------- tables and names

def test_table_size_says_dynamic_multiplicity():
    """error[table-size] names the multiplicity, labels the type, notes what a program may
    define and helps with the two idioms that compile: a formula of the index, a periodic table."""
    source = 'param n\n\ntable hf : Range n -> Value = (0.3, -0.8, 0.1)\n' + M2 + '\n'
    with pytest.raises(MarbleError) as raised:
        marble.check_source(source, 'family.mb')
    sources = Sources()
    sources.add('family.mb', source)
    assert raised.value.code == 'table-size'
    assert render(raised.value, sources) == (
        "error[table-size]: dynamic multiplicity: the size of table `hf` grows with `n`\n"
        '  --> family.mb:3:12\n'
        '   |\n'
        ' 3 | table hf : Range n -> Value = (0.3, -0.8, 0.1)\n'
        '   |            ^^^^^^^ one entry per value of `Range n`\n'
        '   |\n'
        '   = note: a program defines its matrix at every `n` from a fixed number of data values, its consts\n'
        '           and its fixed-size tables (static multiplicity). Data that grows with the size, such as\n'
        '           one random or measured coupling per site, is outside MARBLE.\n'
        '   = help: if the entries follow a rule, write them as a formula of the index, such as the modular\n'
        '           hash `((137 * p * p + 59 * p + 11) mod 101) / 101 - 1/2`, one value per site\n'
        '   = help: or repeat a fixed-size table along the sites: `hz[p mod 10]` on `table hz : Range 10 ->\n'
        '           Value`; either compiles')
    both = 'param n, m\ntable h : Range (n * m) -> Value = (1, 2)\n' + M2 + '\n'
    with pytest.raises(MarbleError) as raised:
        marble.check_source(both, 'two.mb')
    assert raised.value.message == 'dynamic multiplicity: the size of table `h` grows with `m` and `n`'
    assert raised.value.label.startswith('one entry per value of `Range')


def test_table_errors():
    fails(corpus_path('E01').read_text(), 'table-size')
    fails(corpus_path('E02').read_text(), 'table-length')
    fails('param n\ntable h : Qubits n -> Index = (1, 2)\n' + M2 + '\n', 'table-size')
    fails('table h : Range 2 -> Index = (0.5, 1)\n' + M2 + '\n')
    fails('const t\ntable h : Range 2 -> Index = (t, 1)\n' + M2 + '\n')
    fails('table h : Range 2 -> Value = (sum k : Range 2. k, 1)\n' + M2 + '\n')
    fails('table g : Range 2 -> Index = (0, 1)\ntable h : Range 2 -> Index = (g[0], 1)\n' + M2 + '\n')
    fails('table h : {x : Range 2 | x == 0} -> Index = (0, 1)\n' + M2 + '\n')
    fails('table h : Range 2 -> Index = (i, 1)\n' + M2 + '\n', 'def')


def test_table_entries():
    prog = chk('param n\nconst t, u\ntable c : Range 3 -> Value = (t, t, u / 2 + im * pi)\n'
               'table d : Range 2 -> Index = (n, n - 1)\ntable e : Range 1 -> Value = (1/4)\n' + M2 + '\n')
    assert [t.kind for t in prog.tables] == ['Value', 'Index', 'Value']
    assert R.count(prog.table('e').index_type) == 1


def test_binder_reusing_declared_name():
    with pytest.raises(MarbleError) as e:
        marble.check_file(corpus_path('E11'))
    assert e.value.code == 'def'


# ---------------------------------------------------------------- overloading and matrix notation

def test_overloading():
    b = body(comp('i + j'))
    assert isinstance(b, C.Conv) and isinstance(b.operand, C.IBin) and b.operand.op == '+'
    b = body(comp('i + 0.5'))
    assert isinstance(b, C.VBin) and isinstance(b.left, C.Conv)
    b = body(comp('(i + j) / 2'))
    assert isinstance(b, C.VBin) and b.op == '/'
    b = body(comp('(-1)^parity(i & j)'))
    assert isinstance(b, C.Conv) and isinstance(b.operand, C.IPow)
    b = body(comp('0.5^i'))
    assert isinstance(b, C.VPow)
    b = body(comp('(1/2)^i'))
    assert isinstance(b, C.VPow) and isinstance(b.base, C.VBin)
    b = body('table w : Range 3 -> Value = (1, 2, 3)\ntable v : Range 3 -> Index = (1, -1, 0)\n'
             '[| w[a.1] * v[b.1] | a, b : Range 3 * Range 2 |]\n')
    assert isinstance(b, C.VBin) and isinstance(b.right, C.Conv)


def test_matrix_notation_is_expanded():
    prog = marble.check_file(corpus_path('L25'))
    r = prog.result
    # -(A - 2 * B) * 0.5  =  0.5 * ((-1) * (A + (-1) * (2 * B)))
    assert isinstance(r, C.Scale) and r.scalar == C.DecLit(Fraction(1, 2))
    neg = r.matrix
    assert isinstance(neg, C.Scale) and neg.scalar == C.Conv(C.INeg(C.IntLit(1)))
    diff = neg.matrix
    assert isinstance(diff, C.MAdd) and isinstance(diff.right, C.Scale)
    assert diff.right.scalar == C.Conv(C.INeg(C.IntLit(1)))
    assert isinstance(diff.right.matrix, C.Scale) and diff.right.matrix.scalar == C.Conv(C.IntLit(2))


def test_literals_are_exact():
    b = body(comp('0.1 * 3'))
    assert b == C.VBin('*', C.DecLit(Fraction(1, 10)), C.Conv(C.IntLit(3)))
    assert isinstance(b.left.value, Fraction)
    b = body(comp('1e-3 + 1/4'))
    assert b.left == C.DecLit(Fraction(1, 1000))
    assert b.right == C.VBin('/', C.Conv(C.IntLit(1)), C.Conv(C.IntLit(4)))


def test_expression_types_are_recorded():
    prog = marble.check_file(corpus_path('L16'))
    for n in C.walk(prog.result):
        assert n.ty is not None
        if isinstance(n, C.MATRIX_NODES):
            assert isinstance(n.ty, MatT)
        elif isinstance(n, C.BOOL_NODES):
            assert isinstance(n.ty, BoolT)
        elif isinstance(n, C.VALUE_NODES):
            assert isinstance(n.ty, ValueT)
        else:
            assert isinstance(n.ty, IndexT)


def test_kron_types():
    """A matrix's type is its axes, flat, so kron concatenates however it nests."""
    prog = chk(f'{M2} kron {M3} kron {M2}\n')
    assert R.types_equal(prog.result_type.out, marble.type_from_text('Range 2 * Range 3 * Range 2'))
    prog = chk(f'({M2} kron {M3}) kron {M2}\n')
    assert R.types_equal(prog.result_type.out, marble.type_from_text('Range 2 * Range 3 * Range 2'))
    prog = chk(f'({M2} kron {M3}) kron {M2} + {M2} kron ({M3} kron {M2})\n')
    assert R.types_equal(prog.result_type.inp, marble.type_from_text('Range 2 * Range 3 * Range 2'))


def test_dsum_and_adjoint_types():
    prog = chk('param n\ndsum a : Range 3. [| 1 | i : Range 2, j : Qubits n |]\n')
    assert R.types_equal(prog.result_type.out, marble.type_from_text('Range 3 * Range 2'))
    assert R.types_equal(prog.result_type.inp, marble.type_from_text('Range 3 * Qubits n'))
    prog = chk("param n\n[| 1 | i : Range 2, j : Qubits n |]'\n")
    assert R.types_equal(prog.result_type.out, marble.type_from_text('Qubits n'))


def test_type_equality_uses_canonical_sizes():
    chk('param n\n[| 1 | i, j : Range (2 * 2^n) |] + [| 1 | i, j : Qubits (n + 1) |]\n')
    chk('param L\n[| 1 | i, j : Range (2 * L * L) |] + [| 1 | i, j : Range (L * 2 * L) |]\n')
    chk('param n\n[| 1 | i, j : Range (4^n) |] + [| 1 | i, j : Qubits (2 * n) |]\n')
    fails('[| 1 | i, j : Range 8 |] + [| 1 | i, j : Range 2 * Range 4 |]\n')


def test_scalar_may_mention_enclosing_sum_variable():
    chk('param n\nsum p : Range n. (p + 1) * [| [i == j] | i, j : Qubits n |]\n')


@pytest.mark.parametrize('body', ['[| i + j | i : Unit, j : Range 2 |]', '[| [i == i] | i : Unit * Unit, j : Range 2 |]',
                                  '[| i.2 + j | i : Range 2 * Unit, j : Range 2 |]'])
def test_a_value_with_no_axes_has_no_index_to_read(body):
    """Unit is the empty product, with no axes, and so is a product of Units
    (Unit * Unit was read as ((), ()), a text marble_math does not read). Reading one is error[type], with help."""
    with pytest.raises(MarbleError) as e:
        marble.check_source(f'param N >= 1\n{body}\n', '<unit>')
    assert e.value.code == 'type' and 'which has no axes' in e.value.message
    assert 'Write Range 1 for an axis whose only value is 0.' in e.value.message


def test_a_comprehension_of_its_row_alone_is_typed_as_a_column():
    """The row alone: the type of the comprehension with a Unit column, and the same checked body."""
    one = chk('param N >= 1\n[| 2 * i + 1 | i : Range N |]\n')
    two = chk('param N >= 1\n[| 2 * i + 1 | i : Range N, u : Unit |]\n')
    assert one.result.ty == two.result.ty
    assert one.result.body == two.result.body
    assert one.result.row_type == two.result.row_type and one.result.col_type == two.result.col_type


def test_the_column_of_a_row_alone_binds_nothing_a_program_reads():
    """A name of the body is the row, a declaration or an outer variable, never the unwritten column: an unknown name
    stays unknown, and a name declared in the file is no clash with it."""
    assert '`j` is not defined' in fails('[| i + j | i : Range 4 |]\n', 'def').message
    chk('const j\n[| j * i | i : Range 4 |]\n')
    chk('const u\ntable t : Range 1 -> Value = (1/4)\n[| u * i | i : Range 4 |]\n')
    chk('[| 1 | i : Range 4 |] @ (sum k : Range 2. [| i + k | i : Range 4 |])\'\n')
    # a row alone inside a row alone: two columns no program names, and no clash between them
    chk('[| 1 | i : Range 4 |] kron [| 1 | i : Range 2 |]\n')


@pytest.mark.parametrize('form', ['sum k : Range 2. k', 'prod k : Range 2. k', 't[0]'])
@pytest.mark.parametrize('count', [0, 2])
def test_malformed_expanded_node_names_expected_item(form, count):
    from dataclasses import replace
    from marble_quantum.syntax.parser import parse_expr
    from marble_quantum.types.check import Checker, Scope
    from marble_quantum.types.program import Table
    node = parse_expr(form)
    checker = Checker(None)
    if form.startswith('t['):
        checker.tables['t'] = Table('t', marble.type_from_text('Range 1'), 'Index', (), None)
        node = replace(node, args=node.args * count)
        expected = 'lookup index'
    else:
        node = replace(node, binders=node.binders * count)
        expected = 'binder'
    with pytest.raises(RuntimeError, match=rf'exactly one {expected}.*{count}'):
        checker.check_expression(node, Scope({}))
