"""The lexer, the parser and the printer."""
from fractions import Fraction

import pytest

from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import ast as A
from marble_quantum.syntax import printer
from marble_quantum.syntax.lexer import tokenize
from marble_quantum.syntax.parser import parse_expr, parse_library, parse_program, parse_type
from helpers import ACCEPTED, ROOT, corpus_path


def parse_err(text, parse=parse_program):
    with pytest.raises(MarbleError) as e:
        parse(text)
    assert e.value.code == 'parse', str(e.value)
    return e.value


# ---------------------------------------------------------------- round trip

@pytest.mark.parametrize('pid', ACCEPTED)
def test_round_trip(pid):
    prog = parse_program(corpus_path(pid).read_text(), pid)
    text = printer.program(prog)
    assert parse_program(text) == prog
    assert printer.program(parse_program(text)) == text


def test_round_trip_library():
    lib = parse_library((ROOT / 'lib' / 'pauli.mb').read_text())
    assert parse_library(printer.library(lib)) == lib


@pytest.mark.parametrize('src', [
    '(A kron B) kron C', 'A kron (B kron C)', '(A @ B) kron C', 'A @ (B kron C)', '(A kron B) * 2', '2 * A kron B',
    '-A kron B', "(A')'", "(A').1", '(2).1', 'a.1.2', '(-1)^e', '2^-x', '2^(-x + 1)', '-(1^2)', '(-1)^2',
    'not (a and b)', 'not a and b', '(a or b) and c', 'a - (b - c)', '(a - b) - c', 'a - -b', '(i - 1) >> 1',
    'i - (1 >> 1)', '(sum x : Range 2. x) + 1', 'if a then sum x : Range 2. x else 0', 'x mod 2^n',
    '[| [i == j] | i : {x : Qubits n | parity(x) == 0}, j : (Range 2 * Range 3) * Range 4 |]',
    'dsum t : Range 3 * Range 2. A', 'prod k : Range n, l : Range 2. 0.5', '1e-1 + 0.25', 'f(g(x), (y, z))',
])
def test_printer_round_trip_expressions(src):
    e = parse_expr(src)
    assert parse_expr(printer.expr(e)) == e


# ---------------------------------------------------------------- lexical rules

def test_numerals():
    assert parse_expr('25') == A.Num(25)
    assert parse_expr('0.25') == A.Dec(Fraction(1, 4))
    assert parse_expr('1e-1') == A.Dec(Fraction(1, 10))
    assert parse_expr('1e3') == A.Dec(Fraction(1000))
    assert parse_expr('2.5e1') == A.Dec(Fraction(25))
    assert parse_expr('0.1 * 3') == A.BinOp('*', A.Dec(Fraction(1, 10)), A.Num(3))


def test_decimals_print_without_their_source_text():
    # a decimal built without the text it was written as (as a tool may build one) prints in its shortest spelling
    for value, text in [(Fraction(1, 2), '0.5'), (Fraction(1, 10), '0.1'), (Fraction(3, 20), '0.15'),
                        (Fraction(-7, 40), '-0.175'), (Fraction(5), '5.0'), (Fraction(1, 1000), '0.001')]:
        assert printer.dec_text(A.Dec(value)) == text
        assert parse_expr(text.lstrip('-')) == A.Dec(abs(value))
    with pytest.raises(ValueError):
        printer.dec_text(A.Dec(Fraction(1, 3)))


def test_point_after_digits_ends_a_binder_type():
    e = parse_expr('sum x : Range 4. 0.25')
    assert e == A.SumE((A.Binder('x', A.TRange(A.Num(4))),), A.Dec(Fraction(1, 4)))


def test_projection_versus_decimal_point():
    assert parse_expr('a.1.2') == A.Proj(A.Proj(A.Name('a'), 1), 2)
    assert parse_expr('(x, y).2') == A.Proj(A.Tuple((A.Name('x'), A.Name('y'))), 2)
    assert parse_expr('t[0].1') == A.Proj(A.Lookup('t', (A.Num(0),)), 1)
    assert parse_expr('1.5') == A.Dec(Fraction(3, 2))
    parse_err('sum x : Range L.2 * M', parse_expr)  # `.2` right after a name is a projection, not the binder's dot


def test_point_before_digit_is_an_error():
    err = parse_err('[| .5 | i, j : Range 2 |]')
    assert 'write `0.5`' in err.message
    assert (err.span.line, err.span.col) == (1, 4)


def test_lookup_versus_bracket():
    assert parse_expr('vel[a]') == A.Lookup('vel', (A.Name('a'),))
    assert parse_expr('2 * [a == b]') == A.BinOp('*', A.Num(2), A.Bracket(A.Compare('==', A.Name('a'), A.Name('b'))))
    assert parse_expr('kel[i, j]') == A.Lookup('kel', (A.Name('i'), A.Name('j')))
    err = parse_err('vel [a]', parse_expr)
    assert any('directly' in n for n in err.notes)


def test_comprehension_brackets():
    e = parse_expr('[| [i == j] | i, j : Qubits n |]')
    assert isinstance(e, A.Comprehension) and e.row.name == 'i' and e.col.name == 'j'
    assert e.row.type == A.TQubits(A.Name('n'))


def test_comprehension_binds_its_row_and_its_column_or_its_row_alone():
    e = parse_err('[| 1 | i, j, k : Range 2 |]', parse_expr)
    assert 'not 3' in e.message and 'row alone' in e.message
    parse_err('[| 1 | i : Range 2, j : Range 2, k : Unit |]', parse_expr)
    parse_err('[| 1 | |]', parse_expr)


def test_a_comprehension_of_its_row_alone_is_a_column():
    """`[| e | i : t |]` is `[| e | i : t, _ : Unit |]`, the column's variable one no program can write."""
    one = parse_expr('[| i | i : Range N |]')
    two = parse_expr('[| i | i : Range N, j : Unit |]')
    assert isinstance(one, A.Comprehension)
    assert (one.body, one.row) == (two.body, two.row)
    assert one.col == A.Binder(A.ROW_ALONE, A.TUnit())
    assert not A.ROW_ALONE[0].isalpha()  # a name starts with a letter
    parse_err(f'[| i | i : Range N, {A.ROW_ALONE} : Unit |]', parse_expr)
    # the other forms of one group are as they were
    pair = parse_expr('[| i + j | i, j : Range N |]')
    assert (pair.row.name, pair.col.name) == ('i', 'j') and pair.col.type == A.TRange(A.Name('N'))
    for t in ('Qubits n', 'Unit', 'Range 2 * Range 3', '{x : Range 4 | x < 2}'):
        assert parse_expr(f'[| 1 | i : {t} |]').row.type == parse_type(t)


@pytest.mark.parametrize('text', ['[| i | i : Range N |]', '[| 1 | z : Range 2 * Range 3 |]',
                                  '[| i | i : Range N |] @ [| i | i : Range N |]\'',
                                  'sum k : Range 2. [| i + k | i : Range N |]'])
def test_the_row_alone_prints_as_written(text):
    e = parse_expr(text)
    assert printer.expr(e) == text
    assert parse_expr(printer.expr(e)) == e


def test_declaration_spans_lines_inside_brackets():
    prog = parse_program('table c : Range 2 -> Value = (\n  0.5,\n  1e-1)\n[| c[i] | i, j : Range 2 |]\n')
    assert prog.decls[0] == A.TableDecl('c', A.TRange(A.Num(2)), 'Value', (A.Dec(Fraction(1, 2)), A.Dec(Fraction(1, 10))))


def test_declaration_ends_at_end_of_line():
    parse_err('def f = 1\n  + 2\n[| f | i, j : Range 2 |]\n')


def test_result_spans_lines():
    prog = parse_program('param n\n[| 1\n | i, j :\n Qubits n |]\n')
    assert isinstance(prog.result, A.Comprehension)


def test_declarations_come_first():
    err = parse_err('[| 1 | i, j : Range 2 |]\nparam n\n')
    assert any('before' in n for n in err.notes)


def test_comments_and_non_ascii():
    parse_program('# Jordan–Wigner, ⊗, Σ\n[| 1 | i, j : Range 2 |]  # ⟦ ⟧\n')
    err = parse_err('[| 1 | i, j : Qubits 1 |] ⊗ [| 1 | i, j : Qubits 1 |]')
    assert '`kron`' in err.message
    err = parse_err('Σ x : Range 2. x', parse_expr)
    assert '`sum`' in err.message
    err = parse_err('[| 1 | i, j : Range 2 |] é')
    assert 'ASCII' in err.message


def test_non_ascii_digits_are_not_digits():
    # str.isdigit accepts other scripts' digits and superscripts: they must not join an ASCII numeral
    for src in ('12\u00b2', '1\u0661', 'x.1\u00b2', '1.5\u00b2', '1e\u0662'):
        err = parse_err(src, parse_expr)
        assert 'ASCII' in err.message, (src, err.message)
    assert '`^2`' in parse_err('12\u00b2', parse_expr).message


def test_unclosed_comprehension_points_at_opener():
    err = parse_err('param n\n[| [i == j] | i, j : Qubits n\n')
    assert (err.span.line, err.span.col) == (2, 1)
    assert '`|]`' in err.message


def test_mismatched_bracket():
    parse_err('[| (1] | i, j : Range 2 |]')


# ---------------------------------------------------------------- precedence

def test_precedence_follows_python():
    assert parse_expr('i - 1 >> 1') == parse_expr('(i - 1) >> 1')
    assert parse_expr('-1^2') == A.Neg(A.BinOp('^', A.Num(1), A.Num(2)))
    assert parse_expr('2^1^2') == A.BinOp('^', A.Num(2), A.BinOp('^', A.Num(1), A.Num(2)))
    assert parse_expr('2^-1') == A.BinOp('^', A.Num(2), A.Neg(A.Num(1)))
    assert parse_expr('i == j xor (1 << p)') == parse_expr('i == (j xor (1 << p))')
    assert parse_expr('a & b xor c') == parse_expr('(a & b) xor c')
    assert parse_expr('a + b << c') == parse_expr('(a + b) << c')
    assert parse_expr('not a == b') == A.Not(parse_expr('a == b'))
    assert parse_expr('a and b or c and d') == parse_expr('(a and b) or (c and d)')


def test_binder_body_extends_right():
    e = parse_expr('sum x : Range 2. A + B')
    assert isinstance(e, A.SumE) and isinstance(e.body, A.BinOp)
    parse_err('A + sum x : Range 2. B', parse_expr)


def test_comparisons_do_not_chain():
    err = parse_err('a < b < c', parse_expr)
    assert any('chain' in n for n in err.notes)


def test_kron_chain_is_n_ary_and_does_not_mix_with_matmul():
    assert parse_expr('A kron B kron C') == A.Kron((A.Name('A'), A.Name('B'), A.Name('C')))
    assert parse_expr('(A kron B) kron C') == A.Kron((A.Kron((A.Name('A'), A.Name('B'))), A.Name('C')))
    err = parse_err('A @ B kron C', parse_expr)
    assert 'parentheses' in err.message


def test_matmul_chain_is_left_associative():
    assert parse_expr("G @ Q @ G'") == A.BinOp('@', A.BinOp('@', A.Name('G'), A.Name('Q')), A.Adjoint(A.Name('G')))


# ---------------------------------------------------------------- types and declarations

def test_types():
    assert parse_type('Qubits (2 * L * L)') == A.TQubits(A.BinOp('*', A.BinOp('*', A.Num(2), A.Name('L')), A.Name('L')))
    assert parse_type('V * V * V') == A.TProduct((A.TName('V'),) * 3)
    assert parse_type('(V * V) * V') == A.TProduct((A.TProduct((A.TName('V'),) * 2), A.TName('V')))
    assert parse_type('Unit') == A.TUnit()


def test_declarations():
    prog = parse_program('param n >= 3\nparam a, b\nconst t, u\ntype V = Range 3\ndef f(x, y) = x + y\n'
                         'def g = 1\nuse pauli(Qubits n)\n[| 1 | i, j : V |]\n')
    d = prog.decls
    assert d[0] == A.ParamDecl(('n',), 3)
    assert d[1] == A.ParamDecl(('a', 'b'))
    assert d[2] == A.ConstDecl(('t', 'u'))
    assert d[3] == A.TypeDecl('V', A.TRange(A.Num(3)))
    assert d[4] == A.DefDecl('f', ('x', 'y'), A.BinOp('+', A.Name('x'), A.Name('y')))
    assert d[5] == A.DefDecl('g', None, A.Num(1))
    assert d[6] == A.UseDecl('pauli', (A.TQubits(A.Name('n')),))


def test_minimum_only_on_a_lone_parameter():
    err = parse_err('param n, m >= 2\n[| 1 | i, j : Range 2 |]\n')
    assert any('alone' in n for n in err.notes)


def test_dsum_takes_one_binder():
    err = parse_err('dsum a, b : Range 2. M', parse_expr)
    assert any('one binder' in n for n in err.notes)


def test_builtin_arity():
    parse_err('phase(i)', parse_expr)
    parse_err('parity(i, j)', parse_expr)


def test_spans():
    prog = parse_program('param n\n[| [i == (j, j)] | i, j : Qubits n |]\n', 'E03.mb')
    cmp = prog.result.body.cond
    assert (cmp.span.file, cmp.span.line, cmp.span.col, cmp.span.end_col) == ('E03.mb', 2, 5, 16)


@pytest.mark.parametrize('written', ['(Unit)', '((Range 2))', '(Unit * Unit) * Unit', 'Unit * (Unit * Unit)',
                                     '(Range 2 * Range 3) * (Range 4)', 'Range (n + 1) * (Qubits n)'])
def test_a_types_span_covers_its_parentheses(written):
    """A type's span is what was written, a parenthesized component's parentheses with it, so an error at the type
    underlines it whole (a product's span ended at its last component's inside: `Unit * (Unit * Unit`)."""
    type_ = parse_type(written)
    assert written[type_.span.start:type_.span.end] == written


def test_tokens_are_deterministic():
    text = corpus_path('L18').read_text()
    assert [(t.type, t.value) for t in tokenize(text)] == [(t.type, t.value) for t in tokenize(text)]
