"""Div, Index sums and products, qualified uses, library scope, `mod`/`div` next to `+`/`-`, parameter bases,
log, transpose and conj, warnings."""
from fractions import Fraction

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.analysis.ranges import Interval
from marble_quantum.analysis.scoped import range_in_program
from marble_quantum.types.decide import Unknown
from marble_quantum.analysis.warnings import find_warnings
from marble_quantum.cli import main
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import ast as A
from marble_quantum.syntax import core as C
from marble_quantum.syntax.parser import parse_expr, parse_program
from marble_quantum.types import rtypes as R
from marble_quantum.types.sizes import parameter_size
from helpers import ACCEPTED, CORPUS, corpus_path
from corpus_matrices import WARNINGS

n, N, d, L = (parameter_size(x) for x in ('n', 'N', 'd', 'L'))


def chk(text: str):
    return marble.check_source(text)


def fails(text: str, code: str) -> MarbleError:
    with pytest.raises(MarbleError) as e:
        chk(text)
    assert e.value.code == code, str(e.value)
    return e.value


def scalar(body: str, decls: str = '', params=None, consts=None) -> complex:
    prog = chk(f'{decls}[| {body} | i, j : Unit |]\n')
    return complex(marble.evaluate_with_doubles(prog, params or {}, consts or {}).matrix[0, 0])


# ---------------------------------------------------------------- div

def test_div_parses_at_level_4():
    a, b, c = A.Name('a'), A.Name('b'), A.Name('c')
    assert parse_expr('a * b div c') == A.BinOp('div', A.BinOp('*', a, b), c)
    assert parse_expr('a div b ^ c') == A.BinOp('div', a, A.BinOp('^', b, c))
    assert parse_expr('x div 3 mod 3') == A.BinOp('mod', A.BinOp('div', A.Name('x'), A.Num(3)), A.Num(3))
    assert parse_expr('(a div b) << c') == A.BinOp('<<', A.BinOp('div', a, b), c)


@pytest.mark.parametrize('body,want', [('(-7) div 2', -4), ('7 div (-2)', -4), ('(-7) div (-2)', 3), ('5 div 0', 0),
                                       ('0 div 0', 0), ('((-7) div 3) * 3 + ((-7) mod 3)', -7), ('100 div 2^3', 12),
                                       ('(2^70 + 5) div 2^68', 4)])
def test_div_is_floor_division(body, want):
    assert scalar(body) == want


def test_div_is_not_a_size():
    fails('param n\n[| 1 | i, j : Range (n div 2) |]\n', 'type')


# ---------------------------------------------------------------- Index sums and products

def test_index_sum_and_product_typing():
    b = chk('param n\n[| [i == (sum k : Range n. bit(j, k))] | i, j : Qubits n |]\n').result.body
    assert isinstance(b.cond.right, C.ISum) and b.cond.right.ty == C.SCALAR_INDEX
    b = chk('[| prod k : Range 3. (j + k) | i, j : Range 4 |]\n').result.body
    assert isinstance(b, C.Conv) and isinstance(b.operand, C.IProd)
    b = chk('[| sum k : Range 3. 0.5 * k | i, j : Range 4 |]\n').result.body
    assert isinstance(b, C.VSum)
    fails(corpus_path('E21').read_text(), 'type')              # a Value sum used as an index
    fails('[| sum k : Range 3. (k, k) | i, j : Range 4 |]\n', 'type')  # a tuple body
    fails('prod k : Range 2. [| 1 | i, j : Range 2 |]\n', 'type')


def test_index_sum_over_a_subset_is_a_value_sum():
    # subsets expand before typing: the guarded body [b] * e is a Value
    b = chk('[| sum k : {x : Range 6 | x mod 2 == 0}. k | i, j : Unit |]\n').result.body
    assert isinstance(b, C.VSum)
    assert scalar('sum k : {x : Range 6 | x mod 2 == 0}. k') == 6
    assert scalar('prod k : {x : Range 6 | x mod 2 == 0}. k + 1') == 15


def test_index_products_are_exact():
    want = 1
    for k in range(40):
        want *= k + 2
    assert scalar(f'[(prod k : Range 40. (k + 2)) mod 1000003 == {want % 1000003}]') == 1
    prog = chk('param n\n[| (prod k : Range n. (i + k + 2)) mod 1000003 | i, j : Range 3 |]\n')
    m = marble.evaluate_with_doubles(prog, {'n': 30}).matrix
    for i in range(3):
        w = 1
        for k in range(30):
            w *= i + k + 2
        assert m[i, 0] == w % 1000003


# ---------------------------------------------------------------- qualified uses and library scope

def test_qualified_names_lex_as_one_name():
    assert parse_expr('a.X(0) kron b.Z(k)') == A.Kron((A.Call('a.X', (A.Num(0),)), A.Call('b.Z', (A.Name('k'),))))
    assert parse_expr('q.tbl[e]') == A.Lookup('q.tbl', (A.Name('e'),))
    prog = parse_program('use pauli(Qubits 1) as c\nc.X(0)\n')
    assert prog.decls[0] == A.UseDecl('pauli', (A.TQubits(A.Num(1)),), 'c')


def test_qualified_names_cannot_be_declared():
    for text in ['def q.f = 1\n[| 1 | i, j : Unit |]\n', '[| 1 | q.i, j : Unit |]\n', 'param a.b\n[| 1 | i, j : Unit |]\n']:
        with pytest.raises(MarbleError) as e:
            parse_program(text)
        assert e.value.code == 'parse'


def test_one_library_at_two_types():
    prog = marble.check_file(corpus_path('L35'))
    assert R.types_equal(prog.result_type.out, marble.type_from_text('Qubits 1 * Qubits n'))


def test_identical_uses_count_once():
    marble.check_file(corpus_path('L36'))  # the program and hop.mb both use pauli(Qubits n)
    chk('param n\nuse pauli(Qubits n)\nuse pauli(Range (2^n))\nZ(0)\n')  # equal types


def test_second_use_at_other_types_is_reported_at_the_use():
    """The error points at the second `use` of the program, with a note at the first, and suggests `as`."""
    with pytest.raises(MarbleError) as e:
        marble.check_file(corpus_path('E18'))
    err = e.value
    assert err.code == 'def'
    assert (err.span.line, err.span.col) == (3, 1)
    assert err.span.file.endswith('E18.mb')
    assert any(':2:1' in note for note in err.notes)
    assert any('as q' in note for note in err.notes)


def test_qualified_name_errors():
    fails(corpus_path('E19').read_text(), 'def')
    fails('use pauli(Qubits 1) as q\nq\n', 'def')
    fails('param n\nuse pauli(Qubits 1) as q\n[| 1 | q, j : Unit |]\n', 'def')
    fails('param n\nn.X(0)\n', 'def')


def test_library_binders_are_local():
    prog = marble.check_file(corpus_path('L37'))  # declares const i and table j, uses pauli
    names = [b for node in C.walk(prog.result) for b, _ in C.bound_vars(node)]
    assert 'i' not in names and 'j' not in names    # renamed in the expansion


def test_expanded_l37_reparses():
    from marble_quantum.syntax import printer
    from marble_quantum.diagnostics import Sources
    from marble_quantum.expand.defs import expand
    prog = marble.expand_file(corpus_path('L37')).program
    text = printer.program(prog)
    again = expand(parse_program(text, '<x>'), Sources(), None).program
    assert again == prog


def test_bound_variable_reusing_an_imported_name():
    fails(corpus_path('E23').read_text(), 'def')


# ---------------------------------------------------------------- mod and div next to + and -

@pytest.mark.parametrize('text', ['j + 1 mod N', 'x mod N - 1', '(j mod 3) * 2 + j div 3', '2 * x div 3 + 1',
                                  '-x mod N + 1', 'a - b div c'])
def test_mod_div_next_to_plus_needs_parentheses(text):
    with pytest.raises(MarbleError) as e:
        parse_expr(text)
    assert e.value.code == 'parse' and 'Python would read this as' in e.value.message


def test_mod_next_to_plus_in_a_kron_chain():
    # the message must not read the operator of a Kron node, which a chain of Kronecker products does not have
    with pytest.raises(MarbleError) as e:
        parse_expr('a kron b mod c kron d + e')
    assert e.value.code == 'parse' and '`mod` next to `+`' in e.value.message
    assert 'Python would read this as' in e.value.message


@pytest.mark.parametrize('text', ['(j + 1) mod N', 'j + (1 mod N)', '(x mod N) - 1', 'x * 2 + y', 'x mod N',
                                  '((j mod 3) * 2) + (j div 3)', 'f(x mod 3) + 1', '[x mod 3 == 0] + 1'])
def test_mod_div_with_parentheses_is_fine(text):
    parse_expr(text)


def test_definition_uses_are_not_checked_for_the_rule():
    from marble_quantum.syntax import printer
    text = 'param N\ndef dig(x) = x mod 3\n[| [i == dig(j) + 1] | i, j : Range N |]\n'
    chk(text)                                   # the rule is checked on the program's own text
    printed = printer.program(_expanded(text))
    assert '(j mod 3) + 1' in printed           # the printer adds the parentheses the rule needs
    assert _expanded(printed) == _expanded(text)


def _expanded(text):
    from marble_quantum.diagnostics import Sources
    from marble_quantum.expand.defs import expand
    return expand(parse_program(text, '<x>'), Sources(), None).program


# ---------------------------------------------------------------- parameter bases

def test_parameter_bases_in_sizes():
    prog = marble.check_file(corpus_path('L38'))
    assert prog.domain().positive_minima() == {'L': 2, 'd': 2}
    assert prog.domain().describe() == 'L >= 2, d >= 2'
    fails('param d, n\n[| 1 | i, j : Range (d^(2^n)) |]\n', 'type')
    fails('const t\nparam n\n[| 1 | i, j : Range (t^n) |]\n', 'type')
    assert R.types_equal(marble.type_from_text('Range (d^L * d)'), marble.type_from_text('Range (d^(L + 1))'))


# ---------------------------------------------------------------- log, transpose and conj

@pytest.mark.parametrize('body,want', [('log(1)', 0), ('log(0)', 0), ('log(-1)', np.pi * 1j), ('log(0 - 1.0)', np.pi * 1j),
                                       ('log(-(1.0))', np.pi * 1j), ('exp(log(2.5))', 2.5), ('conj(2 + 3 * im)', 2 - 3j),
                                       ('conj(conj(im))', 1j)])
def test_log_and_conj(body, want):
    assert abs(scalar(body) - want) < 1e-12


def test_a_value_exponent_is_the_principal_power():
    """A Value exponent is the principal power: exp(alpha * log(x)) is its value except at x = 0, where log 0 = 0
    would make it 1, while x^alpha is 0."""
    src = 'const alpha\n[| [i == j] * i ^ alpha - [i == j] * exp(alpha * log(i)) | i, j : Range 3 |]\n'
    m = np.asarray(marble.evaluate_with_doubles(chk(src), {}, {'alpha': Fraction(3, 2)}).matrix, dtype=complex)
    assert np.allclose(np.diag(m), [-1, 0, 0])  # 0^alpha - exp(alpha * 0) at i = 0, equal elsewhere


def test_transpose_and_conj_of_matrices():
    m = '[| (i + 1) * 10 + j + im * j | i : Range 2, j : Range 3 |]'
    a = marble.evaluate_with_doubles(chk(m + '\n'), {}).matrix
    assert np.array_equal(marble.evaluate_with_doubles(chk(f'transpose({m})\n'), {}).matrix, a.T)
    assert np.array_equal(marble.evaluate_with_doubles(chk(f'conj({m})\n'), {}).matrix, a.conj())
    prog = chk(f'transpose({m})\n')
    assert isinstance(prog.result, C.Transpose)
    assert R.types_equal(prog.result_type.out, marble.type_from_text('Range 3'))
    prog = chk(f'conj({m})\n')
    assert isinstance(prog.result, C.Transpose) and isinstance(prog.result.operand, C.Adjoint)
    fails(corpus_path('E28').read_text(), 'type')


# ---------------------------------------------------------------- warnings

@pytest.mark.parametrize('pid', ACCEPTED)
def test_warning_codes(pid):
    prog = marble.check_file(corpus_path(pid))
    assert sorted({w.code for w in find_warnings(prog)}) == sorted(set(WARNINGS.get(pid, [])))


def test_warnings_are_located_like_errors():
    ws = find_warnings(marble.check_file(corpus_path('W04')))
    assert len(ws) == 1 and ws[0].header == 'warning[position]'
    assert ws[0].origin and ws[0].origin[0].name == 'X'          # reported at the use of X, with the chain
    assert ws[0].located().line == 4


def test_warning_guards():
    quiet = ['[i != j] / (i - j)', 'if i == j then 0 else 1 / (i - j)', '[i != j] / (i - j)^2',
             'if i < j then 1 / (j - i) else 0', '[i > j] * exp(-log(i - j))', '[i != j and i < 3] / (i - j)',
             '[i != 0] / i', 'if i == 0 then 0 else log(i)']
    for body in quiet:
        assert not find_warnings(chk(f'param N\n[| {body} | i, j : Range N |]\n')), body
    loud = ['1 / (i - j)', '[i >= j] / (i - j)', 'log(i)', '[i != j] / (i - j + 1)', '1 / i']
    for body in loud:
        assert [w.code for w in find_warnings(chk(f'param N\n[| {body} | i, j : Range N |]\n'))] == ['zero'], body


def test_unknown_ranges_give_no_warning():
    # (i - 2)^2 has an unknown range (the sign of N - 3 is not decided), so a shift by it gives no
    # warning; (i - j)^2 has the range [0, (N - 1)^2], which is never negative
    assert not find_warnings(chk('param N\n[| [i == j << (i - 2)^2] | i, j : Range N |]\n'))
    assert not find_warnings(chk('param N\n[| [i == j << (i - j)^2] | i, j : Range N |]\n'))
    assert find_warnings(chk('param N\n[| [i == j << (2 - i)^3] | i, j : Range N |]\n'))[0].code == 'shift'


def test_strict(capsys):
    import os
    old = os.getcwd()
    os.chdir(CORPUS)
    try:
        assert main(['check', 'W06.mb', '--strict']) == 1
        assert main(['check', 'W07.mb', '--strict']) == 0
        assert main(['check', 'W06.mb']) == 1  # witnessed at N = 1 (i = j = 0): an error, not a warning
        assert main(['check', 'W06.mb', '--lenient']) == 0
        err = capsys.readouterr().err
        assert 'error[zero]' in err and 'warning[zero]' in err and '--> W06.mb:3:1' in err
    finally:
        os.chdir(old)


# ---------------------------------------------------------------- range analysis

def rng(expr, decls='param n, N, L\nparam d >= 2\n', **vars_):
    return range_in_program(decls + '[| 1 | i, j : Range 2 |]\n', '<t>', expr, list(vars_.items())).range


def same(r, lo, hi):
    return isinstance(r, Interval) and r.lower - lo == 0 and r.upper - hi == 0


def test_range_of_div():
    assert same(rng('x div 3', x='Range 10'), 0, 3)
    assert same(rng('(x - 5) div 2', x='Range 10'), -3, 2)
    r = rng('x div N', x='Range N')
    assert all(r.at_parameters({'N': v}).lower == 0 and r.at_parameters({'N': v}).upper == 0 for v in range(1, 6))
    r = rng('x div d', x='Range (d^n)')
    for dv in range(2, 5):
        for nv in range(0, 4):
            got = r.at_parameters({'d': dv, 'n': nv})
            assert (got.lower, got.upper) == (0, (dv ** nv - 1) // dv)
    assert rng('x div y', x='Range 4', y='Range 3') is Unknown
    assert rng('x div (N - 1)', x='Range N') is Unknown


def test_range_of_index_sums_and_products():
    assert same(rng('sum k : Range n. bit(x, k)', x='Qubits n'), 0, n)
    assert same(rng('sum k : Range 3. (k - 1)'), -3, 3)
    assert rng('prod k : Range 3. (k + 1)') is Unknown


def test_range_of_parameter_bases():
    assert same(rng('d^x', x='Range L'), 1, d ** (L - 1))
    assert rng('N^x', x='Range 3') is Unknown      # N may be 0
    with pytest.raises(MarbleError, match='range analysis is for Index expressions'):
        rng('d^(x - 1)', x='Range 3')  # an exponent that may be negative: the number power (docs/NUMBERS.md)


# ---------------------------------------------------------------- the bugs

def test_b1_printed_types_reparse():
    """Every type the corpus prints re-parses to an equal type, and its text has no `/`."""
    types = []
    for pid in ACCEPTED:
        prog = marble.check_file(corpus_path(pid))
        types += [prog.result_type.out, prog.result_type.inp]
        for node in C.walk(prog.result):
            types += [t for _, t in C.bound_vars(node)]
    types += [marble.type_from_text(t) for t in ['Range (2^(n - 1) - 1)', 'Range (2^n * 3^n)', 'Range (d^L * d)',
                                                 'Range (6 * 2^n - 1)', 'Range (2^(n - 2) + 2^(n - 1))']]
    for t in types:
        text = marble.show_type(t)
        assert '/' not in text, text
        assert R.types_equal(marble.type_from_text(text), t), text


def test_b1_example():
    prog = chk('param n\n[| 1 | i, j : Range (2^(n - 1) - 1) |]\n')
    assert marble.show_type(prog.result_type.out) == 'Range (2^(n - 1) - 1)'


def test_b3_hint_is_plain_text():
    with pytest.raises(MarbleError) as e:
        parse_program('[| 1 | i, j : Range 2 × Range 2 |]\n')
    assert 'is written `*` (the product type)' in e.value.message


def test_b4_constraints_that_always_hold_are_not_reported():
    prog = chk('param L, m\ntype Fock = Qubits (m * L)\n[| 1 | i, j : Fock |] kron [| 1 | i, j : Range (L - 1) |]\n')
    assert prog.domain().describe() == 'L >= 2'
