"""Expansion of definitions, type aliases, libraries and notation."""
import re
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError, Sources, origins
from marble_quantum.expand.defs import expand
from marble_quantum.syntax import ast as A
from marble_quantum.syntax import printer
from marble_quantum.syntax.parser import parse_expr, parse_program
from marble_quantum.types.check import check
from helpers import ACCEPTED, corpus_path


def ex(text: str, path=None, lib_dirs=()):
    sources = Sources()
    name = str(path) if path is not None else '<test>'
    sources.add(name, text)
    return expand(parse_program(text, name), sources, path, lib_dirs).program


def result(text: str):
    return ex(text).result


def def_err(text: str, path=None, lib_dirs=(), code='def'):
    with pytest.raises(MarbleError) as e:
        ex(text, path, lib_dirs)
    assert e.value.code == code, str(e.value)
    return e.value


# ---------------------------------------------------------------- definitions

def test_definition_with_arguments_is_substituted_parenthesized():
    r = result('param N\ndef sq(x) = x * x\n[| sq(i - j) | i, j : Range N |]\n')
    assert r.body == parse_expr('(i - j) * (i - j)')


def test_substitution_is_simultaneous():
    r = result('def f(a, b) = a - b\n[| f(j, i) | i, j : Range 2 |]\n')
    assert r.body == parse_expr('j - i')


def test_capture_avoidance():
    # the body binds i; the argument mentions the outer i, which must not be captured
    r = result('def f(x) = sum i : Range 2. x + i\n[| f(i) | i, j : Range 3 |]\n')
    s = r.body
    assert isinstance(s, A.SumE)
    inner = s.binders[0].name
    assert inner != 'i'
    assert s.body == A.BinOp('+', A.Name('i'), A.Name(inner))


def test_capture_avoidance_in_comprehension_binders():
    r = result('param n\ndef D(p) = [| [i == j xor p] | i, j : Qubits n |]\n'
               'sum i : Range n. D(1 << i)\n')
    comp = r.body
    assert comp.row.name != 'i' and comp.col.name != 'i'
    assert comp.body == parse_expr(f'[{comp.row.name} == {comp.col.name} xor (1 << i)]')


def test_fresh_names_avoid_every_identifier():
    r = result('def f(x) = sum i : Range 2. x + i\ndef g = 1\n[| f(i) + i_1 * 0 | i, i_1 : Range 3 |]\n')
    assert r.body.left.binders[0].name == 'i_2'


# A fresh name avoids every name the program writes whether or not its source text was registered: the names come from
# the parser's tokens (Program.names_written), which a parsed program always carries. Before, expand called without the
# text in its Sources noted no name, so a definition's binder could be renamed to one the program writes and capture it
# (tests/test_interface_contracts.py's expansion: 6i + 6 where 6i + 9).
CAPTURE_PROGRAMS = {
    'a binder renamed to a written name': 'def F(x) = sum i : Range 2. x + i\n[| sum i_1 : Range 3. F(i + i_1) | i, j : Range 2 |]\n',
    'two written names in turn': ('def F(x) = sum i : Range 2. x + i\n'
                                  '[| sum i_1 : Range 2. sum i_2 : Range 2. F(i + i_1 + i_2) | i, j : Range 2 |]\n'),
    'definitions two deep': ('def G(y) = sum k : Range 2. y * k\ndef F(x) = sum i : Range 2. G(x + i)\n'
                             '[| sum i_1 : Range 2. sum k_1 : Range 2. F(i + i_1 + k_1) | i, j : Range 2 |]\n'),
    'a comprehension binder': ('param n >= 1\ndef D(p) = [| [i == j xor p] | i, j : Qubits n |]\n'
                               'sum i_1 : Range 2. sum i : Range 2. D(i + i_1)\n'),
}


@pytest.mark.parametrize('name', CAPTURE_PROGRAMS)
def test_a_program_expanded_without_its_source_text_captures_no_name(name):
    text = CAPTURE_PROGRAMS[name]
    sizes = {'n': 1} if 'param n' in text else {}
    with_text = marble.evaluate_with_doubles(marble.check_source(text), sizes).matrix
    without_text = marble.evaluate_with_doubles(check(expand(parse_program(text), Sources())), sizes).matrix
    assert with_text.tolist() == without_text.tolist(), (name, with_text, without_text)


def test_shadowing_argument_is_not_substituted():
    r = result('def f(x) = x + (sum x : Range 2. x)\n[| f(i) | i, j : Range 3 |]\n')
    assert r.body == parse_expr('i + (sum x : Range 2. x)')


def test_nested_definitions_three_deep():
    prog = marble.expand_file(corpus_path('L18')).program
    names = {n.name for n in A.walk(prog.result) if isinstance(n, A.Name)}
    assert {'s', 'x', 'y', 'd', 'L', 't', 'u', 'i', 'j'} >= names


def test_origin_chain_records_uses():
    """A node's chain of uses is the frames along its path: a use marks its body's root, which is shared."""
    prog = marble.expand_file(corpus_path('L18')).program
    nodes = list(A.walk(prog.result))
    found = origins([prog.result], nodes, A.children)
    names = {tuple(f.name for f in found[id(n)]) for n in nodes}
    assert ('gamma0', 'Zbelow') in names
    assert ('gamma1', 'Y') in names
    assert ('Z',) in names


def test_used_before_defined():
    err = def_err(corpus_path('E04').read_text())
    assert 'before it is defined' in err.message


def test_recursive_definition():
    err = def_err('def A = A + 1\n[| A | i, j : Range 2 |]\n')
    assert 'not recursive' in err.message


def test_wrong_number_of_arguments():
    def_err(corpus_path('E09').read_text())
    def_err('def f(x) = x\n[| f | i, j : Range 2 |]\n')
    def_err('def f = 1\n[| f(i) | i, j : Range 2 |]\n')


def test_declared_twice():
    def_err(corpus_path('E10').read_text())
    def_err('param n\nconst n\n[| 1 | i, j : Range 2 |]\n')
    def_err('param n\ndef n = 1\n[| 1 | i, j : Range 2 |]\n')


def test_bound_variable_reuses_declared_name():
    def_err(corpus_path('E11').read_text())
    def_err('param n\n[| sum n : Range 2. 1 | i, j : Range 2 |]\n')
    def_err('def f = 1\n[| 1 | i, j : {f : Range 2 | f == 0} |]\n')


def test_comprehension_binders_differ():
    def_err('[| 1 | i, i : Range 2 |]\n')


def test_undefined_name():
    err = def_err('[| k | i, j : Range 2 |]\n')
    assert '`k` is not defined' in err.message


def test_argument_names_are_local():
    r = result('param L\ndef f(L) = L + 1\n[| f(i) | i, j : Range L |]\n')
    assert r.body == parse_expr('i + 1')


def test_definition_in_a_size():
    r = result('param n\ndef m = n + 1\n[| 1 | i, j : Range m |]\n')
    assert r.row.type == A.TRange(parse_expr('n + 1'))


# ---------------------------------------------------------------- type aliases and libraries

def test_type_alias():
    r = result('type V = Range 3\n[| 1 | a, b : V * V |]\n')
    assert r.row.type == A.TProduct((A.TRange(A.Num(3)),) * 2)


def test_qubits_and_unit():
    """Qubits n is Range (2^n); Unit stays the empty product, not Range 1."""
    r = result('param n\n[| 1 | i : Qubits n, j : Unit |]\n')
    assert r.row.type == A.TRange(A.BinOp('^', A.Num(2), A.Name('n')))
    assert r.col.type == A.TUnit()


def test_library_with_type_parameter():
    prog = marble.expand_file(corpus_path('L29')).program
    comps = [n for n in A.walk(prog.result) if isinstance(n, A.Comprehension)]
    assert all(c.row.type == A.TRange(parse_expr('2^n')) for c in comps)


def test_missing_library():
    err = def_err(corpus_path('E14').read_text(), corpus_path('E14'))
    assert 'nosuchlib' in err.message


def test_library_found_beside_program_and_in_lib_dirs(tmp_path: Path):
    (tmp_path / 'mylib.mb').write_text('library mylib(R)\ntable w : Range 2 -> Value = (1, 2)\n'
                                       'def W = [| w[i] * [i == j] | i, j : R |]\n')
    prog = ex('use mylib(Range 2)\nW\n', tmp_path / 'p.mb')
    assert [d.name for d in prog.decls] == ['w']
    other = tmp_path / 'sub'
    other.mkdir()
    prog = ex('use mylib(Range 2)\nW\n', other / 'p.mb', lib_dirs=[tmp_path])
    assert isinstance(prog.result, A.Comprehension)


def test_library_cycle(tmp_path: Path):
    (tmp_path / 'a.mb').write_text('library a()\nuse b()\n')
    (tmp_path / 'b.mb').write_text('library b()\nuse a()\n')
    err = def_err('use a()\n[| 1 | i, j : Range 2 |]\n', tmp_path / 'p.mb')
    assert 'cycle' in err.message


def test_library_sees_only_its_own_names(tmp_path: Path):
    (tmp_path / 'leaky.mb').write_text('library leaky()\ndef F = [| n | i, j : Range 2 |]\n')
    err = def_err('param n\nuse leaky()\nF\n', tmp_path / 'p.mb')
    assert any('library' in note for note in err.notes)


def test_library_used_twice_declares_twice():
    def_err('param n\nuse pauli(Qubits n)\nuse pauli(Range 3)\n[| 1 | i, j : Range 2 |]\n')


def test_library_header_must_match(tmp_path: Path):
    (tmp_path / 'one.mb').write_text('library two()\n')
    def_err('use one()\n[| 1 | i, j : Range 2 |]\n', tmp_path / 'p.mb')


def test_library_type_argument_count():
    def_err('use pauli()\n[| 1 | i, j : Range 2 |]\n')


def test_library_declares_only_types_tables_defs_uses(tmp_path: Path):
    (tmp_path / 'bad.mb').write_text('library bad()\nparam n\n')
    def_err('use bad()\n[| 1 | i, j : Range 2 |]\n', tmp_path / 'p.mb', code='parse')


# ---------------------------------------------------------------- the expanded program re-parses

@pytest.mark.parametrize('pid', ACCEPTED)
def test_expanded_program_reparses(pid):
    prog = marble.expand_file(corpus_path(pid)).program
    text = printer.program(prog)
    assert ex(text) == prog
    assert printer.program(ex(text)) == text
    assert all(isinstance(d, (A.ParamDecl, A.ConstDecl, A.TableDecl)) for d in prog.decls)


def test_expanded_program_has_no_notation():
    for pid in ACCEPTED:
        prog = marble.expand_file(corpus_path(pid)).program
        for n in A.walk(prog):
            assert not isinstance(n, (A.Call, A.TQubits, A.TName))
            assert not (isinstance(n, A.Builtin) and n.fn == 'bit')
            assert not (isinstance(n, A.Compare) and n.op in ('!=', '>', '>='))
            assert not (isinstance(n, (A.SumE, A.ProdE)) and len(n.binders) != 1)
            assert not (isinstance(n, A.Lookup) and len(n.args) != 1)


def test_the_column_of_a_row_alone_gets_a_name_no_file_has():
    """`[| e | i : t |]` expands to a comprehension over a Unit column whose variable is fresh: no declaration, no
    variable of the program, and a different one for each such comprehension."""
    r = result('param n\n[| i | i : Range n |]\n')
    assert r.row.name == 'i' and r.col.type == A.TUnit() and r.col.name not in ('i', 'n', A.ROW_ALONE)
    assert r.col.name[0].isalpha()
    taken = result('const unit_1\ntable unit_2 : Unit -> Value = (1/2)\n[| unit_1 * i | i : Range 4 |]\n')
    assert taken.col.name not in ('unit_1', 'unit_2', 'i')
    two = result('[| 1 | i : Range 4 |] @ [| 1 | i : Range 4 |]\'\n')
    left, right = re.findall(r'(\w+) : Unit', printer.expr(two))
    assert left != right


def test_a_definition_of_a_row_alone():
    """A definition whose body is a row alone, used twice with different arguments."""
    r = result('param n\ndef e(m, k) = [| [i == k] | i : Range m |]\ne(n, 0) @ e(n, 1)\'\n')
    assert printer.expr(r).count(': Unit') == 2
    marble.check_source('param n >= 2\ndef e(m, k) = [| [i == k] | i : Range m |]\ne(n, 0) @ e(n, 1)\'\n')


@pytest.mark.parametrize('text', [
    "def g(A) = A @ [| 1 | i : Range 2 |]\ng([| i | i : Range 2 |]')\n",
    'def h(x) = x + 1\n[| h(i) | i : Range 4 |]\n',
    "def h(x) = x + 1\ndef col(m) = [| h(i) | i : Range m |]\nparam n >= 1\ncol(n) @ col(n)'\n",
    "def outer(A, B) = A @ B'\nouter([| i | i : Range 3 |], [| 2 * i | i : Range 3 |])\n",
    'def twice(A) = A kron A\ntwice([| i + 1 | i : Range 2 |])\n',
    "param n >= 1\nsum k : Range n. [| [i == k] | i : Range n |] @ [| [i == k] | i : Range n |]'\n",
    'def f(unit) = [| unit * i | i : Range 4 |]\nconst c\nf(c)\n',
    "def f(i) = [| i + j | j : Range 4 |]\n[| 1 | i : Range 4 |] @ f(3)'\n",
])
def test_no_unwritten_name_leaves_expansion(text):
    """A row alone through definitions, matrix arguments and substitution: every column the expansion prints is a
    name a program could write, and the program checks."""
    shown = printer.expr(result(text))
    assert ': Unit' in shown
    assert all(name[0].isalpha() for name in re.findall(r'(\w+) : ', shown))
    marble.check_source(text)
