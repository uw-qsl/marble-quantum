"""Decorator regression tests for shared tables, source defaults and exact decisions."""
import cProfile
import io
import json
import math as pymath
import pstats
import re
import tracemalloc
import warnings
from fractions import Fraction

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum._native import math as native_math
from marble_quantum.cli import main as cli_main
from marble_quantum.diagnostics import MarbleError
from helpers import steps
from python_programs import load

ZERO = {name: 0 for name, *_ in native_math.budget_knobs()}


def program(tmp_path, source: str):
    return load(tmp_path, source)


def entries(rows):
    return [[x.value.rational() if hasattr(x, 'value') else x for x in row] for row in rows]


def slope(xs, ys):
    """The upper-half slope of log(ys) against log(xs): the last two points."""
    return (pymath.log(ys[-1]) - pymath.log(ys[-2])) / (pymath.log(xs[-1]) - pymath.log(xs[-2]))


# A module list with shared rows is a small Python object and a table of many entries: `w = [[0] * m] * m` is two
# lists (2m slots) and m^2 entries; `t = [7]` doubled d times (`t = [t, t]`) is d + 1 lists and 2^d entries. With
# every budget at 0 the program must be refused before the entries are walked: the work before the refusal must not
# grow with the entries.

def _peak_and_calls(run):
    prof = cProfile.Profile()
    tracemalloc.start()
    prof.enable()
    try:
        run()
    except MarbleError:
        pass
    prof.disable()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak, pstats.Stats(prof, stream=io.StringIO()).total_calls


def test_a_module_table_with_shared_rows_is_refused_before_its_entries_are_walked(tmp_path):
    sizes, peaks = [], []
    for m in (256, 512, 1024):
        p = program(tmp_path, f'import marble_quantum as marble\nw = [[0] * {m}] * {m}\n\n\n@marble.program\ndef p():\n'
                              f'    return w[1][2]\n').p
        peak, _ = _peak_and_calls(lambda: p.matrix(**ZERO))
        sizes.append(m * m)
        peaks.append(peak)
    assert slope(sizes, peaks) <= 0.25, (sizes, peaks)


def test_a_module_table_doubled_by_sharing_is_refused_before_its_entries_are_walked(tmp_path):
    depths, calls = [], []
    for d in (12, 14, 16):
        p = program(tmp_path, f'import marble_quantum as marble\nt = [7]\nfor _ in range({d}):\n    t = [t, '
                              't]\n\n\n@marble.program\n'
                              f'def p():\n    return t' + '[0]' * (d + 1) + '\n').p
        _, c = _peak_and_calls(lambda: p.matrix(**ZERO))
        depths.append(2 ** d)
        calls.append(c)
    assert slope(depths, calls) <= 0.25, (depths, calls)


# A program decorated while its module runs (in a class body, or by a factory the module calls at its top level) is
# read from the text that ran, so its float default 1/4 is read exactly. The matrix is (1/4) I.

@pytest.mark.parametrize('source', [
    'import marble_quantum as marble\n\n\nclass Models:\n    @marble.program\n    def p(x: marble.Number = 1/4):\n'
    '        return [[x * (i == j) for j in range(2)] for i in range(2)]\n\n\nq = Models.p\n',
    'import marble_quantum as marble\n\n\ndef make():\n    @marble.program\n    def p(x: marble.Number = 1/4):\n'
    '        return [[x * (i == j) for j in range(2)] for i in range(2)]\n    return p\n\n\nq = make()\n',
], ids=['class body', 'factory called at import'])
def test_a_float_default_decorated_while_its_module_runs_is_read_exactly(tmp_path, source):
    q = program(tmp_path, source).q
    assert entries(q.matrix()) == [[Fraction(1, 4), 0], [0, Fraction(1, 4)]]


# n is an axis (range(n)), so the domain is n >= 1 and 2^(n - 1) is an integer there: w[0] % 2 is 1 at n = 1 and 0 at
# n = 2. The inline and table spellings agree in Python and in the text language.

@pytest.mark.parametrize('n', [1, 2])
def test_a_table_power_is_an_integer_on_the_domain_its_axes_give(tmp_path, n):
    want = np.eye(n) * ((2 ** (n - 1)) % 2)
    table = program(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef p(n: marble.Size):\n    w = '
                              '[2 ** (n - 1), 3]\n'
                              '    return [[(w[0] % 2) * (i == j) for j in range(n)] for i in range(n)]\n').p
    inline = program(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef p(n: marble.Size):\n'
                               '    return [[(2 ** (n - 1) % 2) * (i == j) for j in range(n)] for i in range(n)]\n').p
    assert np.array_equal(np.array(entries(inline.matrix(n=n)), dtype=float), want)
    assert np.array_equal(np.array(entries(table.matrix(n=n)), dtype=float), want)


def test_a_text_table_power_is_an_integer_on_the_domain_its_axes_give(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'p.mb').write_text('param n\ntable w : Range 2 -> Index = (2^(n - 1), 3)\n'
                                   '[| (w[0] mod 2) * [i == j] | i, j : Range n |]\n')
    assert cli_main(['compile', 'p.mb', '-p', 'n=1', '-o', str(tmp_path / 'out')]) == 0, capsys.readouterr().err


# sqrt(2)/2 is no integer, so `st[sqrt(2) / 2]` is outside st's index type at every point (the convention's own test:
# a fraction is no value of it). The search must witness it, or say it cannot evaluate it; "no point of the search
# reaches it" is false. (The marble dialect admits a Value subscript: obligations-conventions.mlir writes st[i / 2];
# marblec reads such a file.)

_IR = '''!m = !marble.matrix<["2"], ["2"]>
module {{
  marble.program "" {{
    marble.table @st : index ["5"] = ["0", "1", "2", "3", "4"]
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * {term}">) : !m
    marble.return %0 : !m
  }}
}}
'''


@pytest.mark.parametrize('term', ['@st[sqrt(2) / 2]', '@st[sqrt(2) - 1]', '@st[n * sqrt(2)]'])
def test_an_irrational_subscript_is_never_said_to_be_reached_nowhere(term):
    text = _IR.format(term=term).replace('marble.program ""', 'marble.program "n >= 1"')
    report, _, _ = compiler.obligations(text, {}, False, False, True, native_math.Budget(), True)
    lookup = [o for o in json.loads(report)['obligations'] if o['code'] == 'lookup']
    assert lookup and all(o['state'] == 'witnessed' or 'cannot evaluate' in (o.get('reason') or '') for o in lookup), lookup


# c = sqrt(2) doubled 5 times has 7 distinct nodes; the entry point measures value_size on that graph, the compiler's
# reader on the tree. Following the refusal's advice must reach a compile in a few steps.

def test_following_the_value_size_advice_compiles(tmp_path):
    p = program(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef p(c: marble.Number):\n'
                          '    return [[c * (i == j) for j in range(2)] for i in range(2)]\n').p
    c = marble.sqrt(2)
    for _ in range(5):
        c = c + c
    limit = 64
    for _ in range(3):
        try:
            result = p.compile(c=c, value_size=limit)
            break
        except MarbleError as err:
            asked = re.search(r'value_size to at least (\d+)', err.message)
            assert asked, err.message
            limit = int(asked.group(1))
    else:
        pytest.fail(f'still refused after following the advice three times (value_size = {limit})')
    assert result.alpha == 32 * marble.sqrt(2)


# 1 + root_of_unity(i, 2) is exactly 0 at i = 1 (e^(i pi) = -1): the program reaches 1/0 = 0 there, as its Size and
# closed spellings do (both refused "reaches the convention").

def test_an_exactly_zero_operand_at_an_index_point_is_witnessed(tmp_path):
    p = program(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef p():\n'
                          '    return [[(i == j) / (1 + marble.root_of_unity(i, 2)) for j in range(3)] for i in range(3)]\n').p
    with pytest.raises(MarbleError, match='reaches the convention'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            p.compile()


# c - 2 and c - sqrt(4) are one value for every c; at c = 2 both are 0, reached by the value given: one verdict
# (today `c - 2` reads "reaches ... with the values given", `c - sqrt(4)` "may reach ... cannot evaluate").
@pytest.mark.parametrize('operand', ['c - 2', 'c - sqrt(4)', 'c + phase(1, 2) - 1'])
def test_a_const_site_has_one_verdict_in_every_spelling(tmp_path, capsys, monkeypatch, operand):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'p.mb').write_text(f'const c\n[| [i == j] / ({operand}) | i, j : Range 2 |]\n')
    cli_main(['compile', 'p.mb', '-c', 'c=2', '-o', str(tmp_path / 'out')])
    err = capsys.readouterr().err
    assert 'reaches the convention' in err and 'with the values given' in err, err


def test_a_shared_matrix_keeps_just_the_row_the_circuit_reads(tmp_path):
    from marble_quantum.syntax import ast

    module = load(tmp_path, """
        import marble_quantum as marble
        row = [1, 2, 3, 4]
        rows = [row] * 4

        @marble.program
        def shared():
            return [[rows[i][j] for j in range(4)] for i in range(4)]

        @marble.program
        def repeated():
            return [[row[j] for j in range(4)] for i in range(4)]
    """)
    _, translated = module.shared._translation()
    tables = [d for d in translated.decls if isinstance(d, ast.TableDecl)]
    assert [len(d.entries) for d in tables] == [len(module.row)]
    assert entries(module.shared.matrix()) == module.rows
    shared, repeated = module.shared.compile(), module.repeated.compile()
    assert shared.alpha == repeated.alpha
    assert shared.circuit().qasm() == repeated.circuit().qasm()


@pytest.mark.parametrize('depth', [4, 9, 16])
def test_doubling_one_module_row_keeps_one_table_entry(tmp_path, depth):
    from marble_quantum.syntax import ast

    p = load(tmp_path, f'import marble_quantum as marble\nt = [7]\nfor _ in range({depth}):\n    t = [t, '
                       't]\n\n@marble.program\n'
                       'def p():\n    return t' + '[1]' * depth + '[0]\n').p
    _, translated = p._translation()
    assert sum(len(d.entries) for d in translated.decls if isinstance(d, ast.TableDecl)) == 1
    assert entries(p.matrix()) == [[7]]
    assert p.compile().alpha == 7


def test_a_module_table_with_several_shared_rows_keeps_each_value(tmp_path):
    from marble_quantum.syntax import ast

    module = load(tmp_path, """
        import marble_quantum as marble
        a, b = [1, -2], [3, 4]
        rows = [a, b, a, b]

        @marble.program
        def p():
            return [[rows[i][j] for j in range(2)] for i in range(4)]
    """)
    assert entries(module.p.matrix()) == module.rows
    _, translated = module.p._translation()
    tables = [d for d in translated.decls if isinstance(d, ast.TableDecl)]
    assert len(tables) == 2
    assert len(tables[-1].entries) - len(module.a) == len(module.a) + len(module.b)


def test_a_module_table_cannot_read_itself(tmp_path):
    module = load(tmp_path, """
        import marble_quantum as marble
        rows = []
        rows.append(rows)

        @marble.program
        def p():
            return rows[0][0]
    """)
    with pytest.raises(MarbleError, match='more than one depth'):
        # Keep the test finite even when a reader visits the same list again at every depth.
        steps(module.p.matrix, cap=60_000)
