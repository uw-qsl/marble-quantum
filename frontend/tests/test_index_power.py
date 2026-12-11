"""An Index power is total. Where a position needs an Index, a power of Indices is one, with no proof that its exponent is
natural; at a negative exponent it reaches a convention, 0 (its base 1 or -1 keeps its value), as s / 0 = 0 does, and
compile refuses a point a true path reaches. A Value position keeps the fraction."""
import json

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum import semantics  # noqa: F401
from helpers import LINEAR, steps
from marble_quantum._native import compiler
from marble_quantum.cli import main
from marble_quantum.diagnostics import MarbleError
from marble_quantum.semantics.hits import hits_at
from marble_quantum.syntax import core as C
from marble_quantum.syntax import core_mlir


def comp(body, decls='param n >= 1'):
    return f'{decls}\n[| {body} | i, j : Range n |]'


def compile_at(tmp_path, capsys, source, *params):
    path = tmp_path / 'p.mb'
    path.write_text(source + '\n')
    args = ['compile', str(path), '-o', str(tmp_path / 'out')]
    for p in params:
        args += ['-p', p]
    code = main(args)
    err = capsys.readouterr().err
    return code, err


def check_cli(tmp_path, capsys, source):
    path = tmp_path / 'p.mb'
    path.write_text(source + '\n')
    code = main(['check', str(path)])
    return code, capsys.readouterr().err


def matrix(source, **params):
    return np.asarray(marble.evaluate_with_doubles(marble.check_source(source), params, {}).matrix, dtype=complex)


def power_nodes(prog):
    return {type(n).__name__ for n in C.walk(prog.result) if isinstance(n, (C.IPow, C.VPow))}


TABLE = 'param n >= 1\ntable t : Range 2 -> Index = (0, 1)'

TOTAL = [
    '[j == 2^(i - 1)]',
    '[j < 2^(n - 2 - i)]',
    '[j == 2^(n - i - j)]',
    'i div 2^(j - 1)',
    'i mod 3^(j - 1)',
    '(i xor 2^(j - 1)) & 1',
    't[2^(i - 1) mod 2]',
    '[(i, j) == (2^(i - 1), j)]',
    '[j == (sum k : Range n. 2^(n - 1 - k))]',
    '[j == (prod k : Range n. 2^(n - 1 - k))]',
    '[j == (sum k : {k : Range n | k < i}. 2^(i - 1 - k))]',
    '[j == 2^[i > 0]]',
    '[j == 2^(if i < 1 then 1 else 2)]',
    '[j == 2^(n - [i > 0])]',
    '[j == (-2)^(i - 1)]',
    '[j == 0^(i - 1)]',
    '[j == i^(j - 1)]',
]


@pytest.mark.parametrize('body', TOTAL)
def test_a_power_of_indices_is_an_index_where_one_is_needed(body):
    marble.check_source(comp(body, TABLE))


@pytest.mark.parametrize('body', ['i div 2^(1/2)', '(i div 2^0.5) & 1', '[j == 2^(i / 2)]', '[j == (1/2)^i]', '[j == 0.5^i]',
                                  '[j == 2^c]'])
def test_a_power_of_a_value_is_still_a_value(body):
    with pytest.raises(MarbleError, match='a Value never becomes') as caught:
        marble.check_source(comp(body, 'param n >= 1\nconst c'))
    assert caught.value.code == 'type'


def test_no_param_bound_is_needed_to_type_a_power():
    marble.check_source('param n\n[| [j == 2^(n - 1)] | i, j : Range 2 |]')
    marble.check_source('param n\n[| i div 2^(n - 1) | i, j : Range 2 |]')


def test_a_programs_order_does_not_decide_its_type():
    """The check's knowledge of the domain must not depend on the order of kron's factors, which decides whether
    2^(n - 1) is an Index."""
    marble.check_source('param n\n[| [i < 2^(n - 1)] | i, j : Qubits n |] kron [| 1 | i, j : Range n |]')
    marble.check_source('param n\n[| 1 | i, j : Range n |] kron [| [i < 2^(n - 1)] | i, j : Qubits n |]')


# ------------------------------------------------------------------- the value

def test_a_negative_exponent_at_a_position_is_the_convention():
    got = matrix('[| [j == 2^(i - 1)] | i, j : Range 3 |]')
    assert got[0, 0] == 1 and got[0, 1] == 0  # i = 0: 2^(-1) reads 0
    assert got[1, 1] == 1 and got[2, 2] == 1  # i = 1: 1, i = 2: 2


@pytest.mark.parametrize('base, row', [('1', [0, 1, 0]), ('(-1)', [0, 0, 0])])
def test_a_unit_base_keeps_its_value(base, row):
    got = matrix(f'[| [j == {base}^(i - 1)] | i, j : Range 3 |]')
    assert got[0].real.tolist() == row


def test_a_zero_base_is_zero():
    assert matrix('[| [j == 0^(i - 1)] | i, j : Range 3 |]')[0].real.tolist() == [1, 0, 0]


@pytest.mark.parametrize('source, at, want', [
    ('[| 2^(i - 1) | i, j : Range 2 |]', (0, 0), 0.5),
    ('[| [i == j] * 2^(i - 1) | i, j : Range 3 |]', (0, 0), 0.5),
    ('[| [i == j] / (2^(-2))^2 | i, j : Range 2 |]', (0, 0), 16),
    ('[| 1 + 2^(i - 1) | i, j : Range 2 |]', (0, 0), 1.5),
])
def test_a_value_position_keeps_the_fraction(source, at, want):
    """The Laplacian's h = 2^(-n) has 1/h^2 as a Value: the convention is only an Index's."""
    assert matrix(source)[at] == want
    assert power_nodes(marble.check_source(source)) == {'VPow'}


def test_a_position_and_a_value_position_of_one_program():
    got = matrix('[| [j == 2^(i - 1)] * 2^(i - 1) | i, j : Range 3 |]')
    assert got[0, 0] == 0.5 and got[1, 1] == 1 and got[2, 2] == 2


@pytest.mark.parametrize('body, want', [
    # bit reversal, its 2^(n - 1 - k) a sum's: the range of k proves nothing at compile, and nothing needs to
    ('[j == (sum k : Range n. bit(i, k) * 2^(n - 1 - k))]', [0, 2, 1, 3]),
    ('[j == (sum k : Range n. ((i div 2^k) mod 2) * 2^(n - 1 - k))]', [0, 2, 1, 3]),
])
def test_bit_reversal_has_its_value(body, want):
    got = matrix(f'param n >= 1\n[| {body} | i, j : Range (2^n) |]', n=2)
    assert [int(np.argmax(np.abs(row))) for row in got] == want


def test_digit_reversal_in_base_3():
    body = '[j == (sum k : Range n. ((i div 3^k) mod 3) * 3^(n - 1 - k))]'
    got = matrix(f'param n >= 1\n[| {body} | i, j : Range (3^n) |]', n=2)
    assert [int(np.argmax(np.abs(row))) for row in got] == [0, 3, 6, 1, 4, 7, 2, 5, 8]


def test_the_evaluator_records_the_convention():
    prog = marble.check_source('[| [j == 2^(i - 1)] | i, j : Range 2 |]')
    hits = hits_at(prog, {})
    assert [count for (_, convention), count in hits.items() if convention == 'negative-index-power'] == [2]
    assert not hits_at(marble.check_source('[| [j == (-1)^(i - 1)] | i, j : Range 2 |]'), {})
    guarded = marble.check_source('[| [i > 0] * [j == 2^(i - 1)] | i, j : Range 2 |]')
    assert not hits_at(guarded, {})


def test_the_integers_of_a_position_are_exact():
    """A bracket is read as an integer at Index type, and an `if` by exact integers: past a double the values stay
    exact."""
    got = matrix('[| [j == ((2^60 + 1) div [i >= 0]) - 2^60] | i, j : Range 3 |]')
    assert got.real.tolist() == [[0, 1, 0]] * 3
    got = matrix('[| [j == (if i > 0 then 2^70 + 1 else 1) - 2^70] | i, j : Range 3 |]')
    assert got[1].real.tolist() == [0, 1, 0] and got[0].real.tolist() == [0, 0, 0]


# ------------------------------------------------------------------- the check, and what it suggests

def test_compile_refuses_a_reached_negative_exponent_and_suggests_a_guard(tmp_path, capsys):
    code, err = compile_at(tmp_path, capsys, comp('[j == 2^(i - 1)]'), 'n=3')
    assert code != 0
    assert 'error[power]' in err and 'i = 0' in err and 'i - 1 >= 0' in err
    assert 'guard it' in err and '[i - 1 >= 0]' in err


@pytest.mark.parametrize('body', [
    '[i > 0] * [j == 2^(i - 1)]',
    '[j == 2^(i - 1)] * [i > 0]',
    'if i > 0 then [j == 2^(i - 1)] else 0',
    '[i >= 1] * (i div 2^(i - 1))',
])
def test_a_guard_keeps_it_from_being_reached(tmp_path, capsys, body):
    code, err = compile_at(tmp_path, capsys, comp(body), 'n=3')
    assert code == 0, err


def test_the_domain_decides_a_power_of_a_parameter_at_compile_too(tmp_path, capsys):
    """As 1 / n is refused at every target, since n = 0 reaches s / 0 = 0: the program says what it means for each n."""
    code, err = compile_at(tmp_path, capsys, 'param n\n[| [j == 2^(n - 1)] | i, j : Range 4 |]', 'n=2')
    assert code != 0 and 'param n >= 1' in err
    code, err = compile_at(tmp_path, capsys, 'param n >= 1\n[| [j == 2^(n - 1)] | i, j : Range 4 |]', 'n=2')
    assert code == 0, err


@pytest.mark.parametrize('body, decl, want', [
    ('[j == 2^(n - 1)]', 'param n', 'param n >= 1'),
    ('[j == 2^(n - 3)]', 'param n', 'param n >= 3'),
    ('[j == 2^(n - 3)]', 'param n >= 1', 'param n >= 3'),
    ('i >> (n - 2)', 'param n', 'param n >= 2'),
    ('1 / (n - 2)', 'param n', 'param n >= 3'),
    ('parity(n - 1)', 'param n', 'param n >= 1'),
])
def test_the_error_names_the_bound_that_fixes_the_program(tmp_path, capsys, body, decl, want):
    code, err = check_cli(tmp_path, capsys, f'{decl}\n[| {body} | i, j : Range 4 |]')
    assert code != 0
    assert want in err


def test_no_bound_is_suggested_where_none_fixes_it(tmp_path, capsys):
    code, err = check_cli(tmp_path, capsys, 'param n\n[| [j == 2^(i - 1)] | i, j : Range 4 |]')
    assert code != 0 and 'param n >=' not in err and 'guard it' in err


def test_a_value_where_an_integer_was_meant_suggests_div(tmp_path, capsys):
    with pytest.raises(MarbleError, match='i div 2'):
        marble.check_source(comp('(i / 2) & 1'))


# ------------------------------------------------------------------- a sum's pin

PINNED = [
    '[i == j] * (sum k : Range n. [k == i - 1] * 2^k)',
    '[i == j] * (sum k : Range n. [k == i - 2] * 2^k)',
    '[i == j] * (sum k : Range n. [k == i - 1] * 3^k)',
    '[i == j] * (sum k : Range n. [k == i - 1] * k * 2^k)',
    '[i == j] * (sum k : {k : Range n | k == i - 1}. 2^k)',
    '[i == j] * (sum k : Range n. [k == i + 1] * (i div 2^(n - 1 - k)))',
    '[i == j] * (sum k : {k : Range n | i div 2^(n - 1 - k) >= 0}. [k == i + 1])',
    '[j == (sum k : Range n. [k == i - 1] * 2^k)]',
]


@pytest.mark.parametrize('body', PINNED)
def test_a_sum_that_pins_an_exponent_compiles(tmp_path, capsys, body):
    """A pin moves k past its range only under the false guard it leaves, where the power's value is read and multiplied
    by 0. The value at each point is the source's."""
    code, err = compile_at(tmp_path, capsys, comp(body), 'n=4')
    assert code == 0, err
    assert (tmp_path / 'out' / 'report.json').exists()


def test_a_pinned_power_is_polylog(tmp_path, capsys):
    code, err = compile_at(tmp_path, capsys, comp('[i == j] * (sum k : Range n. [k == i - 1] * 2^k)'), 'n=8')
    assert code == 0, err
    report = json.loads((tmp_path / 'out' / 'report.json').read_text())
    assert report['frontier'][0]['efficient'], report['frontier'][0]['realization']


# ------------------------------------------------------------------- tuples and table entries

def test_a_tuple_holds_an_integer_by_its_form():
    marble.check_source('table t : Range 2 * Range 2 -> Index = (1, 2, 3, 4)\n[| t[i mod 2, [i > 0]] | i, j : Range 2 |]')
    got = matrix('[| [(i, j) == (j, [i > 0])] | i, j : Range 2 |]')
    assert got[0, 0] == 1 and got[1, 1] == 1 and got[0, 1] == 0


def test_a_table_entry_is_an_integer_by_its_form():
    got = matrix('param n >= 1\ntable t : Range 2 -> Index = (1 + [1 > 0], 2^(n - 1))\n[| t[i] * [i == j] | i, j : Range 2 |]', n=2)
    assert got[0, 0] == 2 and got[1, 1] == 2


def test_a_table_entry_cannot_branch_on_a_parameter():
    with pytest.raises(MarbleError, match='where the table is read'):
        marble.check_source('param n >= 1\ntable t : Range 2 -> Index = (1 + [n > 1], 2)\n[| t[i] | i, j : Range 2 |]')


def test_a_table_entrys_power_of_a_parameter_needs_its_bound(tmp_path, capsys):
    source = 'param n\ntable t : Range 2 -> Index = (2^(n - 1), 1)\n[| t[i] | i, j : Range 2 |]'
    code, err = check_cli(tmp_path, capsys, source)
    assert code != 0 and 'param n >= 1' in err, err


def test_a_shared_definition_is_read_once():
    """A shared definition is read once: 22 doublings cost one walk at a position, and none at a Value."""
    defs = 'def d0(x) = x + 1\n' + ''.join(f'def d{k}(x) = d{k - 1}(x) + d{k - 1}(x)\n' for k in range(1, 40))
    marble.check_source(f'{defs}[| [j == d39(i) / 1 * 0 + 2] | i, j : Range 2 |]'.replace(' / 1 * 0', ''))
    marble.check_source(f'{defs}[| [j == 2^d39(i)] | i, j : Range 2 |]')


# ------------------------------------------------------------------- sizes

@pytest.mark.parametrize('size, want', [('0^n + 1', {0: 2, 1: 1, 3: 1}), ('0^(n - 1) + 2', {1: 3, 2: 2}),
                                        ('1^n + 1', {0: 2, 5: 2})])
def test_a_size_takes_any_natural_base(size, want):
    prog = marble.check_source(f'param n\n[| 1 | i, j : Range ({size}) |]')
    for value, rows in want.items():
        assert marble.evaluate_with_doubles(prog, {'n': value}, {}).matrix.shape == (rows, rows)


def test_a_size_with_no_values_is_still_refused():
    with pytest.raises(MarbleError, match='at least 1'):
        marble.check_source('[| 1 | i, j : Range (0^3) |]')


# ------------------------------------------------------------------- what the compiler and the checker must agree on
# An Index by the checker's reading must be an Index by the compiler's too: these would compile to a fraction, with no
# site and no error, where eval reads the convention.

UNREACHED_OPERANDS = [
    '[j == 2^([i > 0] - 1)]',
    'i div 2^([j > 0] - 1)',
    '[j == 2^(-[i > 0])]',
    '[j == ([i >= 0] + 1)^(i - 1)]',
    '[j == 2^(if i > 0 then 0 else (-1))]',
    '[j == 2^(sum k : Range 2. [k == 0] * (i - 1))]',
    '[j < 2^([i > 0] - 1)]',
    '[(j, i) == (2^([i > 0] - 1), i)]',
]


@pytest.mark.parametrize('body', UNREACHED_OPERANDS)
def test_a_negative_exponent_read_through_a_bracket_is_refused_too(tmp_path, capsys, body):
    code, err = compile_at(tmp_path, capsys, f'[| {body} | i, j : Range 4 |]')
    assert code != 0 and 'error[power]' in err, err


def test_a_bracket_exponent_that_stays_natural_compiles(tmp_path, capsys):
    code, err = compile_at(tmp_path, capsys, '[| [j == 2^[i > 0]] | i, j : Range 3 |]')
    assert code == 0, err


@pytest.mark.parametrize('source', [
    'param n >= 1\ntable t : Range 2 -> Index = (1 + [1 > 0], 2^(n - 1))\n[| t[i] | i, j : Range 2 |]',
    'table t : Range 2 -> Index = ([1 > 0], if 1 > 0 then 1 else 2)\n[| t[i] | i, j : Range 2 |]',
    'table t : Range 2 * Range 2 -> Index = (1, 2, 3, 4)\n[| t[i mod 2, [i > 0]] | i, j : Range 2 |]',
    '[| [(i, j) == (j, [i > 0])] | i, j : Range 2 |]',
])
def test_an_integer_by_its_form_in_a_table_or_a_tuple_reaches_the_compiler(tmp_path, capsys, source):
    code, err = check_cli(tmp_path, capsys, source)
    assert code == 0, err
    code, err = compile_at(tmp_path, capsys, source, *(['n=2'] if 'param' in source else []))
    assert code == 0, err


@pytest.mark.parametrize('body', [
    '[i >= 1 and j == 2^(i - 1)]',
    '[j == 2^(i - 1) and i >= 1]',
    '[i < 1 or j == 2^(i - 1)]',
    '[not (i < 1) and j == 2^(i - 1)]',
    'if i >= 1 and j == 2^(i - 1) then 1 else 0',
    '(sum k : {k : Range 3 | k >= 1 and k < 2^(k - 1)}. 1) * [i == j]',
    '[i >= 1 and j == 6 div i]',
    '[i < 1 or j == 6 div i]',
])
def test_a_connective_guards_its_other_operand(tmp_path, capsys, body):
    code, err = compile_at(tmp_path, capsys, comp(body), 'n=3')
    assert code == 0, err


@pytest.mark.parametrize('body', ['[i >= 1 or j == 2^(i - 1)]', '[i < 1 and j == 2^(i - 1)]'])
def test_a_connective_that_does_not_guard_is_still_refused(tmp_path, capsys, body):
    code, err = compile_at(tmp_path, capsys, comp(body), 'n=3')
    assert code != 0 and 'error[power]' in err


@pytest.mark.parametrize('source', [
    'sum t : Range 2. [t >= 1] * [| [j == 2^(t - 1)] | i, j : Range 3 |]',
    'dsum t : {t : Range 3 | t >= 1}. [| [j == 2^(t - 1)] | i, j : Range 3 |]',
    'sum t : Range 2. [t >= 1] * ([| [j == 2^(t - 1)] | i, j : Range 3 |] @ [| [i == j] | i, j : Range 3 |])',
])
def test_a_scale_guards_the_comprehension_under_it(tmp_path, capsys, source):
    code, err = compile_at(tmp_path, capsys, source)
    assert code == 0, err


def test_a_scale_that_does_not_cover_every_use_does_not_guard(tmp_path, capsys):
    source = 'sum t : Range 2. [t >= 1] * [| [j == 2^(t - 1)] | i, j : Range 3 |] + [| [j == 2^(t - 1)] | i, j : Range 3 |]'
    code, err = compile_at(tmp_path, capsys, source)
    assert code != 0 and 'error[power]' in err


@pytest.mark.parametrize('body', ['[i >= 1] * (i div 2^(i - 1))', '[i >= 1] * (i mod 2^(i - 1))',
                                  '[n >= 2] * (i div 2^(n - 2))', 'i div 2^i'])
def test_a_proved_power_of_a_nonzero_base_is_no_zero_divisor(tmp_path, capsys, body):
    path = tmp_path / 'p.mb'
    path.write_text(comp(body) + '\n')
    assert main(['check', str(path), '--strict']) == 0, capsys.readouterr().err
    capsys.readouterr()


# ------------------------------------------------------------------- a suggestion must work

def applied(tmp_path, capsys, source):
    return check_cli(tmp_path, capsys, source)


@pytest.mark.parametrize('source', [
    'param n\n[| [n <= 3] * [j == 2^(i - 1)] | i, j : Range 4 |]',
    'param n\n[| [n == 3] * [j == 2^(i - 1)] | i, j : Range 4 |]',
    'param n\nparam m\n[| [j == 2^(m - 3)] * [j == 2^(n - 2)] | i, j : Range 4 |]',
])
def test_a_bound_that_only_empties_a_guard_is_not_suggested(tmp_path, capsys, source):
    code, err = check_cli(tmp_path, capsys, source)
    assert code != 0 and 'rules it out' not in err, err


@pytest.mark.parametrize('body', ['[j == 2^(9223372036854775807 - n)]', '[j == 2^(100000000000000000000 - n)]'])
def test_a_huge_witness_gives_no_suggestion_and_no_stray_error(tmp_path, capsys, body):
    code, err = check_cli(tmp_path, capsys, f'param n\n[| {body} | i, j : Range 4 |]')
    assert code != 0 and 'error[power]' in err and 'natural numbers' not in err and 'error[compiler]' not in err, err


def test_a_retry_past_its_budget_leaves_no_diagnostics(tmp_path, capsys):
    code, err = check_cli(tmp_path, capsys, comp('i div (sum k : Range n. [k == i] * 2^(k - 1))'))
    assert 'cannot read a size' not in err and 'error[compiler]' not in err, err


@pytest.mark.parametrize('body, wrong', [
    ('[j == 2^(-1)]', '[-1 >= 0]'),
    ('[j == 2^(-n)]', '[-n >= 0]'),
    ('[i == j] / 0', '[0 != 0]'),
    ('i div 0', '[0 != 0]'),
    ('log(0)', '[0 != 0]'),
    ('i div 2^(i - 1)', '[2 ^ (i - 1) != 0]'),
    ('[j == 2^(2^(i - 1) - 1)]', '[2 ^ (i - 1) - 1 >= 0]'),
    ('[j == (sum k : Range 2. 2^(k - 1))]', '['),
])
def test_a_guard_that_cannot_work_is_not_suggested(tmp_path, capsys, body, wrong):
    code, err = check_cli(tmp_path, capsys, comp(body))
    assert code != 0 and f'guard it with `{wrong}' not in err, err


def test_a_suggested_bound_works_when_applied(tmp_path, capsys):
    code, err = check_cli(tmp_path, capsys, 'param n\n[| [j == 2^(n - 3)] | i, j : Range 4 |]')
    assert code != 0 and 'param n >= 3' in err
    code, err = check_cli(tmp_path, capsys, 'param n >= 3\n[| [j == 2^(n - 3)] | i, j : Range 4 |]')
    assert code == 0, err


@pytest.mark.parametrize('body', ['[j == 2^(i - 1)]', '[j == 0^(i - 1)]'])
def test_a_suggested_guard_works_when_applied(tmp_path, capsys, body):
    code, err = check_cli(tmp_path, capsys, comp(body))
    assert code != 0 and '[i - 1 >= 0]' in err
    code, err = check_cli(tmp_path, capsys, comp(f'[i - 1 >= 0] * {body}'))
    assert code == 0, err


@pytest.mark.parametrize('body, hint', [
    ('[j == i / 2]', 'multiply both sides by 2'),
    ('[i / 2 == j]', 'multiply both sides by 2'),
    ('(i / 2) div 1', 'i div 2'),
    ('(i / 2) xor 1', 'i div 2'),
    ('parity(i / 2)', 'i div 2'),
])
def test_the_promotion_message_suggests_what_keeps_the_meaning(body, hint):
    with pytest.raises(MarbleError) as caught:
        marble.check_source(comp(body))
    assert hint in str(caught.value), str(caught.value)


@pytest.mark.parametrize('body', ['[j < i / 2]', 'i div (1 / 2)', 't[i / 2]'])
def test_no_rounding_is_suggested_where_it_changes_the_meaning(body):
    with pytest.raises(MarbleError) as caught:
        marble.check_source(comp(body, TABLE))
    assert 'round down' not in str(caught.value), str(caught.value)


# ------------------------------------------------------------------- a size the program gives is that size

def test_a_definitions_size_is_the_size_it_is_given(tmp_path, capsys):
    """F(8) has N = 8 alone, so N = 1 is no point of it."""
    source = 'def F(N) = [| [j == 2^(N - 3)] | i, j : Range N |]\n'
    code, err = check_cli(tmp_path, capsys, source + 'F(8)')
    assert code == 0, err
    code, err = compile_at(tmp_path, capsys, source + 'F(8)')
    assert code == 0, err


def test_a_definitions_size_that_reaches_it_is_refused_with_no_bound_suggested(tmp_path, capsys):
    source = 'def F(N) = [| [j == 2^(N - 3)] | i, j : Range N |]\nF(2)'
    code, err = check_cli(tmp_path, capsys, source)
    assert code != 0 and 'error[power]' in err and 'param N' not in err, err


# ------------------------------------------------------------------- more operands of a power

POWER_OPERANDS = [
    '([i > 0] mod 2) - 1',
    't[[i > 0]] - 1',
    't[if i > 0 then 1 else 0] - 1',
    '((sum k : {k : Range 3 | k < i}. 1) mod 3) - 1',
    '((prod k : {k : Range 3 | k < i}. 2) mod 3) - 2',
    'f([i > 0]) - 1',
    '([i > 0] xor 1) - 1 - i',
    '(([i > 0] + 1) div 2) - 1',
    '((-[i > 0]) mod 2) - 1 - [i > 0]',
]


@pytest.mark.parametrize('exponent', POWER_OPERANDS)
def test_the_compiler_records_every_position_power(exponent):
    """Asks the compiler, not a copy of its rules: every Index power of a position is a `power` site, or it read a number
    power, the fraction, while eval read the convention."""
    from marble_quantum._native import compiler
    from marble_quantum.syntax import core_mlir
    decls = 'table t : Range 2 -> Index = (0, 1)\ndef f(x) = x mod 2\n'
    source = f'{decls}[| [j == 2^({exponent})] | i, j : Range 3 |]'
    report = json.loads(compiler.obligations(core_mlir.program(marble.check_source(source)), {}, False, False, True)[0])
    assert 'power' in {o['code'] for o in report['obligations']}, report


@pytest.mark.parametrize('body', [
    '[j == 2^(([i > 0] mod 2) - 1)]',
    '(i + 4) div (2^(([i > 0] mod 2) - 1))',
    'if 2^(([i > 0] mod 2) - 1) == 0 then 5 else 7',
    '(sum k : {k : Range 3 | k < 2^(([i > 0] mod 2) - 1)}. 1) * [i == j]',
    '[j == 2^(((sum k : {k : Range 3 | k < i}. 1) mod 3) - 1)]',
])
def test_a_reached_power_is_refused_however_its_exponent_is_spelled(tmp_path, capsys, body):
    code, err = compile_at(tmp_path, capsys, f'[| {body} | i, j : Range 3 |]')
    assert code != 0 and 'error[power]' in err, err


@pytest.mark.parametrize('source', [
    'sum t : {t : Range 3 | t >= 1}. [t == 2^(t - 1)] * [| [i == j] | i, j : Range 2 |]',
    'sum t : {t : Range 3 | t >= 1}. (1 / t) * [| [i == j] | i, j : Range 2 |]',
    'dsum t : {t : Range 3 | t >= 1}. (t div 2^(t - 1)) * [| [i == j] | i, j : Range 2 |]',
    'param n >= 1\n[n >= 2] * ((1 / (n - 1)) * [| [i == j] | i, j : Range 2 |])',
])
def test_a_scales_factor_is_guarded_by_the_scales_around_it(tmp_path, capsys, source):
    code, err = check_cli(tmp_path, capsys, source)
    assert code == 0, err


def test_a_target_outside_a_given_size_is_refused(tmp_path):
    from marble_quantum._native import compiler
    from marble_quantum.syntax import core_mlir
    prog = marble.check_source('def F(N) = [| [i == j] / (N - 2) | i, j : Range N |]\nF(8)')
    with pytest.raises(compiler.CompilerError, match='gives'):
        compiler.simulate(core_mlir.program(prog), {'N': ['2']}, {}, False, False)
    compiler.simulate(core_mlir.program(prog), {'N': ['8']}, {}, False, False)


def test_an_entry_of_a_table_with_a_bracket_and_mod_reaches_the_compiler(tmp_path, capsys):
    source = 'table t : Range 2 -> Index = ([1 > 0] mod 2, 1)\n[| t[i] | i, j : Range 2 |]'
    code, err = compile_at(tmp_path, capsys, source)
    assert code == 0, err
    with pytest.raises(MarbleError, match='where the table is read'):
        marble.check_source('param n >= 1\ntable t : Range 2 -> Index = ([n > 1] mod 2, 1)\n[| t[i] | i, j : Range 2 |]')


@pytest.mark.parametrize('source, bad', [
    ('[| (i * j)^(i - j) | i, j : Range 3 |]', 'guard it'),
    ('[| 0^(i - 1) | i, j : Range 3 |]', 'guard it'),
    ('sum i : Range 2. sum t : Range 2. [i >= 1] * [| [i == j] / (i + t) | i, j : Range 3 |]', 'guard it'),
    ('def F(N) = [| [j == 2^(N - 3)] | i, j : Range N |]\nF(2)', 'guard it'),
    ('[| [i == 0] * [j == 2^(i - 1)] | i, j : Range 3 |]', 'guard it'),
    ('[| [i == 0] / i | i, j : Range 3 |]', 'guard it'),
])
def test_a_guard_that_is_not_writable_or_never_holds_is_not_suggested(tmp_path, capsys, source, bad):
    code, err = check_cli(tmp_path, capsys, source)
    assert code != 0 and bad not in err, err


@pytest.mark.parametrize('body', ['[j != i / 2]', '[j == i / 0]', '[j == 1 / i]'])
def test_multiplying_through_is_not_written_out_where_it_changes_the_meaning(body):
    with pytest.raises(MarbleError) as caught:
        marble.check_source(comp(body))
    assert '[2 * j == i]' not in str(caught.value) and '0 * j' not in str(caught.value) and 'i * j' not in str(caught.value)


def test_a_suggestion_reads_whole_names(tmp_path, capsys):
    code, err = check_cli(tmp_path, capsys, 'param n\nparam nn\n[| (1 / n) * (i + 3 - nn) | i, j : Range (3 - nn) |]')
    assert code != 0 and 'param n >= 1' in err, err


@pytest.mark.parametrize('source', [
    'param n >= 1\n' + ''.join(f'def s{k}(M) = s{k - 1}(M) @ s{k - 1}(M)\n' for k in range(1, 23)).replace('s0(M)', 'M')
    + '[n >= 5] * s22([| [i == j] | i, j : Range 2 |])',
    'def b0(x) = x\n' + ''.join(f'def b{k}(x) = b{k - 1}(x) and b{k - 1}(x)\n' for k in range(1, 23))
    + '[| [b22(i == j)] | i, j : Range 2 |]',
], ids=['a zero scale', 'and'])
def test_a_silent_evaluation_reads_a_shared_term_once(source):
    """A guard's value goes through the memos: without them 2^22 evaluations would be made."""
    prog = marble.check_source(source)
    assert marble.evaluate_with_doubles(prog, {'n': 1} if 'param' in source else {}, {}).matrix is not None


# ------------------------------------------------------------------- negative bases

@pytest.mark.parametrize('source', [
    '[| [i == j] * (-1 / pi)^2 | i, j : Range 3 |]',
    '[| [i == j] * log(pi / 4)^2 | i, j : Range 2 |]',
    '[| (1 / (1 - pi))^3 * [i == j] | i, j : Range 2 |]',
    '(-1 / pi)^2 * [| [i == j] | i, j : Range 2 |]',
    '[| [i == j] * log(log(2))^(i + 2) | i, j : Range 2 |]',
    '[| [i == j] * (log(2/3) / pi)^i | i, j : Range 3 |]',
    '[| [i == j] * ((1 - pi) / exp(1))^i | i, j : Range 3 |]',
    '[| [i == j] * (1 / log(2/3))^i | i, j : Range 3 |]',
    '[| [i == j] * ((-sqrt(2)) / pi)^12 | i, j : Range 3 |]',
    '[| [i == j] * (3 / (1 - sqrt(2)))^(i + 1) | i, j : Range 3 |]',
    '[| [i == j] * ((1 - pi) * (1 - im))^(2 * i) * (im * sqrt(pi))^(i + 1) | i, j : Range 3 |]',
])
def test_a_negative_base_that_negation_only_wraps_writes_its_file(tmp_path, capsys, source):
    """neg(1 / pi) is -1 * (1 / pi), whose power split into the power of 1 / pi, negative again: a stack overflow."""
    code, err = compile_at(tmp_path, capsys, source)
    assert code == 0, err
    assert (tmp_path / 'out' / 'program.qasm').exists(), err


def test_a_real_products_power_stays_as_written(tmp_path, capsys):
    """(3 e)^k needs no 3^k as a number: a power of a real product stays as written, so no budget goes on 3^k."""
    code, err = compile_at(tmp_path, capsys, '[| [i == j] * (3 * exp(1))^(30000 * i + 1) | i, j : Range 256 |]')
    assert code == 0, err
    assert (tmp_path / 'out' / 'program.qasm').exists(), err


@pytest.mark.parametrize('source, params', [
    ('param n\ndef A = [| [j == 2^(n - 3)] | i, j : Range 3 |]\n[n >= 3] * A + [n >= 4] * A', ['n=3']),
    ('sum t : Range 3. [t == 1] * [| [i == j] * 2^(t - 1) | i, j : Range 3 |] + [t == 2] * [| [i == j] * 2^(t - 1) | i, j : Range 3 |]', []),
    ('sum t : Range 3. t * [| [j == 2^(t - 1)] | i, j : Range 3 |]', []),
    ('sum t : Range 3. (if t >= 1 then 1 else 0) * [| [j == 2^(t - 1)] | i, j : Range 3 |]', []),
    ('sum t : Range 3. ([t >= 1] / 2) * [| [j == 2^(t - 1)] | i, j : Range 3 |]', []),
])
def test_a_scale_guards_where_it_is_zero(tmp_path, capsys, source, params):
    """Multiplied by 0, the matrix under it decides nothing: the same condition the evaluator's hits read."""
    code, err = compile_at(tmp_path, capsys, source, *params)
    assert code == 0, err


def test_a_matrix_reached_under_one_of_two_scales_is_refused(tmp_path, capsys):
    source = 'param n\ndef A = [| [j == 2^(n - 3)] | i, j : Range 3 |]\n[n >= 1] * A + [n >= 4] * A'
    code, err = compile_at(tmp_path, capsys, source, 'n=1')
    assert code != 0 and 'error[power]' in err, err


@pytest.mark.parametrize('body', ['[j == [i > 0] * 2^(i - 1)]', '[j == [i > 0] * (3 div i)]',
                                  '[j == (sum k : {k : Range 3 | k > 0}. 2^(k - 1))]'])
def test_an_index_products_bracket_guards_in_the_evaluator(body):
    assert not hits_at(marble.check_source(f'[| {body} | i, j : Range 4 |]'), {})


def test_a_shared_and_or_is_read_once(tmp_path):
    lines = ['def f0(x) = [(6 div (x + 1)) > 0 and x < 5] + [(6 div (x + 1)) > 1 or x < 7]']
    lines += [f'def f{k}(x) = [f{k - 1}(x) > 0 and f{k - 1}(x) < 5] + [f{k - 1}(x) > 1 or f{k - 1}(x) < 7]' for k in range(1, 16)]
    prog = marble.check_source('\n'.join(lines) + '\n[| [i == j] * f15(i) | i, j : Range 2 |]')
    assert marble.evaluate_with_doubles(prog, {}, {}).matrix is not None


# ------------------------------------------------------------------- bounds found however far they are

@pytest.mark.parametrize('exponent, least', [
    ('n - 5', 5),
    ('n - 3000000', 3000000),  # far past 2^20, and past any limit a search could fix
    ('n - 2^80', 2 ** 80),
    ('n * n - 1000', 32),
    ('(n - 3) * (n - 5)', None),  # negative at 4 alone: what proves it there is no least bound's business
])
def test_a_bound_is_found_however_far_it_is(tmp_path, capsys, exponent, least):
    """No written number limits how far a root is but the numbers themselves: a search must not stop at a fixed
    bound."""
    code, err = compile_at(tmp_path, capsys, f'param n\n[| [j == 2^({exponent})] | i, j : Range 2 |]', 'n=0')
    assert code != 0 and 'error[power]' in err, err
    if least is not None:
        assert f'`param n >= {least}` rules it out' in err, err


@pytest.mark.parametrize('exponent', ['-n - 1', '-n * n - 2^80', '-2^80'])
def test_no_bound_is_offered_where_none_works(tmp_path, capsys, exponent):
    code, err = compile_at(tmp_path, capsys, f'param n\n[| [j == 2^({exponent})] | i, j : Range 2 |]', 'n=0')
    assert code != 0 and 'error[power]' in err and 'rules it out' not in err, err


@pytest.mark.parametrize('exponent, least', [('n - 1', 1), ('n - 100', 100), ('n - 3000000', 3000000), ('n - 2^80', 2 ** 80),
                                             ('n * n - 1000', 32)])
def test_a_table_entrys_bound_is_found_however_far_it_is(exponent, least):
    """The bound comes from the polynomial, not from walking the values one by one up to a chosen number."""
    source = f'param n\ntable t : Range 2 -> Index = (2^({exponent}), 1)\n[| [j == t[0]] | i, j : Range 2 |]'
    with pytest.raises(MarbleError) as caught:
        marble.check_source(source)
    assert f'`param n >= {least}` gives it' in str(caught.value), caught.value


def test_a_table_entry_with_no_bound_offers_none():
    source = 'param n\ntable t : Range 2 -> Index = (2^(-n - 1), 1)\n[| [j == t[0]] | i, j : Range 2 |]'
    with pytest.raises(MarbleError) as caught:
        marble.check_source(source)
    assert 'gives it' not in str(caught.value), caught.value


def squares(k, base):
    return 'def f0 = ' + base + '\n' + ''.join(f'def f{m} = f{m - 1} * f{m - 1}\n' for m in range(1, k + 1))


def test_a_long_polynomial_exponent_is_decided():
    """Its text is 2^12 copies of n, past 10,000 characters; its polynomial is n^4096."""
    source = 'param n\n' + squares(12, 'n') + 'table t : Range 2 -> Index = (2^f12, 1)\n[| [j == t[0]] | i, j : Range 2 |]'
    assert marble.check_source(source) is not None


def test_a_bound_past_every_number_is_refused_in_its_bits(tmp_path, capsys):
    """2^(2^40) would have 2^40 bits: no number is made, and no advice is given."""
    _, err = compile_at(tmp_path, capsys, 'param n\n[| [j == 2^(n - 2^(2^40))] | i, j : Range 2 |]', 'n=0')
    assert 'rules it out' not in err, err


def test_a_polynomial_past_the_work_budget_is_refused_naming_it():
    """(n - 1)^(2^40) exceeds the work budget when the checker needs its sign."""
    source = 'param n\n' + squares(40, '(n - 1)') + 'table t : Range 3 -> Index = (2^f40, 2^f39, 2^(f40 + 1))\n[| [j == t[0]] | i, j : Range 2 |]'
    with pytest.raises(MarbleError) as caught:
        marble.check_source(source)
    assert caught.value.code == 'too-large'
    assert caught.value.resource == 'compilation_steps' and '--budget compilation_steps=' in caught.value.message


def test_an_unknown_const_scale_still_witnesses(tmp_path, capsys):
    """c * M guarded by c != 0, which the search cannot evaluate without c: a real error read as a warning."""
    source = 'param n\nconst c\nc * [| [j == 2^(n - 3)] | i, j : Range 2 |]\n'
    path = tmp_path / 'p.mb'
    path.write_text(source)
    report = json.loads(compiler.obligations(core_mlir.program(marble.check_file(path)))[0])
    assert {o['state'] for o in report['obligations'] if o['code'] == 'power'} == {'witnessed'}, report


def steps_at(tmp_path, capsys, source, **params):
    code, err = compile_at(tmp_path, capsys, source, *(f'{k}={v}' for k, v in params.items()))
    assert code == 0, err
    return json.loads((tmp_path / 'out' / 'report.json').read_text())['work']['steps']


@pytest.mark.parametrize('name, source, param, values', [
    ('a bracket guards it', 'param N >= 1\n[| [j == [i > 0] * 2^(i - 1)] | i, j : Range N |]', 'N', (2**20, 2**60, 2**100)),
    ('an exponent of n', 'param n >= 1\n[| [j == 2^(n - 1)] | i, j : Range 2 |]', 'n', (20, 60, 100)),
    ('under a path', 'param n\n[n >= 3] * [| [j == 2^(n - 3)] | i, j : Range 2 |]', 'n', (20, 60, 100)),
    ('two scales join', 'param n\ndef A = [| [j == 2^(n - 3)] | i, j : Range 2 |]\n[n >= 3] * A + [n >= 4] * A', 'n', (20, 60, 100)),
    ('a pin', 'param n >= 1\n[| [i == j] * (sum k : Qubits n. [k == i - 1] * 2^k) | i, j : Qubits n |]', 'n', (40, 80, 120)),
    ('a negative base', 'param N >= 1\n[| [i == j] * (-2)^i | i, j : Range N |]', 'N', (2**20, 2**60, 2**100)),
    ('a negative transcendental', 'param N >= 1\n[| [i == j] * (-1 / pi)^i | i, j : Range N |]', 'N', (2**20, 2**60, 2**100)),
    ('a root of unity', 'param N >= 1\n[| [i == j] * (im * 3)^i | i, j : Range N |]', 'N', (2**20, 2**60, 2**100)),
    ('a negative exponent', 'param N >= 1\n[| [i == j] * 2^(-i) | i, j : Range N |]', 'N', (2**20, 2**60, 2**100)),
], ids=lambda x: x if isinstance(x, str) and ' ' in x and '[' not in x else '')
def test_the_new_paths_cost_at_most_polylog(tmp_path, capsys, name, source, param, values):
    """Work grows with the bits of a value at most, never with the value: 2^100 is 5 times the bits of 2^20, and the
    steps stay near that; a walk over the values would be 2^80 times."""
    steps = [steps_at(tmp_path, capsys, source, **{param: v}) for v in values]
    assert steps[2] <= 8 * steps[0], steps


@pytest.mark.parametrize('value', [2**20, 2**60, 2**100])
def test_a_given_size_costs_what_its_parametric_program_does(tmp_path, capsys, value):
    """The given size's report leaves `work` out of the byte comparison: it is held here instead."""
    given = steps_at(tmp_path, capsys, f'def Add(N) = [| i + j | i, j : Range N |]\nAdd({value})\n')
    explicit = steps_at(tmp_path, capsys, 'param N\n[| i + j | i, j : Range N |]\n', N=value)
    assert given <= explicit, (given, explicit)


@pytest.mark.parametrize('value, refused', [('0', False), ('2', True), ('1/2', True)])
def test_a_const_scale_given_its_value_decides(tmp_path, capsys, value, refused):
    """Given, the factor is a number like any other: 0 keeps the matrix under it from being reached."""
    path = tmp_path / 'p.mb'
    path.write_text('param n\nconst c\nc * [| [j == 2^(n - 3)] | i, j : Range 2 |]\n')
    code = main(['compile', str(path), '-o', str(tmp_path / 'out'), '-p', 'n=1', '-c', f'c={value}'])
    err = capsys.readouterr().err
    assert (code != 0) == refused, err


@pytest.mark.parametrize('body, args', [
    ('sum t : Range 3. (c * t) * [| [j == 2^(n - 3)] | i, j : Range 2 |]', ['-c', 'c=2']),
    ('c * [| [j == 2^(n - 3)] | i, j : Range 2 |] + d * [| [j == 2^(n - 3)] | i, j : Range 2 |]', ['-c', 'c=2', '-c', 'd=3']),
    ('def A = [| [j == 2^(n - 3)] | i, j : Range 2 |]\nc * A + d * A', ['-c', 'c=2', '-c', 'd=3']),
    ('def A = [| [j == 2^(n - 3)] | i, j : Range 2 |]\nc * A + d * A', ['-c', 'c=0', '-c', 'd=3']),
])
def test_a_scale_the_program_did_not_bracket_refuses_with_values_as_without(tmp_path, capsys, body, args):
    """That a factor is not 0 is no guard anyone wrote, and without the values not one the analysis has: the same site must
    be one site in both, or a real error reads as one only the data reached."""
    path = tmp_path / 'p.mb'
    names = sorted({a.split('=')[0] for a in args if a != '-c'})
    path.write_text('param n\n' + ''.join(f'const {c}\n' for c in names) + body + '\n')
    code = main(['compile', str(path), '-o', str(tmp_path / 'out'), '-p', 'n=1', *args])
    err = capsys.readouterr().err
    assert code != 0 and 'error[power]' in err and '!= 0' not in err, err


def test_a_scale_by_a_scalar_table_with_no_values_still_witnesses(tmp_path):
    source = 'param n\ntable w : Range 2 -> Value = (1/2, 1/3)\nw[0] * [| [j == 2^(n - 3)] | i, j : Range 2 |]\n'
    report = json.loads(compiler.obligations(core_mlir.program(marble.check_source(source)), {}, False)[0])
    assert {o['state'] for o in report['obligations'] if o['code'] == 'power'} == {'witnessed'}, report


@pytest.mark.parametrize('body, param, least', [
    ('[j == 2^((n div 2) - 2^200)]', 'n', 2 ** 201 + 1),
    ('[j == 2^((n div 2) - 2^60000)]', 'n', 2 ** 60001 + 1),
    ('[j == 2^((n div 1000) - 5)]', 'n', 5999),
    ('[j == 2^((n xor 3) - 9)]', 'n', 12),
    ('[j == 2^(n * n - 2^60000)]', 'n', 2 ** 30000),
    ('[j == 2^(2^n - 100)]', 'n', 7),
    ('[j == 2^(2^n - 2^400)]', 'n', 400),
    ('[j == 2^((n - 1) * (n - 3) * (n - 5))]', 'n', 5),
    ('[j == bit(i, 100)]', 'n', 101),
])
def test_a_bound_is_read_from_the_last_negative_run(tmp_path, capsys, body, param, least):
    """Exact however large: from where the polynomial's sign last changes (marble_math's negative_runs), not by a walk."""
    code, err = compile_at(tmp_path, capsys, f'param n\n[| {body} | i, j : Qubits n |]', 'n=0')
    assert code != 0, err
    if least is not None:
        assert f'`param {param} >= {least}` rules it out' in err, err


def test_the_advice_of_a_table_entry_costs_the_same_however_large_its_number():
    def source(bits):
        return f'param n\ntable t : Range 2 -> Index = (2^(n - 2^{bits}), 1)\n[| [j == t[0]] | i, j : Range 2 |]'
    def asked(bits):
        def run():
            with pytest.raises(MarbleError):
                marble.check_source(source(bits))
        return steps(run)
    assert asked(60000) < LINEAR * asked(100), 'a walk over the bound'
