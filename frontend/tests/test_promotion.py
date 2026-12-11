"""The promotion rule: an Index is promoted to a Value, and a Value never becomes an Index or a Bool. So the integer
operations, the comparisons and a table's index take Indices, and no data reaches a position. What a program can no
longer write, what it still can, and the two things the rule must not take with it: brackets, and the fraction 2^(-n)."""
import json

import pytest

import marble_quantum as marble
from marble_quantum.cli import main
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core as C


def comp(body, decls='param n >= 1'):
    return f'{decls}\n[| {body} | i, j : Range n |]'


def refused(source):
    with pytest.raises(MarbleError) as caught:
        marble.check_source(source)
    assert caught.value.code == 'type'
    return str(caught.value)


CONST = 'param n >= 1\nconst c'
WEIGHT = 'param n >= 1\ntable w : Range 2 -> Value = (1/4, 1/2)'
INDEX = 'param n >= 1\ntable t : Range 2 -> Index = (0, 1)'

VALUE_OPERANDS = [
    # integer operations
    ('(i / 2) div 1', None),
    ('i div (1 / 2)', None),
    ('(i / 2) mod 1', None),
    ('(i / 2) xor 1', None),
    ('(i / 2) & 1', None),
    ('(i / 2) >> 1', None),
    ('1 << (i / 2)', None),
    ('parity(i / 2)', None),
    ('bit(j, n / 2)', None),
    ('(3/2 + 7*im) div 1', None),
    ('sqrt(i) div 1', None),
    ('c div 1', CONST),
    ('w[i mod 2] div 1', WEIGHT),
    # comparisons
    ('[i < 1/2]', None),
    ('[i <= 1/2]', None),
    ('[1/2 > i]', None),
    ('[i >= 1/2]', None),
    ('[i == 1/2]', None),
    ('[i != 1/2]', None),
    ('[im < 1]', None),
    ('[sqrt(i - 2) < 1]', None),
    ('[i < c]', CONST),
    ('[i == c]', CONST),
    ('[w[i mod 2] < 1]', WEIGHT),
    ('if c < 1 then 1 else 2', CONST),
    # a power of a Value is a Value
    ('i div 2^(1/2)', None),
    ('(i div 2^0.5) & 1', None),
    ('[i xor j == 1/2]', None),
    ('[i xor j == n / 2]', None),
    # a table's index
    ('w[i / 2]', WEIGHT),
    ('t[i / 2]', INDEX),
    ('t[c]', 'param n >= 1\nconst c\ntable t : Range 2 -> Index = (0, 1)'),
]


@pytest.mark.parametrize('body, decls', VALUE_OPERANDS, ids=[b for b, _ in VALUE_OPERANDS])
def test_a_value_is_no_operand_of_an_integer_operation_or_a_comparison(body, decls):
    assert 'Value' in refused(comp(body, decls or 'param n >= 1'))


def test_the_message_says_the_rule():
    assert 'a Value never becomes an Index or a Bool' in refused(comp('[i < 1/2]'))


def test_a_value_table_entry_is_no_index_entry():
    assert 'Value' in refused('table t : Range 2 -> Index = ((7/2) div 1, 2)\n[| t[i] | i, j : Range 2 |]')


STILL_INDICES = [
    '[i == j]',
    '[i != j]',
    '[i < j]',
    '[i <= j]',
    '[i > j]',
    '[i >= j]',
    '[i == j + 1]',
    '[j == (i + 1) mod n]',
    '[j == 1 << (n - 1 - i)]',
    '[i < 2^(n - 1)]',
    '[i == j] * [i < 3]',
    'i div 2',
    'i mod 2',
    'i xor j',
    'i & j',
    'i >> 1',
    'i << 1',
    'parity(i)',
    'bit(i, 1)',
    '(sum k : Range 3. k) div 2',
    '[(i, j) == (j, i)]',
    'if i < j then 1/2 else 1/4',
    't[i mod 2]',
    '[t[i mod 2] == j]',
    't[i mod 2] div 2',
]


@pytest.mark.parametrize('body', STILL_INDICES)
def test_indices_keep_every_operation(body):
    marble.check_source(comp(body, INDEX))


VALUES_STAY = [
    '2^(-n)',
    '1 / 2^(-n)^2',
    '[i == j] * 2^(-n)',
    '2^(i - 1)',
    '(1/2)^i',
    '0.5^i',
    'i^(1/2)',
    'sqrt(i)',
    'exp(i)',
    'log(i + 1)',
    'phase(i * j, n)',
    'phase(i / 2, 3)',
    'conj(im)',
    '(i + j) / 2',
    'i + 0.5',
    '[i == j] * (0.5 - 1.5*im)',
    'w[i mod 2] * [i == j]',
]


@pytest.mark.parametrize('body', VALUES_STAY)
def test_values_keep_every_value_operation(body):
    marble.check_source(comp(body, WEIGHT))


POWERS = [
    '[j == 2^(n - 1 - i)]',
    '[j < 2^(n - 1 - i)]',
    'i div 2^(n - 1 - j)',
    '(i >> (n - 1 - j)) & 1',
    't[2^(n - 1 - i) mod 2]',
    '[j == (i + 1)^(n - 1 - i)]',
    '[j == 2^((n - 1 - i) * (n - 1 - j))]',
]


@pytest.mark.parametrize('body', POWERS)
def test_a_power_of_indices_at_a_position_is_an_integer(body):
    marble.check_source(comp(body, INDEX))


# An integer by its form, with no datum in it, is an Index where a position needs one: [b] is 0 or 1, and b reads Indices.
INDEX_BY_FORM = [
    '[j == i + [i > 0]]',
    '[j == (if i < 1 then i else i - 1)]',
    't[if i < 1 then 0 else 1]',
    '[j == (sum k : Range n. [k < i])]',
    '[j == (sum k : {k : Range n | k < i}. 2^k)]',
    '(sum k : {k : Range n | k != i}. k) div 2',
    '[j == 1 + 2^(n - 1 - i)]',
    '[j == -(2^(n - 1 - i))]',
    '[j == (sum k : Range n. 1 << (n - 1 - k))]',
]


@pytest.mark.parametrize('body', INDEX_BY_FORM)
def test_an_integer_by_its_form_is_an_index_where_one_is_needed(body):
    marble.check_source(comp(body, INDEX))


NO_INTEGER_BY_FORM = [
    ('[j == (if i < 1 then 1/2 else 1)]', None),
    ('[j == 1 + 1/2]', None),
    ('[j == c + 1]', CONST),
    ('[j == w[i mod 2]]', WEIGHT),
    ('[j == [i > 0] / 2]', None),
    ('[j == sqrt(i)]', None),
    ('[j == (sum k : Range n. k / 2)]', None),
]


@pytest.mark.parametrize('body, decls', NO_INTEGER_BY_FORM, ids=[b for b, _ in NO_INTEGER_BY_FORM])
def test_what_is_no_integer_by_its_form_stays_a_value(body, decls):
    assert 'Value' in refused(comp(body, decls or 'param n >= 1'))


def test_a_bracket_in_a_position_has_its_value():
    prog = marble.check_source('param n >= 1\n[| [j == i + [i > 0]] | i, j : Range n |]')
    got = marble.evaluate_with_doubles(prog, {'n': 3}, {}).matrix
    assert got[0, 0] == 1 and got[1, 2] == 1 and got[1, 1] == 0


def power_nodes(prog):
    return {type(n).__name__ for n in C.walk(prog.result) if isinstance(n, (C.IPow, C.VPow))}


@pytest.mark.parametrize('body', ['[i == j] * 2^(n - 1 - i)', '[i == j] * (1 + 2^(n - 1 - i))',
                                  '([i == j + 1] + [j == i + 1]) * 3^(n - 1 - i)'])
def test_a_power_in_a_value_position_stays_the_numbers_and_polylog(tmp_path, capsys, body):
    """A range proves the exponent natural, but nothing here needs an Index: this is the bit product's power."""
    source = tmp_path / 'p.mb'
    source.write_text(comp(body) + '\n')
    assert power_nodes(marble.check_file(str(source))) == {'VPow'}
    assert main(['compile', str(source), '-p', 'n=8', '-o', str(tmp_path / 'out')]) == 0
    report = json.loads((tmp_path / 'out' / 'report.json').read_text())
    assert report['frontier'][0]['efficient'], report['frontier'][0]['realization']
    capsys.readouterr()


def test_a_sum_that_pins_a_natural_exponent_compiles(tmp_path, capsys):
    """k := i + 1 makes the exponent n - 2 - i, negative at i = n - 1: only a number power can be pinned there."""
    source = tmp_path / 'p.mb'
    source.write_text(comp('[i == j] * (sum k : Range n. [k == i + 1] * 2^(n - 1 - k))') + '\n')
    assert main(['compile', str(source), '-p', 'n=4', '-o', str(tmp_path / 'out')]) == 0
    capsys.readouterr()


def test_a_projection_of_a_tuple_at_a_value_position_keeps_the_fraction():
    prog = marble.check_source(comp('2^((i - 5, 0).1)'))
    assert power_nodes(prog) == {'VPow'}
    assert complex(marble.evaluate_with_doubles(prog, {'n': 1}, {}).matrix[0, 0]) == 2 ** -5
    marble.check_source(comp('[j == 2^((i - 5, 0).1)]'))
    marble.check_source(comp('[j == 2^((i, 0).1)]'))


def test_a_variables_component_is_natural():
    marble.check_source('[| [j.1 == 2^i.2] | i, j : Range 2 * Range 2 |]')


def test_a_natural_exponent_under_a_binder_has_its_value():
    prog = marble.check_source('param n >= 1\n[| [j == 2^(n - 1 - i)] | i, j : Range n |]')
    got = marble.evaluate_with_doubles(prog, {'n': 3}, {}).matrix
    assert got[0, 2] == 0 and got[1, 2] == 1 and got[2, 1] == 1  # 2^2 = 4 is no column: row 0 is 0


def test_a_natural_exponent_compiles(tmp_path, capsys):
    source = tmp_path / 'p.mb'
    source.write_text('param n >= 1\n[| [j == 2^(n - 1 - i)] | i, j : Range n |]\n')
    assert main(['compile', str(source), '-p', 'n=8', '-o', str(tmp_path / 'out')]) == 0
    assert (tmp_path / 'out' / 'report.json').exists()
    capsys.readouterr()


def test_an_integer_sum_over_a_subset_has_its_value():
    prog = marble.check_source(comp('[j == (sum k : {k : Range n | k < i}. 2^k)]'))
    got = marble.evaluate_with_doubles(prog, {'n': 4}, {}).matrix  # i = 2: 1 + 2 = 3; i = 0: the empty sum, 0
    assert got[0, 0] == 1 and got[2, 3] == 1 and got[2, 2] == 0
    prog = marble.check_source(comp('[j == (prod k : {k : Range n | k < i}. 2)]'))
    got = marble.evaluate_with_doubles(prog, {'n': 3}, {}).matrix  # i = 1: 2; i = 0: the empty product, 1
    assert got[0, 1] == 1 and got[1, 2] == 1


def test_a_negative_power_is_still_a_fraction():
    """The Laplacian's h = 2^(-n), whose 1/h^2 was once 1/0 = 0. The rule must not bring that back."""
    prog = marble.check_source('param n >= 1\n[| [i == j] / (2^(-n))^2 | i, j : Range 2 |]')
    assert complex(marble.evaluate_with_doubles(prog, {'n': 2}, {}).matrix[0, 0]) == 16
