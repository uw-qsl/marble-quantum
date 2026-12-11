"""On two conditions, Python's `&`, `|` and `^` are its `and`, `or` and `!=`: a bool `&` a bool is a bool, their logical
and. So a program that writes them translates to the same MARBLE program as one that writes `and`, `or` and `!=`, as an
entry and as a condition (under `not`, as a choice's test), never to integer bit arithmetic on the conditions'
brackets, which the compiler can only build by the per-value loader. On integers, and on a condition beside an integer,
they stay bit operations."""
import itertools

import pytest

from python_programs import marble_program, program_of, translated

COMPARISONS = ['i == j', 'i == j + 1', 'j > 0', 'i < j', 'i != 2 * j', '(i ^ j) == 1']
OPERATORS = [('&', 'and'), ('|', 'or'), ('^', '!=')]
# where a condition is written: an entry, a negated entry, a choice's test, and the operator's result in a second one
SHAPES = ['{c}', 'not ({c})', '1 if {c} else 2', '({c}) and i > 1']


def entries(tmp_path, entry):
    return program_of(tmp_path, f'return [[{entry} for j in range(2 ** n)] for i in range(2 ** n)]')


@pytest.mark.parametrize('bit, logical', OPERATORS, ids=[bit for bit, _ in OPERATORS])
@pytest.mark.parametrize('a, b', list(itertools.combinations(COMPARISONS, 2)))
def test_a_bit_operator_on_two_conditions_is_the_logical_one(tmp_path, a, b, bit, logical):
    for shape in SHAPES:
        written = entries(tmp_path, shape.format(c=f'({a}) {bit} ({b})'))
        meant = entries(tmp_path, shape.format(c=f'({a}) {logical} ({b})'))
        assert translated(written) == translated(meant), shape


@pytest.mark.parametrize('bit, logical', OPERATORS, ids=[bit for bit, _ in OPERATORS])
def test_a_chain_of_bit_operators_on_conditions_is_one_condition(tmp_path, bit, logical):
    written = entries(tmp_path, f'(i == j) {bit} (j > 0) {bit} (i < 3)')
    meant = entries(tmp_path, f'((i == j) {logical} (j > 0)) {logical} (i < 3)')
    assert translated(written) == translated(meant)


@pytest.mark.parametrize('entry, mb', [
    ('(i == j) & 1', '[i == j] & 1'),
    ('(i == j) ^ j', '[i == j] xor j'),
    ('i & j', 'i & j'),
    ('i ^ j', 'i xor j'),
])
def test_on_integers_they_stay_bit_operations(tmp_path, entry, mb):
    assert translated(entries(tmp_path, entry)) == marble_program(f'param n\n[| {mb} | i, j : Qubits n |]')


def test_a_band_written_with_ampersand_compiles_as_written_with_and(tmp_path):
    """The witness: `&` on two comparisons fell back to the per-value loader, with no circuit at 2^100 rows."""
    written = entries(tmp_path, '(i == j + 1) & (j > 0)').compile(n=100)
    meant = entries(tmp_path, '(i == j + 1) and (j > 0)').compile(n=100)
    assert repr(written) == repr(meant) and written.refusal is None
