"""Literal matrices and `.bit_count()` in a `@marble.program`: a literal nested list wrapped in `marble.Matrix(...)` or
returned is a matrix (a table over pairs read as its rows; a flat list a column), named or inline, and takes matrix
arithmetic like any other; inside a loop or a helper its entries may read the variables there. `x.bit_count()` of an
integer expression is the sum of its bits. Each program's matrix is checked against the same program run as Python."""
from fractions import Fraction

import pytest

from python_programs import entries, marble_program, program_of, refusal, translated

Z, X = [[1, 0], [0, -1]], [[0, 1], [1, 0]]


def kron(a, b):
    return [[x * y for x in ra for y in rb] for ra in a for rb in b]


def test_a_literal_nested_list_wrapped_in_matrix_is_a_matrix(tmp_path):
    p = program_of(tmp_path, 'return marble.Matrix([[1, 0], [0, -1]])', '')
    assert translated(p) == marble_program('table table_1 : Range 2 * Range 2 -> Index = (1, 0, 0, -1)\n'
                                           '[| table_1[i, j] | i : Range 2, j : Range 2 |]')
    assert entries(p.matrix()) == Z


def test_a_named_table_wrapped_in_matrix_or_returned_is_a_matrix(tmp_path):
    p = program_of(tmp_path, 'Z = [[1, 0], [0, -1]]\nreturn marble.Matrix(Z)', '')
    assert entries(p.matrix()) == Z
    assert entries(program_of(tmp_path, 'Z = [[1, 0], [0, -1]]\nreturn Z', '').matrix()) == Z
    assert entries(program_of(tmp_path, 'return [[1, 2, 3], [4, 5, 6]]', '').matrix()) == [[1, 2, 3], [4, 5, 6]]
    # the table stays a table: its entries are still read by subscript
    p = program_of(tmp_path, 'Z = [[1, 0], [0, -1]]\nA = marble.Matrix(Z)\n'
                             'return A + marble.Matrix([[Z[i][j] for j in range(2)] for i in range(2)])', '')
    assert entries(p.matrix()) == [[2, 0], [0, -2]]


def test_a_flat_literal_is_a_column_and_one_row_a_row(tmp_path):
    assert entries(program_of(tmp_path, 'return marble.Matrix([0, 1])', '').matrix()) == [[0], [1]]
    assert entries(program_of(tmp_path, 'return [[1, 2]]', '').matrix()) == [[1, 2]]
    assert entries(program_of(tmp_path, 'v = [1/2, 1/3]\nreturn marble.Matrix(v)', '').matrix()) == \
        [[Fraction(1, 2)], [Fraction(1, 3)]]


def test_pauli_strings_of_literal_matrices(tmp_path):
    paulis = 'Z = marble.Matrix([[1, 0], [0, -1]])\nX = marble.Matrix([[0, 1], [1, 0]])\n'
    p = program_of(tmp_path, paulis + 'return marble.kron(Z, Z) + g * marble.kron(X, X) - 2 * marble.kron(X, Z)',
                   'g: marble.Number')
    zz, xx, xz = kron(Z, Z), kron(X, X), kron(X, Z)
    assert entries(p.matrix(g=3)) == [[zz[i][j] + 3 * xx[i][j] - 2 * xz[i][j] for j in range(4)] for i in range(4)]
    result = p.compile(g=3)
    assert result.alpha <= 6 and result.refusal is None   # at most the sum of its terms' weights
    p = program_of(tmp_path, paulis + 'return (X @ Z) @ (X @ Z)', '')
    assert entries(p.matrix()) == [[-1, 0], [0, -1]]
    # shapes are checked as for any matrix: 4 x 4 plus 2 x 2
    assert refusal(lambda: program_of(tmp_path, paulis + 'return marble.kron(Z, Z) + Z', '').matrix()).code == 'type'


def test_a_literal_matrix_inside_a_sum_or_a_helper_reads_the_variables_there(tmp_path):
    p = program_of(tmp_path, 'return sum(marble.Matrix([[1, k], [0, (-1) ** k]]) for k in range(n))')
    assert entries(p.matrix(n=3)) == [[3, 3], [0, 1]]
    p = program_of(tmp_path, '''
        def phase(a):
            return marble.Matrix([[1, 0], [0, a]])
        return marble.kron(phase(2), phase(3))
    ''', '')
    assert entries(p.matrix()) == kron([[1, 0], [0, 2]], [[1, 0], [0, 3]])
    p = program_of(tmp_path, 'return sum(marble.Matrix([k, 1]) for k in range(n))')
    assert entries(p.matrix(n=4)) == [[6], [4]]


def test_a_module_level_list_wrapped_in_matrix_is_a_matrix(tmp_path):
    p = program_of(tmp_path, 'return marble.kron(marble.Matrix(PAULI_Z), marble.Matrix(SHARED))', '',
                   header='PAULI_Z = [[1, 0], [0, -1]]\nROW = [1, 2]\nSHARED = [ROW, ROW]\n')
    assert entries(p.matrix()) == kron(Z, [[1, 2], [1, 2]])


@pytest.mark.parametrize('body, message', [
    ('Z = [[1, 0], [0, -1]]\nreturn marble.kron(Z, Z)', '`Z` is a table, not a number or a matrix: wrap it in '
                                                         '`marble.Matrix(Z)` to use it as a matrix'),
    ('Z = [[1, 0], [0, -1]]\nreturn 2 * Z', 'wrap it in `marble.Matrix(Z)`'),
    ('return marble.Matrix([[1, 0], [0, -1]]) + [[1, 0], [0, 1]]', 'wrap them in `marble.Matrix(...)`'),
    ('return marble.Matrix([[1, 0], [0]])', 'the rows of a nested list have different lengths'),
    ('return marble.Matrix([[[1, 0], [0, 1]], [[1, 0], [0, 1]]])', 'a matrix is a list of rows'),
    ('return marble.Matrix([])', 'at least one entry'),
])
def test_a_literal_that_is_no_matrix_is_refused_saying_what_to_write(tmp_path, body, message):
    assert message in refusal(lambda: program_of(tmp_path, body, '').matrix()).message


# ---------------------------------------------------------------- .bit_count()

def test_bit_count_of_an_integer_expression_is_the_sum_of_its_bits(tmp_path):
    p = program_of(tmp_path, 'N = 2 ** n\nreturn [[(i & j).bit_count() for j in range(N)] for i in range(N)]')
    assert translated(p) == marble_program('param n\ndef N = 2^n\n'
                                           '[| sum k_1 : Range n. bit(i & j, k_1) | i : Range N, j : Range N |]')
    assert entries(p.matrix(n=3)) == [[(i & j).bit_count() for j in range(8)] for i in range(8)]
    p = program_of(tmp_path, 'return [[(i ^ j).bit_count() * i.bit_count() + (i == j).bit_count() '
                             'for j in range(2 ** n)] for i in range(2 ** n)]')
    assert entries(p.matrix(n=3)) == [[(i ^ j).bit_count() * i.bit_count() + (i == j)
                                       for j in range(8)] for i in range(8)]
    p = program_of(tmp_path, 'm = 5\nreturn [(j & 5).bit_count() + (j & m).bit_count() + (j ^ 2).bit_count() '
                             'for j in range(6)]', '')
    assert entries(p.matrix()) == [[2 * (j & 5).bit_count() + (j ^ 2).bit_count()] for j in range(6)]
    # an integer that is always 0 has no bits
    assert entries(program_of(tmp_path, 'return [i.bit_count() for i in range(1)]', '').matrix()) == [[0]]


def test_minus_one_to_a_bit_count_reads_its_parity_whatever_the_integer(tmp_path):
    p = program_of(tmp_path, 'return [[(-1) ** ((i >> 1) + 5 * j).bit_count() for j in range(n)] for i in range(n)]')
    assert translated(p) == marble_program('param n\n[| (-1)^parity((i >> 1) + 5 * j) | i : Range n, j : Range n |]')
    assert entries(p.matrix(n=5)) == [[(-1) ** ((i >> 1) + 5 * j).bit_count() for j in range(5)] for i in range(5)]


def test_the_walsh_hadamard_matrix_written_with_bit_count_compiles(tmp_path):
    p = program_of(tmp_path, 'N = 2 ** n\nreturn [[(-1) ** ((i & j).bit_count()) / marble.sqrt(N) for j in range(N)] '
                             'for i in range(N)]')
    half = [[x * 2 for x in row] for row in entries(p.matrix(n=2))]
    assert half == [[(-1) ** (i & j).bit_count() for j in range(4)] for i in range(4)]
    result = p.compile(n=10)
    assert result.alpha == 1 and result.rotation_count == 0     # the Walsh-Hadamard transform, not a loader


@pytest.mark.parametrize('entry', ['(i - 3).bit_count()', 'n.bit_count()', '(i + shift).bit_count()', 'i.bit_count()',
                                   '(0 - i).bit_count()', '(i << n).bit_count()', '(i // 2).bit_count()'])
def test_bit_count_of_an_integer_of_no_known_width_is_refused_saying_what_to_write(tmp_path, entry):
    err = refusal(lambda: program_of(tmp_path, f'return [{entry} for i in range(n)]',
                                     'n: marble.Size, shift: marble.Integer').matrix(n=4, shift=1))
    assert 'has no number of bits that the program can read off it' in err.message
    assert 'write the sum of its bits, as `sum((x >> k) & 1 for k in range(width))`' in err.message
