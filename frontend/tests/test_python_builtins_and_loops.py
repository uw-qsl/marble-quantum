"""Python a first-time user writes in a `@marble.program`, with Python's meaning: `abs`, `min`, `max`, `|`, `len`,
`sum` and `math.prod` of a literal list, chained comparisons, `range(a, b)`, a filter in a sum or a product, and a
named tuple of numbers read at a loop variable. Each program's matrix is the same function's run as plain Python."""
import math
from fractions import Fraction

import pytest

from python_programs import entries, marble_program, program_of, refusal, translated


def same_as_python(tmp_path, body, plain, sizes=(1, 2, 5), signature='n: marble.Size'):
    p = program_of(tmp_path, body, signature)
    for n in sizes:
        got = entries(p.matrix(n=n))
        want = plain(n)
        assert got == [row if isinstance(row, list) else [row] for row in want], n
    return p


def test_abs_min_and_max_of_integers_are_conditionals(tmp_path):
    p = same_as_python(tmp_path, 'return [[max(min(i, j), -abs(i - j)) + min(i, j, 2) * abs(j - 3) for j in range(n)] '
                                 'for i in range(n)]',
                       lambda n: [[max(min(i, j), -abs(i - j)) + min(i, j, 2) * abs(j - 3) for j in range(n)]
                                  for i in range(n)])
    assert translated(program_of(tmp_path, 'return [abs(i - 2) + max(i, 1) + min(i, 1) for i in range(n)]')) == \
        marble_program('param n\n[| (if i - 2 < 0 then -(i - 2) else i - 2) + (if i >= 1 then i else 1) + '
                       '(if i <= 1 then i else 1) | i : Range n |]')
    # an integer still: it is a position
    same_as_python(tmp_path, 'return [[(j == abs(i - 2)) * 1 for j in range(n)] for i in range(n)]',
                   lambda n: [[(j == abs(i - 2)) * 1 for j in range(n)] for i in range(n)])
    assert p.compile(n=4).alpha is not None


def test_abs_of_a_number_is_its_modulus(tmp_path):
    p = program_of(tmp_path, 'return [abs(c * (i - 1)) + abs(3 + 4j) for i in range(3)]', 'c: marble.Number')
    assert [row[0] == want for row, want in zip(p.matrix(c=Fraction(-1, 2)), (Fraction(11, 2), 5, Fraction(11, 2)))] \
        == [True, True, True]


def test_or_of_integers(tmp_path):
    same_as_python(tmp_path, 'return [[(i | j) + (i | 4) for j in range(n)] for i in range(n)]',
                   lambda n: [[(i | j) + (i | 4) for j in range(n)] for i in range(n)])
    assert translated(program_of(tmp_path, 'return [i | 4 for i in range(n)]')) == \
        marble_program('param n\n[| i + 4 - (i & 4) | i : Range n |]')


def test_sum_and_prod_of_a_literal_list(tmp_path):
    same_as_python(tmp_path, 'return [math.prod([i, i + 1, 2]) + sum([i, 1]) + sum((i, 2), 10) + math.prod([i]) '
                             'for i in range(n)]',
                   lambda n: [math.prod([i, i + 1, 2]) + sum([i, 1]) + sum((i, 2), 10) + math.prod([i])
                              for i in range(n)])
    p = program_of(tmp_path, 'A = marble.Matrix([[1, 0], [0, -1]])\nreturn sum([A, 2 * A])', '')
    assert entries(p.matrix()) == [[3, 0], [0, -3]]
    assert 'has nothing to add' in refusal(lambda: program_of(tmp_path, 'return [sum([]) for i in range(2)]',
                                                               '').matrix()).message


def test_chained_comparisons(tmp_path):
    same_as_python(tmp_path, 'return [[(0 <= i < j < n) + 2 * (i == j != 3) + 4 * (j < i <= 2) for j in range(n)] '
                             'for i in range(n)]',
                   lambda n: [[(0 <= i < j < n) + 2 * (i == j != 3) + 4 * (j < i <= 2) for j in range(n)]
                              for i in range(n)])
    assert translated(program_of(tmp_path, 'return [(0 <= i < 2) * 1 for i in range(n)]')) == \
        marble_program('param n\n[| [0 <= i and i < 2] * 1 | i : Range n |]')


def test_a_range_with_a_start_in_a_sum_and_as_an_axis(tmp_path):
    same_as_python(tmp_path, 'return [[sum(k * (i == j + k) for k in range(1, 3)) + '
                             'sum(k for k in range(2, n + 2)) for j in range(n)] for i in range(n)]',
                   lambda n: [[sum(k * (i == j + k) for k in range(1, 3)) + sum(k for k in range(2, n + 2))
                               for j in range(n)] for i in range(n)])
    same_as_python(tmp_path, 'return [[i * 10 + j for j in range(2, n + 3)] for i in range(1, 4)]',
                   lambda n: [[i * 10 + j for j in range(2, n + 3)] for i in range(1, 4)])
    assert translated(program_of(tmp_path, 'return [i for i in range(2, n + 3)]')) == \
        marble_program('param n\n[| 2 + i | i : Range (n + 3 - 2) |]')
    for body in ('return [i for i in range(0, n, 2)]', 'return [i for i in range()]'):
        assert 'range' in refusal(lambda: program_of(tmp_path, body).matrix(n=4)).message


def test_a_filter_in_a_sum_or_a_product_has_python_s_meaning(tmp_path):
    same_as_python(tmp_path, 'return [[sum(k * j for k in range(n) if k != i if k < 3) + '
                             'math.prod(k + 1 for k in range(n) if k % 2 == i % 2) + '
                             'sum(a * b for a in range(n) if a > i for b in range(3) if a != b) '
                             'for j in range(n)] for i in range(n)]',
                   lambda n: [[sum(k * j for k in range(n) if k != i if k < 3) +
                               math.prod(k + 1 for k in range(n) if k % 2 == i % 2) +
                               sum(a * b for a in range(n) if a > i for b in range(3) if a != b)
                               for j in range(n)] for i in range(n)], sizes=(1, 2, 4))
    assert translated(program_of(tmp_path, 'return [sum(k for k in range(n) if k != i) for i in range(n)]')) == \
        marble_program('param n\n[| sum k : Range n. [k != i] * k | i : Range n |]')
    assert translated(program_of(tmp_path, 'return [math.prod(k for k in range(n) if k != i) for i in range(n)]')) == \
        marble_program('param n\n[| prod k : Range n. if k != i then k else 1 | i : Range n |]')


@pytest.mark.parametrize('body', ['return [[i + j for j in range(n) if j != i] for i in range(n)]',
                                  'return [i for i in range(n) if i % 2 == 0]',
                                  'return [[j for j in range(n) if j > 0]]'])
def test_a_filter_on_a_matrix_axis_is_refused_quoting_it_and_saying_what_to_write(tmp_path, body):
    err = refusal(lambda: program_of(tmp_path, body).matrix(n=4))
    condition = body[body.index(' if ') + 4:body.index(']')]
    assert f'the filter `if {condition}` would leave out rows or columns of the matrix' in err.message
    assert f'`({condition}) * ...`' in err.message and err.span is not None


def test_a_named_tuple_or_list_of_numbers_is_read_at_a_loop_variable(tmp_path):
    body = '''
        N = 2 ** n
        first = (3, 1, 0, -2)
        return [[sum(first[k] * ((j - i) % N == k) for k in range(len(first))) + first[0] + first[3] * (i == j)
                 for j in range(N)] for i in range(N)]
    '''
    first = (3, 1, 0, -2)
    same_as_python(tmp_path, body, lambda n: [[sum(first[k] * ((j - i) % 2 ** n == k) for k in range(len(first))) +
                                               first[0] + first[3] * (i == j) for j in range(2 ** n)]
                                              for i in range(2 ** n)], sizes=(2, 3))
    p = program_of(tmp_path, 'w = (1/2, 1/3)\nv = [5, 7, 9]\nreturn [w[i] * len(w) + v[i + 1] * len(v) '
                             'for i in range(2)]', '')
    assert entries(p.matrix()) == [[22], [Fraction(83, 3)]]
    # a tuple is still a tuple where it is used as one
    p = program_of(tmp_path, 'origin = (0, 1)\nreturn [(a == origin) * 1 for a in itertools.product(range(2), '
                             'range(2))]', '')
    assert entries(p.matrix()) == [[0], [1], [0], [0]]
