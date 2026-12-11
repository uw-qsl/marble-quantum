"""A refusal of Python that a program does not read says what to write (marble.python.advice): each form a first-time
user writes is refused with the spelling the decorator does read, and that spelling is read (the matrix it gives is
checked where the form has a value in Python). A form with no other spelling is refused as it is."""
from fractions import Fraction

import pytest

import marble_quantum as marble
from marble_quantum.python.advice import IN_THE_LANGUAGE, NOT_READ
from python_programs import entries, program_of, refusal

ROWS = 'return [[{} for j in range(2)] for i in range(2)]'


def message(tmp_path, body, header=''):
    """The refusal of a program with this body: at decoration or when its matrix is asked for."""
    return refusal(lambda: program_of(tmp_path, body, header=header).matrix(n=2)).message


# (the body as written, what the refusal ends with, the body as advised: read, and equal to `values` where given)
STATEMENTS = [
    ('x = 0\nif n > 1:\n    x = 3\n' + ROWS.format('x'),
     '`if n > 1:` ' + NOT_READ + ': write `x = 3 if n > 1 else x` (of matrices `A` and `B`, '
     '`x = (n > 1) * A + (not (n > 1)) * B`)',
     'x = 0\nx = 3 if n > 1 else x\n' + ROWS.format('x'), [[3, 3], [3, 3]]),
    ('if n > 1:\n    x = 3\nelse:\n    x = 5\n' + ROWS.format('x'),
     ': write `x = 3 if n > 1 else 5` (of matrices `A` and `B`, `x = (n > 1) * A + (not (n > 1)) * B`)',
     'x = 3 if n > 1 else 5\n' + ROWS.format('x'), [[3, 3], [3, 3]]),
    ('A = marble.Matrix(' + ROWS.format('1')[7:] + ')\nB = marble.Matrix(' + ROWS.format('2')[7:] + ')\n'
     'if n > 1:\n    return A\nreturn B',
     ': write one `return`: of matrices `A` and `B` (a list of rows is one as `marble.Matrix(...)`), '
     '`return (n > 1) * A + (not (n > 1)) * B`; of numbers, `return a if n > 1 else b`',
     'A = marble.Matrix(' + ROWS.format('1')[7:] + ')\nB = marble.Matrix(' + ROWS.format('2')[7:] + ')\n'
     'return (n > 1) * A + (not (n > 1)) * B', [[1, 1], [1, 1]]),
    ('total = 0\nfor k in range(n):\n    total += k + 1\n' + ROWS.format('total'),
     '`for k in range(n):` ' + NOT_READ + ': write `total = total + sum((k + 1) for k in range(n))`',
     'total = 0\ntotal = total + sum((k + 1) for k in range(n))\n' + ROWS.format('total'), [[3, 3], [3, 3]]),
    ('total = 1\nfor k in range(n):\n    total *= k + 2\n' + ROWS.format('total'),
     ': write `total = total * math.prod((k + 2) for k in range(n))`',
     'total = 1\ntotal = total * math.prod((k + 2) for k in range(n))\n' + ROWS.format('total'), [[6, 6], [6, 6]]),
    ('k = 0\nwhile k < n:\n    k += 1\n' + ROWS.format('k'),
     ': a loop in a program runs over a range that is known before it starts: write what the loop accumulates as one '
     'expression: `total = sum(f(k) for k in range(n))`, or `math.prod(...)` for a product', None, None),
    ('x = 1\nx += 2\n' + ROWS.format('x'), '`x += 2` ' + NOT_READ + ': write `x = x + 2`',
     'x = 1\nx = x + 2\n' + ROWS.format('x'), [[3, 3], [3, 3]]),
    ('x = 1\nx *= n + 1\n' + ROWS.format('x'), ': write `x = x * (n + 1)`',
     'x = 1\nx = x * (n + 1)\n' + ROWS.format('x'), [[3, 3], [3, 3]]),
    ('a, b = 1, 2\n' + ROWS.format('a + b'), ': bind one name a line: `a = 1`, `b = 2`',
     'a = 1\nb = 2\n' + ROWS.format('a + b'), [[3, 3], [3, 3]]),
    ('x: int = 3\n' + ROWS.format('x'), ': write `x = 3`, without the annotation',
     'x = 3\n' + ROWS.format('x'), [[3, 3], [3, 3]]),
    ('import math\n' + ROWS.format('1'), ': import it at the top of the module, outside the program', None, None),
    ('print(n)\n' + ROWS.format('1'),
     ': a program is read, not run: print its matrix outside it, as `print(p.matrix(...))`', None, None),
    ('T = [1, 2]\nT[0] = 5\n' + ROWS.format('T[0]'),
     ': a program binds names and never changes a list or an object: write the whole list at once, as '
     '`[f(k) for k in range(n)]` or `[[e for j in range(N)] for i in range(N)]`', None, None),
    (ROWS.format('(x := i) + j'),
     ': name the value in a statement of its own, `x = i`, before the line that reads it, or in a helper `def` where '
     'it depends on a loop variable', 'def x(i):\n    return i\n' + ROWS.format('x(i) + j'), [[0, 1], [1, 2]]),
]

EXPRESSIONS = [
    ('T = [[1, 2], [3, 4]]\n' + ROWS.format('T[i, j]'), '`T[i, j]` ' + NOT_READ + ': write `T[i][j]`',
     'T = [[1, 2], [3, 4]]\n' + ROWS.format('T[i][j]'), [[1, 2], [3, 4]]),
    (ROWS.format('(i + 2j).real'), ': write `((i + 2j) + marble.conjugate(i + 2j)) / 2`',
     ROWS.format('((i + 2j) + marble.conjugate(i + 2j)) / 2'), [[0, 0], [1, 1]]),
    (ROWS.format('(i + 2j).imag'), ': write `((i + 2j) - marble.conjugate(i + 2j)) / (2 * marble.i)`',
     ROWS.format('((i + 2j) - marble.conjugate(i + 2j)) / (2 * marble.i)'), [[2, 2], [2, 2]]),
    (ROWS.format('(i + 2j).conjugate() * 1j'), ': write `marble.conjugate(i + 2j)`',
     ROWS.format('marble.conjugate(i + 2j) * 1j'), None),
    (ROWS.format('i.numerator'), '`i.numerator` ' + NOT_READ + ': ' + IN_THE_LANGUAGE, None, None),
    (ROWS.format('~i'), ': write `-(i) - 1`', ROWS.format('-(i) - 1'), [[-1, -1], [-2, -2]]),
    (ROWS.format('1 * (i is j)'), ': write `i == j`', ROWS.format('1 * (i == j)'), [[1, 0], [0, 1]]),
    (ROWS.format('1 * (i is not j)'), ': write `i != j`', ROWS.format('1 * (i != j)'), [[0, 1], [1, 0]]),
    (ROWS.format('1 * (i + j in (0, 2))'), ': write `i + j == 0 or i + j == 2`',
     ROWS.format('1 * (i + j == 0 or i + j == 2)'), [[1, 0], [0, 1]]),
    (ROWS.format('1 * (i not in [1])'), ': write `i != 1`', ROWS.format('1 * (i != 1)'), [[1, 1], [0, 0]]),
    (ROWS.format('1 * (i + j in range(1, 2))'), ': write `1 <= i + j < 2`',
     ROWS.format('1 * (1 <= i + j < 2)'), [[0, 1], [1, 0]]),
    (ROWS.format('True'), '`True` ' + NOT_READ + ': write `1`', ROWS.format('1'), [[1, 1], [1, 1]]),
    (ROWS.format('2 if i else 3'), '`i` as a condition ' + NOT_READ + ': write the comparison, `i != 0`',
     ROWS.format('2 if i != 0 else 3'), [[3, 3], [2, 2]]),
    (ROWS.format('(lambda a: a + 1)(i)'),
     ': name the function first, as `f = lambda i: ...`, and call it by its name',
     'f = lambda a: a + 1\n' + ROWS.format('f(i)'), [[1, 1], [2, 2]]),
    ('T = [1, 2, 3, 4]\n' + ROWS.format('T[0:2]'),
     ': a program reads one entry at a time, `t[k]`: name the shorter list itself, or read its entries where they '
     'are used, as `sum(t[k] for k in range(2))`',
     'T = [1, 2, 3, 4]\n' + ROWS.format('sum(T[k] for k in range(2))'), [[3, 3], [3, 3]]),
    (ROWS.format('None'), '`None` ' + NOT_READ + ': ' + IN_THE_LANGUAGE, None, None),
    (ROWS.format('"a"'), '`"a"` ' + NOT_READ + ': ' + IN_THE_LANGUAGE, None, None),
]

CALLS = [
    (ROWS.format('sum(range(n))'), ': write the generator out, `sum(k for k in range(n))`',
     ROWS.format('sum(k for k in range(n))'), [[1, 1], [1, 1]]),
    ('T = [1, 2, 3]\n' + ROWS.format('sum(T)'), ': write the generator out, `sum(T[k] for k in range(len(T)))`',
     'T = [1, 2, 3]\n' + ROWS.format('sum(T[k] for k in range(len(T)))'), [[6, 6], [6, 6]]),
    (ROWS.format('sum([k for k in range(n)])'),
     ': write the generator without its brackets, `sum(k for k in range(n))`', None, None),
    (ROWS.format('sum((k for k in range(n)), start=1)'),
     ': write `sum(f(k) for k in range(n))`, and a start value after the generator, by position, as '
     '`sum((f(k) for k in range(n)), start)`', ROWS.format('sum((k for k in range(n)), 1)'), [[2, 2], [2, 2]]),
    (ROWS.format('marble.sqrt(x=4)'),
     ': write `marble.sqrt(a)` (an argument is read by its position, not by a name)',
     ROWS.format('marble.sqrt(4)'), [[2, 2], [2, 2]]),
    ('T = [1, 2]\n' + ROWS.format('len(obj=T)'),
     ': write `len(t)` (an argument is read by its position, not by a name)',
     'T = [1, 2]\n' + ROWS.format('len(T)'), [[2, 2], [2, 2]]),
    (ROWS.format('Fraction(i)'), ': a number in a program is exact: write `i`', ROWS.format('i'), [[0, 0], [1, 1]]),
    ('return [i + j for i in range(2) for j in range(2)]',
     ': a list has one `for`: for a matrix nest them, `[[i + j for j in range(2)] for i in range(2)]`; for a column '
     'over pairs loop over `itertools.product(...)`',
     'return [[i + j for j in range(2)] for i in range(2)]', [[0, 1], [1, 2]]),
    ('return [a + b for (a, b) in itertools.product(range(2), range(2))]',
     ': name one variable and read its components: `for w in itertools.product(range(2), range(2))` with `w[0]`, '
     '`w[1]`', 'return [w[0] + w[1] for w in itertools.product(range(2), range(2))]', [[0], [1], [1], [2]]),
    ('return [w[0] for w in itertools.product(range(2), repeat=2)]',
     ': write `itertools.product(range(2), range(2))`',
     'return [w[0] for w in itertools.product(range(2), range(2))]', [[0], [0], [1], [1]]),
    ('return [[1 for j in range(2)], [2, 3]]',
     ': write every row as a list of its entries, `[[1, 0], [0, -1]]`, or the whole matrix as one comprehension, '
     '`[[e for j in range(N)] for i in range(N)]`', 'return [[1, 1], [2, 3]]', [[1, 1], [2, 3]]),
    ('A = marble.Matrix([[1]])\nB = marble.Matrix([[2]])\nreturn marble.block_diag(A, B)',
     ': write the blocks as one family over an index: `marble.block_diag(M(a) for a in t)`, or for two blocks `A` '
     'and `B` of one shape `marble.block_diag((k == 0) * A + (k == 1) * B for k in range(2))`',
     'A = marble.Matrix([[1]])\nB = marble.Matrix([[2]])\n'
     'return marble.block_diag((k == 0) * A + (k == 1) * B for k in range(2))', [[1, 0], [0, 2]]),
    ('A = marble.Matrix([[1]])\nreturn marble.block_diag(A for a in range(2) for b in range(2))',
     ': loop over one index set, as `for w in itertools.product(s, t)`, reading `w[0]` and `w[1]`',
     'A = marble.Matrix([[1]])\nreturn marble.block_diag(A for w in itertools.product(range(2), range(2)))', None),
]


@pytest.mark.parametrize('body, ending, advised, values', STATEMENTS + EXPRESSIONS + CALLS)
def test_python_a_program_does_not_read_is_refused_with_what_to_write(tmp_path, body, ending, advised, values):
    said = message(tmp_path, body)
    assert NOT_READ in said and said.endswith(ending)
    if advised is not None:
        matrix = program_of(tmp_path, advised).matrix(n=2)   # what the refusal says to write is read
        if values is not None:
            assert entries(matrix) == values


# A Python function a program cannot call, with the function a program writes instead; the advised call is read.
FUNCTIONS = [
    ('math.sqrt(4)', '`sqrt` cannot be called inside a @marble.program: write `marble.sqrt(4)`', 'marble.sqrt(4)', 2),
    ('math.exp(0)', ': write `marble.exp(0)`', 'marble.exp(0)', 1),
    ('pow(2, i + 1)', ': write `(2) ** (i + 1)`', '(2) ** (i + 1)', None),
    ('int(i == j)', ': a condition is 1 or 0 where a number is read, and an integer stays one: write `(i == j) * 1`',
     '(i == j) * 1', None),
    ('float(i)', ': a number in a program is exact: write `i`', 'i', None),
    ('complex(0, 1) * 1j', ': write `(0) + (1) * marble.i`', '((0) + (1) * marble.i) * 1j', -1),
    ('math.cos(0)', ': write `(marble.exp(marble.i * (0)) + marble.exp(-marble.i * (0))) / 2`',
     '(marble.exp(marble.i * (0)) + marble.exp(-marble.i * (0))) / 2', 1),
    ('round(i / 2)', '`round` cannot be called inside a @marble.program: ' + IN_THE_LANGUAGE, None, None),
]


@pytest.mark.parametrize('call, ending, advised, value', FUNCTIONS)
def test_a_python_function_a_program_cannot_call_is_refused_with_the_one_it_writes(tmp_path, call, ending, advised,
                                                                                  value):
    assert message(tmp_path, ROWS.format(call)).endswith(ending)
    if advised is not None:
        matrix = entries(program_of(tmp_path, ROWS.format(advised)).matrix(n=2))
        assert value is None or matrix[0][0] == value


def test_a_numpy_function_the_translation_does_not_read_gets_its_one_statement(tmp_path):
    """numpy's functions are read by their models (test_python_numpy.py); any other numpy function, a function of a
    matrix included, gets the numpy translation's one statement, which names what is written."""
    pytest.importorskip('numpy')
    from marble_quantum.python.arrays import STATEMENT
    header = 'import numpy as np\n'
    matrix = 'A = np.eye(2)\n'
    assert message(tmp_path, matrix + 'return np.cumprod(A)', header) == f'`np.cumprod(A)`: {STATEMENT}'
    assert message(tmp_path, matrix + 'return np.linalg.inv(A)', header) == f'`np.linalg.inv(A)`: {STATEMENT}'


def test_a_float_that_stands_for_a_number_marble_writes_is_told_its_name(tmp_path):
    """math's and cmath's constants are read, by identity, as the numbers they stand for; another float is refused with
    the number it stands for, or its exact spelling."""
    header = 'from math import pi, e, tau\nimport cmath\nhalf = 0.5\nalso_pi = 3.141592653589793\n'
    for written, value in (('pi', 'pi'), ('e', 'exp(1)'), ('tau', '2*pi'), ('cmath.pi', 'pi')):
        matrix = program_of(tmp_path, ROWS.format(written), header=header).matrix(n=2)
        assert str(matrix[0][0]).replace(' ', '') in (value, value.replace('*', '')), (written, str(matrix[0][0]))
    assert message(tmp_path, ROWS.format('also_pi'), header).endswith(
        ': write `marble.pi` for the number it stands for')
    assert message(tmp_path, ROWS.format('half'), header).endswith(': write `fractions.Fraction("0.5")`')
    p = program_of(tmp_path, 'return [[rate]]', 'rate: marble.Number')
    assert refusal(lambda: p.matrix(rate=3.141592653589793)).message.endswith(
        ': write `marble.pi` for the number it stands for')


@pytest.mark.parametrize('body', [
    'with open("f") as f:\n    pass\n' + ROWS.format('1'), 'try:\n    x = 1\nexcept ValueError:\n    x = 2\n' +
    ROWS.format('x'), 'x = 1\ndel x\n' + ROWS.format('1'), ROWS.format('f"{i}"'),
])
def test_python_with_no_other_spelling_is_sent_to_the_language_itself(tmp_path, body):
    assert message(tmp_path, body).endswith(
        NOT_READ + ': write the program directly in a `.mb` file '
        '(https://github.com/uw-qsl/marble-quantum/blob/main/docs/LANGUAGE.md)')


# numpy's spellings on a matrix (its transposes, `dot`, division by a number) and `kron` of three or more: each is read
# as the MARBLE spelling beside it, and gives that spelling's matrix.
MATRIX_SPELLINGS = [
    ('A = marble.Matrix([[1, 2], [3, 4]])\nreturn (A + A).T',
     'A = marble.Matrix([[1, 2], [3, 4]])\nreturn marble.transpose(A + A)', [[2, 6], [4, 8]]),
    ('A = marble.Matrix([[1, 2], [3, 4]])\nreturn A.dot(A + A)',
     'A = marble.Matrix([[1, 2], [3, 4]])\nreturn A @ (A + A)', [[14, 20], [30, 44]]),
    ('A = marble.Matrix([[1, 0], [0, 1]])\nreturn marble.kron(A, 2 * A, A)',
     'A = marble.Matrix([[1, 0], [0, 1]])\nreturn marble.kron(A, marble.kron(2 * A, A))', None),
    ('A = marble.Matrix([[1, 2j], [3, 4]])\nreturn A.conj().T',
     'A = marble.Matrix([[1, 2j], [3, 4]])\nreturn marble.conjugate_transpose(A)', None),
    ('A = marble.Matrix([[1, 2j], [3, 4]])\nreturn A.conjugate()',
     'A = marble.Matrix([[1, 2j], [3, 4]])\nreturn marble.conjugate_transpose(marble.transpose(A))', None),
    ('A = marble.Matrix([[1, 2], [3, 4]])\nreturn A.transpose() / 2',
     'A = marble.Matrix([[1, 2], [3, 4]])\nreturn Fraction(1, 2) * marble.transpose(A)', None),
]


@pytest.mark.parametrize('body, advised, values', MATRIX_SPELLINGS)
def test_numpys_spelling_on_a_matrix_is_read_as_marbles(tmp_path, body, advised, values):
    matrix = entries(program_of(tmp_path, body).matrix(n=2))
    assert matrix == entries(program_of(tmp_path, advised).matrix(n=2))
    assert values is None or matrix == values


@pytest.mark.parametrize('body, ending', [
    ('A = ' + ROWS.format('i + j')[7:] + '\nreturn marble.Matrix(A.T)',
     'reads `.T` of a list of rows, which Python lists have not: wrap it in `marble.Matrix(...)`'),
    ('A = marble.Matrix([[1, 0], [0, 1]])\nreturn marble.kron(A)',
     ': `marble.kron` takes two or more matrices: write `marble.kron(A, B)`'),
    ('A = marble.Matrix([[1, 0], [0, 1]])\nreturn A.dot([[1, 0], [0, 1]])',
     'takes a matrix: wrap a list of rows in `marble.Matrix(...)`'),
])
def test_a_matrix_spelling_given_a_list_or_one_factor_is_refused(tmp_path, body, ending):
    assert message(tmp_path, body).endswith(ending)
