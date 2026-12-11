"""Refusals point at the program: a value given to `compile` or `matrix` that its input cannot take is refused at the
input's declaration (an input the program does not have, at its `def`), with what to write; a lambda given to
`marble.program` is told to be a `def`; and a program that returns one number returns it as a 1 x 1 matrix."""
import cmath
import math
from fractions import Fraction

import pytest

import marble_quantum as marble
from python_programs import entries, load, refusal

SCALE = '''
    import marble_quantum as marble


    @marble.program
    def scale(N: marble.Size, rate: marble.Number):
        return [[(i == j) * rate for j in range(N)] for i in range(N)]
'''


@pytest.mark.parametrize('method', ['compile', 'matrix'])
@pytest.mark.parametrize('given', [
    dict(N=Fraction(3, 2), rate=1), dict(N=[2, math.inf], rate=1), dict(N=2, rate=complex(math.inf, 1)),
    dict(N=2, rate=lambda N: 1 if N else 0), dict(N=2, rate=1, misspelt=4), dict(N=2), dict(N=-1, rate=1),
    dict(N=[1, -2], rate=1), dict(N=2, rate=2.5), dict(N=2, rate='1/2'), dict(N=lambda: 2, rate=1),
    dict(N=2, rate=[1, 2]), dict(N=[], rate=1),
], ids=['fraction-size', 'inf-in-list', 'inf-complex', 'symbol-truth', 'unknown', 'missing', 'negative-size',
        'negative-in-list', 'float', 'string', 'function-size', 'list-number', 'empty-list'])
def test_an_input_refusal_points_at_the_program(tmp_path, method, given):
    m = load(tmp_path, SCALE)
    err = refusal(lambda: getattr(m.scale, method)(**given))
    assert err.span is not None and err.span.file == m.__file__ and err.span.line == 6, (err.span, err.message)


def test_a_negative_size_says_a_size_is_at_least_0(tmp_path):
    m = load(tmp_path, SCALE)
    err = refusal(lambda: m.scale.matrix(N=-1, rate=1))
    assert '`N`' in err.message and 'at least 0' in err.message


@pytest.mark.parametrize('value', [complex(0, math.inf), complex(math.nan, 2), complex(math.inf, math.inf),
                                   complex(-math.inf, 0)])
def test_a_complex_with_no_exact_value_is_told_to_be_an_exact_number(value):
    err = refusal(lambda: marble.sqrt(value))
    assert 'exact number' in err.message and 'Fraction("inf")' not in err.message and 'nan' not in err.message.split(
        ':')[-1].lower()


def test_a_finite_complex_is_told_its_exact_spelling():
    assert '`fractions.Fraction("0.5") + 2 * marble.i`' in refusal(lambda: marble.sqrt(complex(0.5, 2))).message
    assert cmath.isfinite(complex(0.5, 2))


def test_a_lambda_is_told_to_be_written_as_a_def(tmp_path):
    m = load(tmp_path, 'import marble_quantum as marble\nf = lambda: [[1 for j in range(1)] for i in range(1)]\n')
    err = refusal(lambda: marble.program(m.f))
    assert 'def' in err.message and err.span is not None and err.span.line == 2


@pytest.mark.parametrize('result, expected', [
    ('7', [[7]]), ('-2', [[-2]]), ('Fraction(1, 3)', [[Fraction(1, 3)]]), ('n + 1', [[3]]), ('(n == 2)', [[1]]),
])
def test_a_program_that_returns_one_number_returns_a_1_by_1_matrix(tmp_path, result, expected):
    m = load(tmp_path, 'from fractions import Fraction\nimport marble_quantum as marble\n\n\n@marble.program\ndef p(n: '
                       'marble.Size):\n'
                       f'    return {result}\n')
    assert entries(m.p.matrix(n=2)) == expected
    assert m.p.compile(n=2).alpha == abs(expected[0][0])


def test_a_program_that_returns_an_irrational_number_returns_it_as_a_matrix(tmp_path):
    m = load(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef p():\n    return marble.sqrt(2)\n')
    assert m.p.matrix() == [[marble.sqrt(2)]]


# ---------------------------------------------------------------- a function given as a value, a lambda, an empty list

@pytest.mark.parametrize('arguments', ['n', 'n, /', '*, n'])
def test_a_function_given_as_a_value_is_called_as_its_parameters_take_it(tmp_path, arguments):
    # x = n + 1 at n = 3, whether n is positional, positional-only or keyword-only: 4.
    m = load(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef p(n: marble.Size, x: '
                       'marble.Integer):\n    return x\n')
    assert entries(m.p.matrix(n=3, x=eval(f'lambda {arguments}: n + 1'))) == [[4]]


@pytest.mark.parametrize('source', ['a, b = (lambda x: x), (lambda x: x + 1)', 'a = lambda *, x: x',
                                    'a = lambda x, /, *rest, **more: x'])
def test_a_lambda_given_to_program_is_told_to_be_a_def_where_it_is_written(tmp_path, source):
    m = load(tmp_path, 'import marble_quantum as marble\n' + source + '\n')
    err = refusal(lambda: marble.program(m.a))
    assert err.span is not None and err.span.line == 2
    assert '`def`' in err.message and 're-import' not in err.message


@pytest.mark.parametrize('module', [False, True])
@pytest.mark.parametrize('empty', ['[]', '[[], []]', '[[]]'])
def test_an_empty_list_read_as_a_table_says_it_is_empty(tmp_path, module, empty):
    body = ('t = values\n' if module else f't = {empty}\n') + 'return t[0]'
    m = load(tmp_path, 'import marble_quantum as marble\n' + (f'values = {empty}\n' if module else '') +
             '\n\n@marble.program\ndef p():\n' + ''.join(f'    {line}\n' for line in body.splitlines()))
    err = refusal(m.p.matrix)
    assert err.span is not None and 'empty' in err.message and 'different lengths' not in err.message
