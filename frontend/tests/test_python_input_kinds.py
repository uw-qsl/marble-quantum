"""An input keeps the kind Python gives its value: an Integer's value is an int as Python computes it (a power with an
exponent below 0 is not), a Size's or an Integer's default is an int (`2.0` and `4/2` are floats), and a list of sizes
is read position by position, a list of one included, while a single value applies to every position."""
from fractions import Fraction

import pytest

from marble_quantum.diagnostics import MarbleError
from python_programs import entries, load, program_of, refusal

SHIFT = 'return [[(i == (j + x) % n) * 1 for j in range(n)] for i in range(n)]'


def shift(n, x):
    return [[int(i == (j + x) % n) for j in range(n)] for i in range(n)]


# ---------------------------------------------------------------- an Integer's value is an int, as Python computes it

@pytest.mark.parametrize('method', ['matrix', 'compile'])
@pytest.mark.parametrize('value', [lambda n: n ** -1, lambda n: (n + 2) ** -2, lambda n: 2 ** (1 - n)])
def test_a_power_below_zero_is_no_integer(tmp_path, method, value):
    # At n = 2 Python gives 0.5, 0.0625 and 0.5: no position.
    p = program_of(tmp_path, SHIFT, 'n: marble.Size, x: marble.Integer')
    err = refusal(lambda: getattr(p, method)(n=2, x=value))
    assert 'integer' in err.message


@pytest.mark.parametrize('value, x', [
    (lambda n: n ** 2, 9), (lambda n: (n - 5) ** 2, 4), (lambda n: 2 ** n, 8), (lambda n: (1 - n) ** 3, -8),
    (lambda n: -(n ** 0), -1),
])
def test_a_power_of_an_integer_by_a_size_or_a_literal_is_an_integer(tmp_path, value, x):
    p = program_of(tmp_path, SHIFT, 'n: marble.Size, x: marble.Integer')
    assert entries(p.matrix(n=3, x=value)) == shift(3, x)


def test_an_integer_given_another_integer_s_power_keeps_python_s_kind(tmp_path):
    # x = 2 ** k: an int at k = 2 (x = 4), a float at k = -1.
    p = program_of(tmp_path, SHIFT, 'n: marble.Size, k: marble.Integer, x: marble.Integer')
    assert entries(p.matrix(n=3, k=2, x=lambda k: 2 ** k)) == shift(3, 4)
    assert 'integer' in refusal(lambda: p.matrix(n=3, k=-1, x=lambda k: 2 ** k)).message


# ---------------------------------------------------------------- a Size's or an Integer's default is an int

@pytest.mark.parametrize('kind', ['Size', 'Integer'])
@pytest.mark.parametrize('default', ['2.0', '4/2', '2 ** -1', 'Fraction(2)'])
def test_a_whole_number_default_that_python_holds_as_no_int_is_refused(tmp_path, kind, default):
    with pytest.raises(MarbleError, match='integer') as caught:
        program_of(tmp_path, 'return [[n] for i in range(1)]', f'n: marble.{kind} = {default}')
    assert caught.value.span is not None


@pytest.mark.parametrize('kind', ['Size', 'Integer'])
def test_an_int_default_is_read(tmp_path, kind):
    p = program_of(tmp_path, 'return [[n] for i in range(1)]', f'n: marble.{kind} = 2 ** 3')
    assert entries(p.matrix()) == [[8]]


def test_a_number_default_written_as_a_quotient_is_its_exact_value(tmp_path):
    p = program_of(tmp_path, 'return [[c] for i in range(1)]', 'c: marble.Number = 4/2 + 1/3')
    assert entries(p.matrix()) == [[Fraction(7, 3)]]


# ---------------------------------------------------------------- lists of sizes, position by position

@pytest.mark.parametrize('method', ['matrix', 'compile'])
@pytest.mark.parametrize('sizes', [dict(N=[2], M=[2, 3]), dict(N=[2, 3], M=[2])])
def test_lists_of_sizes_have_one_length_a_list_of_one_included(tmp_path, method, sizes):
    p = program_of(tmp_path, 'return [[(i == j) * M for j in range(N)] for i in range(N)]',
                   'N: marble.Size, M: marble.Size')
    assert 'different lengths' in refusal(lambda: getattr(p, method)(**sizes)).message


def test_a_single_size_applies_to_every_position_of_a_list(tmp_path):
    # L = 2 at both positions: 2 x 1 and 2 x 3, entries (i + 1)(j + 1) / (L + n).
    p = program_of(tmp_path, 'return [[(i + 1) * (j + 1) * c for j in range(n)] for i in range(L)]',
                   'L: marble.Size, n: marble.Size, c: marble.Number = 1/3')
    a, b = p.matrix(L=2, n=[1, 3], c=lambda L, n: 1 / (L + n))
    assert entries(a) == [[Fraction(1, 3)], [Fraction(2, 3)]]
    assert entries(b) == [[Fraction(i * j, 5) for j in (1, 2, 3)] for i in (1, 2)]


def test_a_list_of_one_size_gives_a_list_of_one_result(tmp_path):
    p = program_of(tmp_path, 'return [[1] for i in range(n)]')
    out = p.matrix(n=[2])
    assert isinstance(out, list) and len(out) == 1 and entries(out[0]) == [[1], [1]]


# ---------------------------------------------------------------- a value that reads another input, or one twice

@pytest.mark.parametrize('method', ['matrix', 'compile'])
@pytest.mark.parametrize('expression, factor', [
    ('lambda N: N + 2*N', 3), ('lambda N: 2*N + N', 3), ('lambda N: (N + 1) * N', 4), ('lambda N: N * (N + 1)', 4),
])
def test_a_value_may_read_one_input_twice(tmp_path, method, expression, factor):
    # At N = 3 the diagonal is 3 * factor; alpha is that too.
    p = program_of(tmp_path, 'return [[(i == j) * rate for j in range(N)] for i in range(N)]',
                   'N: marble.Size, rate: marble.Number')
    run = getattr(p, method)(N=3, rate=eval(expression))
    if method == 'matrix':
        assert entries(run) == [[3 * factor if i == j else 0 for j in range(3)] for i in range(3)]
    else:
        assert run.alpha == 3 * factor


@pytest.mark.parametrize('layers', [4, 6, 8, 10])
def test_a_chain_of_values_is_read_once_a_node(tmp_path, monkeypatch, layers):
    # x0 = 1 and each x(k) = x(k-1) + x(k-1): 2 ** layers, from values that share every node.
    from marble_quantum.python import inputs
    from marble_quantum.syntax import ast as A
    names = [f'x{k}' for k in range(layers + 1)]
    m = load(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef '
                       'p(' + ', '.join(f'{x}: marble.Number' for x in names)
             + '):\n    return [[' + names[-1] + ' for j in range(1)] for i in range(1)]\n')
    values = {'x0': 1, **{x: eval(f'lambda {y}: {y} + {y}') for x, y in zip(names[1:], names)}}
    visits = [0]
    walk = A.walk

    def counted(node):
        for item in walk(node):
            visits[0] += 1
            yield item
    monkeypatch.setattr(inputs.A, 'walk', counted)
    inputs.read_values(m.p, values)
    assert visits[0] <= 6 * (layers + 1), visits[0]
    monkeypatch.undo()
    assert entries(m.p.matrix(**values)) == [[2 ** layers]]


@pytest.mark.parametrize('value, alpha', [
    (lambda n: n ** -1, Fraction(1, 2)), (lambda n: (n + 2) ** -2, Fraction(1, 16)), (lambda n: 2 ** (1 - n), Fraction(1, 2)),
])
def test_a_number_given_a_power_below_zero_is_its_exact_value(tmp_path, value, alpha):
    # At n = 2 the Number is 1/2, 1/16 and 1/2 (Python's 0.5, 0.0625, 0.5, exactly): a Value, never an integer power.
    p = program_of(tmp_path, 'return [[(i == j) * c for j in range(n)] for i in range(n)]',
                   'n: marble.Size, c: marble.Number')
    assert p.matrix(n=2, c=value)[0][0] == alpha
    assert p.compile(n=2, c=value).alpha == alpha


# ---------------------------------------------------------------- an int power: an int where its exponent is at least 0

@pytest.mark.parametrize('value, sizes, number', [
    ('lambda k: 2 ** (k - 1)', {'n': 3, 'k': 3}, 4),          # closed once k is written: 2 ** 2
    ('lambda n: 2 ** (n - n)', {'n': 1, 'k': 0}, 1),          # 2 ** 0 at every size
    ('lambda n: 2 ** (n - n)', {'n': 3, 'k': 0}, 1),
    ('lambda n: 2 ** (n - 1)', {'n': 3, 'k': 0}, 4),          # n - 1 = 2 at the size given
    ('lambda n: 2 ** ((n - 4) ** 2)', {'n': 3, 'k': 0}, 2),   # (3 - 4) ** 2 = 1
    ('lambda n: 3 ** (n - 2)', {'n': [2, 3], 'k': 0}, None),  # 1 and 3 at the two sizes
])
def test_an_integer_given_an_int_power_is_its_value(tmp_path, value, sizes, number):
    # Python's value at each size given is an int, so the Integer x takes it: x on the diagonal of an n x n matrix.
    p = program_of(tmp_path, 'return [[(i == j) * x for j in range(n)] for i in range(n)]',
                   'n: marble.Size, k: marble.Integer, x: marble.Integer')
    got = p.matrix(**sizes, x=eval(value))
    if number is None:
        assert [entries(m)[0][0] for m in got] == [1, 3]
    else:
        assert entries(got) == [[number * (i == j) for j in range(sizes['n'])] for i in range(sizes['n'])]


@pytest.mark.parametrize('value, sizes', [('lambda k: 2 ** (k - 4)', {'n': 2, 'k': 3}),
                                          ('lambda n: 2 ** (n - 3)', {'n': 2, 'k': 0}),
                                          ('lambda n: 2 ** (n - 3)', {'n': [3, 2], 'k': 0})])
def test_an_integer_given_a_power_below_zero_at_a_size_is_refused(tmp_path, value, sizes):
    # Python's 2 ** -1 is the float 0.5 at that size: no Integer.
    p = program_of(tmp_path, 'return [[(i == j) * x for j in range(n)] for i in range(n)]',
                   'n: marble.Size, k: marble.Integer, x: marble.Integer')
    err = refusal(lambda: p.matrix(**sizes, x=eval(value)))
    assert 'not an integer' in err.message


@pytest.mark.parametrize('entry, value', [('2 ** -1', Fraction(1, 2)), ('3 ** -2', Fraction(1, 9)),
                                          ('2 ** (1 - 3)', Fraction(1, 4)), ('2 ** (3 - 1)', 4), ('2 ** 3', 8)])
def test_a_power_in_a_table_has_python_s_value(tmp_path, entry, value):
    # A list holding 2 ** -1 is a list of floats in Python (a Number table), one holding 2 ** 2 a list of ints.
    p = program_of(tmp_path, f't = [{entry}, 1]\nreturn [[t[0] for j in range(1)] for i in range(1)]', '')
    assert entries(p.matrix()) == [[value]]
