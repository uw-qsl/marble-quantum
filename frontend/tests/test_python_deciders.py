"""One decider for one question about a value, read by value: whether Python's int power is an int (its exponent at
least 0), for a value given to compile and for a table's entry alike, by the exponent's form (a program's definition
read through its body), else its exact value (closed, or at each size given), else on the domain (the checker's own
decision). A decision cut by a budget is refused naming the budget, never read as "not an integer". Each expected
matrix is Python's, worked out by hand in its comment."""
from fractions import Fraction

import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from python_programs import load


def entries(rows):
    return [[x.value.rational() for x in row] for row in rows]


def _picked(tmp_path, guard: str, lines: str, entry: str):
    # w[0] % 2 picks the row: an Index use, read only from an integer (Index) table
    return load(tmp_path, f'import marble_quantum as marble\n\n@marble.program\ndef p(n: marble.Size):\n{guard}{lines}    w = [{entry}, 3]\n'
                          f'    return [[(i == w[0] % 2) * (j == i) for j in range(2)] for i in range(2)]\n').p


@pytest.mark.parametrize('guard, lines, entry, n, row', [
    ('    marble.require(n >= 1)\n', '', '2 ** (n - 1)', 1, 1),       # 2^0 = 1: odd
    ('    marble.require(n >= 1)\n', '', '2 ** (n - 1)', 3, 0),       # 2^2 = 4: even
    ('', '', '2 ** (n - n)', 2, 1),                                    # 2^0 at every n
    ('    marble.require(n >= 2)\n', '    m = n - 2\n', '3 ** m', 2, 1),   # a definition read through: 3^0
    ('    marble.require(n >= 2)\n', '    m = n - 2\n    e = m * m\n', '2 ** e + 1', 4, 1),   # 2^4 + 1 = 17: odd
    ('', '    m = 2 - 1\n', '2 ** m', 5, 0),                               # closed through a definition: 2
])
def test_a_table_power_the_domain_keeps_at_least_0_is_an_integer(tmp_path, guard, lines, entry, n, row):
    want = [[0, 0], [0, 0]]
    want[row][row] = 1
    assert entries(_picked(tmp_path, guard, lines, entry).matrix(n=n)) == want


@pytest.mark.parametrize('guard, entry, n, value', [
    ('    marble.require(n >= 2)\n', '2 ** (n - 3)', 2, Fraction(1, 2)),   # Python's 2 ** -1 is 0.5
    ('', '2 ** (1 - n)', 3, Fraction(1, 4)),
])
def test_a_table_power_the_domain_does_not_keep_at_least_0_is_python_s_number(tmp_path, guard, entry, n, value):
    p = load(tmp_path, f'import marble_quantum as marble\n\n@marble.program\ndef p(n: marble.Size):\n{guard}    w = '
                       f'[{entry}, 3]\n'
                       f'    return [[(i == j) * w[0] for j in range(2)] for i in range(2)]\n').p
    assert entries(p.matrix(n=n)) == [[value, 0], [0, value]]


def _long_one():
    e = marble.Exact.of(1)
    for _ in range(2000):
        e = e + 1                     # 2001, closed, written as a sum: the '-' below hides its sign from its form
    return e - 2000


def test_an_integer_s_power_cut_by_a_budget_is_refused_naming_it(tmp_path):
    # k = n * 2^((1 + ... + 1) - 2000) = 2n: read 2 at n = 1 within the default budget; cut by compilation_steps, the
    # refusal names compilation_steps, never "not an integer"
    p = load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p(n: marble.Size, k: marble.Integer):\n'
                       '    return [[k * (i == j) for j in range(n)] for i in range(n)]\n').p
    assert entries(p.matrix(n=1, k=lambda n: n * 2 ** _long_one())) == [[2]]
    with pytest.raises(MarbleError, match='compilation_steps') as refused:
        p.matrix(n=1, k=lambda n: n * 2 ** _long_one(), compilation_steps=10)
    assert 'not an integer' not in str(refused.value)
    assert refused.value.span is not None and refused.value.span.line == 4


def test_a_number_given_to_an_integer_is_not_an_integer(tmp_path):
    p = load(tmp_path, 'import marble_quantum as marble\n\n@marble.program\ndef p(k: marble.Integer):\n    return '
                       'k\n').p
    with pytest.raises(MarbleError, match='not an integer'):
        p.matrix(k=marble.sqrt(4))
