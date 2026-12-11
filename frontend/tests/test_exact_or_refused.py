"""The independent numerical reference keeps rational entries exact until conversion to binary64.

The classes, each over a family of values and programs with neighbours, every matrix derived by hand:
- no fall back: rationals past what a double holds stay exact (powers, products along an axis in both of their
  paths, literals, consts), and past MAX_BITS bits they are refused, each entry of a grid by its own value;
- an exact entry beside an irrational one: a branch not taken, a table entry not read, a rational entry of a grid
  whose other entries are irrational, an exact zero times an irrational value;
- the branch cut and the sign of zero: the side of a square root's, a logarithm's and a power's cut read from the
  exact value (an imaginary part that is 0, nonzero, or too small for a double), rational roots and powers exact, and
  looking for a root makes no integer past twice the size of the one it roots;
- a product with a zero matrix: exactly zero, whatever the other factor holds;
- a decision on a number known only as a double: whether it is 0 (a convention reached and counted, 0^t) and its side
  of a cut are the exact layer's, never the double's, each value and count as marble.evaluate's; a divisor decided not
  0 whose double underflowed is refused (no double holds the quotient); a floor or a comparison that reads one is
  refused;
- a matrix product holds a bounded multiple of its factors and its value."""
from collections import Counter
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from marble_quantum.semantics import denotation_value
from marble_quantum.semantics import integer_arithmetic as I
from marble_quantum.semantics.complex_rationals import ComplexRationals
from marble_quantum.semantics.denotation import Evaluator
from marble_quantum.limits import MAX_BITS
from marble_quantum.syntax import core as C


def doubles(rows) -> np.ndarray:
    """Exact entries (ints, Fractions, or (real, imaginary) pairs) as the doubles nearest them."""
    def one(x):
        re, im = x if isinstance(x, tuple) else (x, 0)
        return complex(float(Fraction(re)), float(Fraction(im)))
    return np.array([[one(x) for x in row] for row in rows], dtype=complex)


def reference(text: str, consts=None) -> np.ndarray:
    return marble.evaluate_with_doubles(marble.check_source(text + '\n'), {}, consts or {}).matrix


def refused(text: str, consts=None) -> str:
    """The site of the refusal the exact reference makes."""
    with pytest.raises(MarbleError) as err:
        reference(text, consts)
    return err.value.site


def with_doubles(text: str):
    den = marble.evaluate_with_doubles(marble.check_source(text + '\n'), {}, {})
    return den.matrix, den.inexact


def assert_exactly(got, rows) -> None:
    want = doubles(rows)
    assert got.shape == want.shape and np.array_equal(got, want), f'{got}\nnot\n{want}'


# ---------------------------------------------------------------- no fall back: exact, or refused past MAX_BITS bits

@pytest.mark.parametrize('k', [1100, 13107, 13108, 14000, 60000])
def test_a_power_past_a_double_stays_exact(k):
    """2.0^(-k) * 2.0^k is 1, and 1 / 2.0^(-k) is 2^k, past a double: refused where it is made one, never 0."""
    assert_exactly(reference(f'[| 2.0^(-{k}) * 2.0^{k} | i, j : Unit |]'), [[1]])
    assert refused(f'[| 1.0 / 2.0^(-{k}) | i, j : Unit |]') == 'fe.float-range'


@pytest.mark.parametrize('k', [MAX_BITS, MAX_BITS + 1, 10 ** 6])
def test_a_rational_past_max_bits_is_refused_never_a_double(k):
    assert refused(f'[| 2.0^(-{k}) * 2.0^{k} | i, j : Unit |]') == 'fe.bits'


# (a program over i, j : Range 2, its matrix by hand): an entry whose exponent is used up takes no further part in a
# power's work or its limit (the first row's 2^0 is 1, whatever the second row's 1^65536 squares)
POWERS_OVER_A_GRID = [('(if i == 0 then 2.0 else 1.0)^(i * 65536)', [[1, 1], [1, 1]]),
                      ('(if i == 0 then 3.0 else 1.0)^(i * 65536)', [[1, 1], [1, 1]]),
                      ('(if i == 0 then 2.0^40000 else 1.0)^(i * 3)', [[1, 1], [1, 1]]),
                      ('(if i == 0 then 2.0 else 1.0)^((1 - i) * 3 + i * 65536)', [[8, 8], [1, 1]]),
                      ('(if i == 0 then 1.0 else 2.0)^(i * 65535) / (if i == 0 then 1.0 else 2.0)^65535',
                       [[1, 1], [1, 1]])]


@pytest.mark.parametrize('body, want', POWERS_OVER_A_GRID, ids=[p[0] for p in POWERS_OVER_A_GRID])
def test_a_power_over_a_grid_is_sized_entry_by_entry(body, want):
    assert_exactly(reference(f'[| {body} | i, j : Range 2 |]'), want)


def test_a_power_over_a_grid_is_refused_where_its_own_entry_passes_max_bits():
    assert refused('[| (if i == 0 then 1.0 else 2.0)^(i * 65536) | i, j : Range 2 |]') == 'fe.bits'


@pytest.mark.parametrize('path, half', [('vectorized', 1000), ('vectorized', 20000), ('loop', 1000)])
def test_a_product_along_a_binder_is_exact_in_both_paths(monkeypatch, path, half):
    """Halves, then as many twos: 1, by the vectorized product and by the loop alike (the loop, a value at a time, at
    the smaller size only: it is the path past VECTOR_LIMIT grid points, slow by design)."""
    if path == 'loop':
        monkeypatch.setattr(denotation_value, 'VECTOR_LIMIT', 1)
    text = f'[| prod k : Range {2 * half}. (if k < {half} then 0.5 else 2.0) | i, j : Unit |]'
    assert_exactly(reference(text), [[1]])
    terms = min(half, 1000)  # the sum's denominators are 2^k: its work grows with the square of their bits
    assert_exactly(reference(f'[| sum k : Range {terms}. 2.0^(-k) | i, j : Unit |]'), [[2 - Fraction(1, 2 ** (terms - 1))]])


def test_literals_and_consts_past_a_double_stay_exact():
    assert_exactly(reference('[| 1e-19000 * 1e19000 | i, j : Unit |]'), [[1]])
    assert refused('[| 1 / 1e-19000 | i, j : Unit |]') == 'fe.float-range'
    assert refused('[| 1e-100000 * 1e100000 | i, j : Unit |]') == 'fe.bits'
    assert_exactly(reference('const t\n[| t * 1e19000 | i, j : Unit |]', {'t': Fraction(1, 10 ** 19000)}), [[1]])
    assert refused('const t\n[| t | i, j : Unit |]', {'t': Fraction(1, 10 ** 100000)}) == 'fe.bits'


# ---------------------------------------------------------------- an exact entry beside an irrational one

TABLE = 'table w : Range 3 -> Value = (1e17 + 1, sqrt(2), pi)\n'
# (name, a program, its matrix by hand with None where the doubles mark an entry inexact, the exact value of those
# entries: a rational, or the text of an irrational one)
BESIDE = [
    ('a branch not taken', '[| (if 0 == 0 then 1e17 + 1 else sqrt(2)) - 1e17 | i, j : Unit |]', [[1]], None),
    ('the other branch not taken', '[| (if 0 == 1 then pi else 1e17 + 1) - 1e17 | i, j : Unit |]', [[1]], None),
    ('a table entry not read', TABLE + '[| w[0] - 1e17 | i, j : Unit |]', [[1]], None),
    ('table entries read beside', TABLE + '[| w[i] - [i == 0] * 1e17 | i, j : Range 2 |]', [[1, 1], [None, None]],
     'sqrt(2)'),
    ('a rational square root beside an irrational one',
     '[| sqrt(i + 1) * 1e17 + 1 - sqrt(i + 1) * 1e17 | i, j : Range 2 |]', [[1, 1], [None, None]], 1),
    ('a quarter turn beside a third of one', '[| phase(i, 3) * 1e17 + 1 - phase(i, 3) * 1e17 | i, j : Range 2 |]',
     [[1, 1], [None, None]], 1),
    ('branches taken entry by entry',
     '[| (if i == 0 then 1e17 + 1 else sqrt(2)) - (if i == 0 then 1e17 else sqrt(2)) | i, j : Range 2 |]',
     [[1, 1], [None, None]], 0),
    ('an exact zero times an irrational value', '[| [i == 2] * sqrt(2) + 1e17 + 1 - 1e17 | i, j : Range 2 |]',
     [[1, 1], [1, 1]], None),
    ('a sum over a binder whose irrational term is weighted 0',
     '[| sum k : Range 2. [k == 0] * (1e17 + 1) - [k == 0] * 1e17 + [k == 1] * 0 * pi | i, j : Unit |]', [[1]],
     None),
    ('a product of matrices whose irrational entries meet zeros',
     '[| [i == 0] * (1e17 + 1) + [i == 1] * sqrt(2) | i, j : Range 2 |] @ [| [i == 0 and j == 0] | i, j : Range 2 |] '
     '- [| [i == 0 and j == 0] * 1e17 | i, j : Range 2 |]', [[1, 0], [None, 0]], 'sqrt(2)'),
    ('a Kronecker product with an irrational factor beside an exact one',
     '[| [i == 0] + [i == 1] * sqrt(2) | i, j : Range 2 |] kron [| 1e17 + 1 - 1e17 | i, j : Unit |]',
     [[1, 1], [None, None]], 'sqrt(2)'),
]


@pytest.mark.parametrize('text, want, exact_where_inexact', [b[1:] for b in BESIDE], ids=[b[0] for b in BESIDE])
def test_an_exact_entry_stays_exact_beside_an_irrational_one(text, want, exact_where_inexact):
    matrix, inexact = with_doubles(text)
    assert inexact.tolist() == [[x is None for x in row] for row in want]
    for (r, c), x in np.ndenumerate(np.array(want, dtype=object)):
        if x is not None:
            assert matrix[r, c] == doubles([[x]])[0, 0], (r, c, matrix)
    strict = marble.evaluate(marble.check_source(text), {}).matrix
    for (row, column), expected in np.ndenumerate(np.array(want, dtype=object)):
        cell = strict[row, column]
        expected = exact_where_inexact if expected is None else expected
        if isinstance(expected, str):
            assert cell.rational() is None and cell.text() == expected, (row, column)
        else:
            assert cell.rational() == expected, (row, column, cell.text())


# ---------------------------------------------------------------- the branch cut and the sign of zero

@pytest.mark.parametrize('size', ['1/100000000000000', '1e-400', '0'], ids=['small', 'past a double', 'zero'])
@pytest.mark.parametrize('sign', [1, -1], ids=['above', 'below'])
def test_the_cut_side_is_read_from_the_exact_value(size, sign):
    """z = -1 + sign * size * i: sqrt, z^(1/2) and log take the side of the imaginary part's exact sign; an exactly 0
    imaginary part is on the upper side (the principal values)."""
    side = 1 if size == '0' else sign
    z = f'(-1 + {sign} * {size} * im)'
    for body in (f'sqrt{z}', f'{z}^0.5', f'{z}^(1/2)'):
        matrix, _ = with_doubles(f'[| {body} | i, j : Unit |]')
        assert np.sign(matrix[0, 0].imag) == side and abs(abs(matrix[0, 0].imag) - 1) < 1e-12, (body, matrix)
    matrix, _ = with_doubles(f'[| log{z} | i, j : Unit |]')
    assert abs(matrix[0, 0].imag - side * np.pi) < 1e-12, matrix


# (a program's value, its rational value by hand)
ROOTS = [('sqrt(-4)', (0, 2)), ('sqrt(9/4)', Fraction(3, 2)), ('sqrt(3 + 4 * im)', (2, 1)),
         ('sqrt(3 - 4 * im)', (2, -1)), ('sqrt(-3 + 4 * im)', (1, 2)), ('sqrt(-3 - 4 * im)', (1, -2)),
         ('sqrt(-2 * im)', (1, -1)), ('4^0.5', 2), ('(-4)^0.5', (0, 2)), ('8^(1/3)', 2),
         ('(9/4)^(3/2)', Fraction(27, 8)), ('4^(-0.5)', Fraction(1, 2)), ('(1/27)^(-2/3)', 9), ('0^0.5', 0),
         ('1^(1/7)', 1)]


@pytest.mark.parametrize('body, want', ROOTS, ids=[r[0] for r in ROOTS])
def test_a_rational_root_or_power_is_exact(body, want):
    assert_exactly(reference(f'[| {body} * 1e17 + 1 - 1e17 * {body} | i, j : Unit |]'), [[1]])
    assert_exactly(reference(f'[| {body} | i, j : Unit |]'), [[want]])
    cell = marble.evaluate(marble.check_source(f'[| {body} | i, j : Unit |]'), {}).matrix.item()
    assert tuple(part.rational() for part in cell.parts()) == (want if isinstance(want, tuple) else (want, 0))


class CountedDegree(int):
    """A root's degree that records the integer powers raised to it (or to it less one): the bits of the largest, in
    `largest`. A power past `guard` bits is refused before it is made, so that one without a bound fails the test
    instead of running."""

    def __new__(cls, degree: int, guard: int, largest=None):
        out = super().__new__(cls, degree)
        out.guard, out.largest = guard, largest if largest is not None else [0]
        return out

    def __sub__(self, other):
        return CountedDegree(int(self) - other, self.guard, self.largest)

    def __rpow__(self, base, mod=None):
        assert abs(base) <= 1 or int(self) * (abs(base).bit_length() - 1) + 1 <= self.guard, \
            f'a power of a {abs(base).bit_length()}-bit integer to {int(self)}: past {self.guard} bits'
        out = pow(base, int(self))
        self.largest[0] = max(self.largest[0], out.bit_length())
        return out


def counted(degree: int, n: int) -> CountedDegree:
    """The degree of a root of n, counted and guarded at 4 times n's size."""
    return CountedDegree(degree, 4 * n.bit_length() + 64)


# (n and the degree, as written; n, the degree, its root): no root of n >= 2 to a degree of n's bit length or more
# (2^degree > n), found before any power is made; below it, every power made is within twice n's size
ROOTS_OF_INTEGERS = [('2, 2^8', 2, 2 ** 8, None), ('2, 2^16', 2, 2 ** 16, None), ('2, 2^32', 2, 2 ** 32, None),
                     ('2, 2^100', 2, 2 ** 100, None), ('3^5, 2^100 + 1', 3 ** 5, 2 ** 100 + 1, None),
                     ('2^100, 101', 2 ** 100, 101, None), ('2^100, 100', 2 ** 100, 100, 2),
                     ('2^100 + 1, 100', 2 ** 100 + 1, 100, None), ('4, 2', 4, 2, 2), ('27, 3', 27, 3, 3),
                     ('3^300, 300', 3 ** 300, 300, 3), ('5^3000, 1000', 5 ** 3000, 1000, 125),
                     ('5^3000 + 1, 1000', 5 ** 3000 + 1, 1000, None), ('7^2000, 2', 7 ** 2000, 2, 7 ** 1000),
                     ('(2^53 + 1)^3, 3', (2 ** 53 + 1) ** 3, 3, 2 ** 53 + 1),  # a double's cube root misses it
                     ('(2^53 + 1)^3 + 1, 3', (2 ** 53 + 1) ** 3 + 1, 3, None),
                     ('(3^40 + 2)^7, 7', (3 ** 40 + 2) ** 7, 7, 3 ** 40 + 2)]


@pytest.mark.parametrize('n, degree, want', [r[1:] for r in ROOTS_OF_INTEGERS], ids=[r[0] for r in ROOTS_OF_INTEGERS])
def test_a_root_makes_no_power_past_twice_its_radicands_size(n, degree, want):
    degree = counted(degree, n)
    assert I.root(n, degree) == want
    largest = degree.largest[0]
    if degree >= n.bit_length():
        assert largest == 0, f'a power of {largest} bits was made where none is needed'
    assert largest <= 2 * n.bit_length() + 1, largest


@pytest.mark.parametrize('k', [8, 16, 32, 100])
def test_an_irrational_root_is_its_double_whatever_its_degree(monkeypatch, k):
    """2.0^(1 / 2^k): the exponent's denominator has k + 1 bits; no rational root, so the double main prints, marked,
    found without powering 2 to 2^k. Its neighbours with a rational root stay exact."""
    monkeypatch.setattr(I, 'root', lambda n, degree, root=I.root: root(n, counted(degree, n)))
    matrix, inexact = with_doubles(f'[| 2.0^(1.0 / 2^{k}) | i, j : Unit |]')
    assert inexact.tolist() == [[True]] and abs(matrix[0, 0] - np.exp(2.0 ** -k * np.log(2.0))) <= 1e-15, matrix
    for body, want in [('4^(1/2)', 2), ('27^(1/3)', 3), ('(1/4)^(3/2)', Fraction(1, 8)), ('(2^100)^(1/100)', 2)]:
        assert_exactly(reference(f'[| {body} | i, j : Unit |]'), [[want]])
    matrix, inexact = with_doubles('[| (2^100)^(1/101) | i, j : Unit |]')
    assert inexact.tolist() == [[True]] and abs(matrix[0, 0] - 2.0 ** (100 / 101)) <= 1e-12, matrix


@pytest.mark.parametrize('body', ['0 - 0.0', '-(0) * im', '(1 - 1) * (0 - im)', 'sqrt(-0.0)', '0 * (-1)'])
def test_an_exact_zero_has_no_sign(body):
    matrix = reference(f'[| {body} | i, j : Unit |]')
    assert matrix[0, 0] == 0 and not np.signbit(matrix[0, 0].real) and not np.signbit(matrix[0, 0].imag)


# ---------------------------------------------------------------- a product with a zero matrix

@pytest.mark.parametrize('large', ['2^1100 * 1.0', '2^1100 * im', '2^70 * 1.0', '2^1100 * (1 + im) / 3'])
@pytest.mark.parametrize('size', [1, 2])
def test_a_product_with_a_zero_matrix_is_exactly_zero(large, size):
    big = f'def H = [| {large} | i, j : Range {size} |]\ndef Z = [| 0 | i, j : Range {size} |]\n'
    zero = [[0] * size for _ in range(size)]
    for body in ('H @ Z', 'Z @ H', '0 * H', 'Z @ H @ H'):
        assert_exactly(reference(big + body), zero)
    assert_exactly(reference(big + 'H kron Z'), [[0] * size * size for _ in range(size * size)])
    one = f'def E = [| [i == 0 and j == 0] | i, j : Range {size} |]\n'
    if '2^70' in large:
        assert reference(big + one + 'H @ E')[0, 0] == 2.0 ** 70
    else:  # its entries are past a double: refused at the end, not an internal error
        assert refused(big + one + 'H @ E') == 'fe.float-range'


# ---------------------------------------------------------------- a decision on a number known only as a double

# (a divisor or a power's base known only as a double, and what becomes of it): one the exact layer decides is 0 takes
# the convention exactly (s / 0 = 0, 0^t = 0), as marble.evaluate; one it decides is not 0 but whose double underflows
# (exp(-1000)) is refused, since no double holds its quotient
ZERO_TESTS = [('[| 1 / exp(-1000) | i, j : Unit |]', 'fe.float-range'),
              ('[| 1 / (2.0^(-1100) * sqrt(2)) | i, j : Unit |]', 'fe.float-range'),
              ('[| 1 / (exp(-800) * exp(-800)) | i, j : Unit |]', 'fe.float-range'),
              ('[| 1 / (log(4) - 2 * log(2)) | i, j : Unit |]', [[0]]),
              ('[| (log(4) - 2 * log(2))^(1/2) | i, j : Unit |]', [[0]])]


@pytest.mark.parametrize('text, want', ZERO_TESTS, ids=[z[0] for z in ZERO_TESTS])
def test_a_zero_test_is_decided_exactly_never_by_a_double(text, want):
    """A divisor, or a power's base, known only as a double whose double is 0 or near it: whether it is 0 (and so
    whether s / 0 = 0 applies) is the exact layer's decision."""
    program = marble.check_source(text + '\n')
    if isinstance(want, str):
        with pytest.raises(MarbleError) as err:
            marble.evaluate_with_doubles(program, {}, {})
        assert err.value.site == want
        return
    den = marble.evaluate_with_doubles(program, {}, {})
    assert_exactly(den.matrix, want)
    assert not den.inexact.any() and Counter(den.hits) == Counter(marble.evaluate(program, {}).hits)


# (a power of an exact 0 to an exponent known only as a double, its matrix as main gives it, the entries marked as
# doubles): 0^0 = 1 where the exponent is 0, else 0, decided by the exact layer and exact; an entry whose exponent is
# not at a 0 base stays marked
ZERO_TO_A_DOUBLE = [('0^(log(4) - 2 * log(2))', 'Unit', [[1]], [[False]]),
                    ('0^(log(4) - 2 * log(2)) - 1/2', 'Unit', [[Fraction(1, 2)]], [[False]]),
                    ('0^(log(4) - 2 * log(2) + 1)', 'Unit', [[0]], [[False]]),
                    ('0^log(2)', 'Unit', [[0]], [[False]]),
                    ('0^(log(1 + 1/2^100))', 'Unit', [[0]], [[False]]),  # a positive log lost in a subtraction
                    ('i^(log(4) - 2 * log(2))', 'Range 2', [[1, 1], [1, 1]], [[False, False], [True, True]]),
                    ('i * 0^(log(4) - 2 * log(2))', 'Range 2', [[0, 0], [1, 1]], [[False, False], [False, False]])]


@pytest.mark.parametrize('body, shape, want, marked', ZERO_TO_A_DOUBLE, ids=[z[0] for z in ZERO_TO_A_DOUBLE])
def test_a_power_of_0_to_a_double_is_the_value_main_gives(body, shape, want, marked):
    text = f'[| {body} | i, j : {shape} |]'
    matrix, inexact = with_doubles(text)
    assert inexact.tolist() == marked and np.array_equal(matrix, doubles(want)), (matrix, inexact)
    strict = marble.evaluate(marble.check_source(text), {}).matrix
    assert [[cell.rational() for cell in row] for row in strict] == want


def strictly(text: str):
    """marble.evaluate's matrix, each part the double of its exact value, and its hits."""
    den = marble.evaluate(marble.check_source(text + '\n'), {})

    def part(p):
        q = p.rational()
        return float(q) if q is not None else float(p.display(17))
    return np.array([[complex(*(part(p) for p in cell.parts())) for cell in row] for row in den.matrix]), \
        Counter(den.hits)


# (a program, the entries left marked): each a discrete decision on an entry known only as a double, which the exact
# layer makes (a zero, so a convention reached and counted; a side of the cut; Re t < 0); four found by an audit
# first: a positive log lost in a subtraction then tested for 0, an exponential underflowed then taken for log 0,
# a side of the cut within a rounding of the real axis, and a perfect power its double's cube root missed
DECIDED = [
    ('[| 0^(log(1 + 1/2^100)) | i, j : Unit |]', [[False]]),
    ('[| log(exp(-1000)) | i, j : Unit |]', [[True]]),
    ('[| sqrt(-1 - im * pi / 10^14) | i, j : Unit |]', [[True]]),
    ('[| (9007199254740993^3)^(1/3) | i, j : Unit |]', [[False]]),
    ('[| log(-1 - im * pi / 10^14) | i, j : Unit |]', [[True]]),
    ('[| (-1 - im * pi / 10^14)^(1/2) | i, j : Unit |]', [[True]]),
    ('[| log(sqrt(2)^2 - 2) | i, j : Unit |]', [[False]]),
    ('[| (sqrt(2)^2 - 2)^(-pi) | i, j : Unit |]', [[False]]),
    ('[| (log(4) - 2 * log(2))^(-1) | i, j : Unit |]', [[False]]),
    ('[| phase(1, log(4) - 2 * log(2)) | i, j : Unit |]', [[False]]),
    ('[| sqrt(exp(im * pi)) | i, j : Unit |]', [[True]]),
    ('[| if i == j then 1 / (sqrt(2)^2 - 2) else 0 | i, j : Range 4 |]', [[False] * 4] * 4),
    ('[| [i == j] * (1 / (i + sqrt(3) - sqrt(3))) | i, j : Range 3 |]',
     [[False, False, False], [False, True, False], [False, False, True]]),
    ('[| sqrt(i - j - im * pi / 10^14) | i, j : Range 3 |]', [[True] * 3] * 3),
    ('[| log(i - j - im * (sqrt(2)^2 - 2)) | i, j : Range 3 |]',
     [[False, True, True], [True, False, True], [True, True, False]]),
    ('[| (i + sqrt(2) - sqrt(2))^(j - 1) | i, j : Range 3 |]',
     [[False, False, False], [True, False, True], [True, False, True]]),
    ('[| (i + sqrt(2) - sqrt(2))^(1/2 + j) | i, j : Range 3 |]', [[False] * 3, [True] * 3, [True] * 3]),
    ('[| phase(i, j + sqrt(2) - sqrt(2)) | i, j : Range 4 |]', [[False] * 4] + [[False] + [True] * 3] * 3),
    ('[| sum k : Range 3 . log(k + sqrt(2) - sqrt(2)) | i, j : Range 2 |]', [[True] * 2] * 2),
    ('(sqrt(2)^2 - 2) * [| 1 / i | i, j : Range 2 |]', [[False] * 2] * 2),
]


@pytest.mark.parametrize('text, marked', DECIDED, ids=[d[0] for d in DECIDED])
def test_a_decision_on_a_double_is_the_exact_layers(text, marked):
    """The matrix within a rounding of marble.evaluate's (the doubles carry the continuous value only), its counts of
    conventions reached equal, and an entry the decision makes rational exact."""
    den = marble.evaluate_with_doubles(marble.check_source(text + '\n'), {}, {})
    want, hits = strictly(text)
    assert den.inexact.tolist() == marked, den.inexact
    assert np.all(np.abs(den.matrix - want) <= 1e-12 * np.maximum(1, np.abs(want))), (den.matrix, want)
    assert Counter(den.hits) == hits, (den.hits, hits)


def number(term: str) -> C.Core:
    """A core number: a decimal literal, or exp, sqrt or pi of one ('exp 27', 'pi')."""
    if term == 'pi':
        return C.Pi(ty=C.VALUE)
    function, _, argument = term.rpartition(' ')
    literal = C.DecLit(Fraction(argument), ty=C.VALUE)
    return {'': literal, 'exp': C.Exp(literal, ty=C.VALUE), 'sqrt': C.Sqrt(literal, ty=C.VALUE)}[function]


# a core term that reads a number where an integer or a truth value is read (only core text writes one)
DECISIONS = [
    ('0 < exp(-100)', lambda: C.Bracket(C.Lt(number('0'), number('exp -100')), ty=C.VALUE)),
    ('floor(exp(27))', lambda: C.IBin('div', number('exp 27'), number('1'), ty=C.SCALAR_INDEX)),
    ('pi == 3.141592653589793', lambda: C.Bracket(C.Eq(number('pi'), number('3.141592653589793')), ty=C.VALUE)),
    ('sqrt(2) <= 1.4142135623730951',
     lambda: C.Bracket(C.Le(number('sqrt 2'), number('1.4142135623730951')), ty=C.VALUE)),
    ('exp(1) mod 1', lambda: C.VBin('mod', number('exp 1'), number('1'), ty=C.VALUE)),
]


@pytest.mark.parametrize('term', [d[1] for d in DECISIONS], ids=[d[0] for d in DECISIONS])
def test_a_floor_or_a_comparison_only_a_double_could_decide_is_refused(term):
    evaluator = Evaluator(SimpleNamespace(tables=[]), {}, {})
    with pytest.raises(MarbleError) as err:
        evaluator.scalar(term(), {})
    assert err.value.site == 'fe.undecided-number'


# ---------------------------------------------------------------- the representation's checks

def test_a_denominator_is_positive_and_an_integer_grid_within_its_storage():
    with pytest.raises(ValueError):
        ComplexRationals(1, 0, -2)
    with pytest.raises(ValueError):
        ComplexRationals(1, 0, 0)
    q = ComplexRationals.of_integers(np.array([-2 ** 63], dtype=np.int64))
    assert (-q).doubles().tolist() == [2.0 ** 63]


def total_bits(*parts) -> int:
    """The bits integer grids hold: the sum of their entries' bit lengths."""
    return sum(abs(int(v)).bit_length() for part in parts for v in np.asarray(part, dtype=object).flat)


def fractions_of(x: ComplexRationals) -> list:
    r, _, d = (np.broadcast_to(np.asarray(p, dtype=object), x.shape) for p in x.parts())
    return [[Fraction(int(r[a, b]), int(d[a, b])) for b in range(x.shape[1])] for a in range(x.shape[0])]


@pytest.mark.parametrize('side', [4, 8, 16, 32])
def test_a_matrix_product_holds_a_bounded_multiple_of_its_factors_and_its_value(monkeypatch, side):
    """A @ I is A, each entry over its own denominator (distinct primes, P2-05), and no integer grid the product makes
    on the way holds more than a few times the bits of its factors and its value: one denominator for a row of
    distinct primes would grow every numerator by all of them, cubic storage. A @ J (J all ones) is a value as large,
    each entry the sum of its row."""
    largest = [0]

    def counted(made):
        def count(*args):
            out = made(*args)
            largest[0] = max(largest[0], total_bits(out))
            return out
        return count
    for name in ('times', 'plus', 'matrix_product'):
        monkeypatch.setattr(I, name, counted(getattr(I, name)))
    primes, n = [], 2
    while len(primes) < side * side:
        if all(n % p for p in primes if p * p <= n):
            primes.append(n)
        n += 1
    a = ComplexRationals(np.ones((side, side), dtype=np.int64), 0, np.array(primes, dtype=np.int64).reshape(side, side))
    rows = fractions_of(a)
    for b, want in [(np.eye(side, dtype=np.int64), rows), (np.ones((side, side), dtype=np.int64),
                                                           [[sum(row)] * side for row in rows])]:
        b = ComplexRationals(b)
        largest[0] = 0
        product = a @ b
        assert fractions_of(product) == want and (want != rows or product.bits() == a.bits())
        held = total_bits(*a.parts(), *b.parts(), *product.parts())
        assert largest[0] <= 4 * held, f'an integer grid of {largest[0]} bits for factors and value of {held}'
