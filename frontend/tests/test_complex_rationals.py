"""The denotation's exact numbers (marble.semantics.complex_rationals) against Python's Fractions, value by value: each
operation on grids whose numerators and denominators sit at int64's edges (2^31, 2^62, 2^63) as well as small, so that
the move from int64 to Python integers and back is exercised by every operation."""
import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from marble_quantum.semantics.complex_rationals import ComplexRationals
from marble_quantum.diagnostics import MarbleError
from marble_quantum.limits import MAX_BITS
from marble_quantum.semantics.integer_arithmetic import narrow

EDGES = [0, 1, 2, 3, 7, 2 ** 31 - 1, 2 ** 31, 2 ** 53 + 1, 2 ** 62 - 1, 2 ** 62, 2 ** 62 + 1, 2 ** 63, 3 ** 50]
numerators = st.one_of(st.integers(-20, 20), st.sampled_from(EDGES).flatmap(lambda m: st.sampled_from([m, -m])))
denominators = st.one_of(st.integers(1, 12), st.sampled_from([e for e in EDGES if e > 0]))
gaussian = st.tuples(numerators, numerators, denominators).map(lambda t: (Fraction(t[0], t[2]), Fraction(t[1], t[2])))


def grid(values: list, shape=None) -> ComplexRationals:
    """Gaussian rationals (re, im) as one ComplexRationals, each over its own denominator."""
    common = [math.lcm(re.denominator, im.denominator) for re, im in values]
    parts = [[re.numerator * (d // re.denominator) for (re, _), d in zip(values, common)],
             [im.numerator * (d // im.denominator) for (_, im), d in zip(values, common)], common]
    shape = shape or (len(values),)
    return ComplexRationals(*(narrow(np.array(p, dtype=object).reshape(shape)) for p in parts))


def elements(x: ComplexRationals) -> list:
    r, i, d = (np.broadcast_to(np.asarray(p, dtype=object), x.shape).ravel() for p in x.parts())
    assert all(int(v) > 0 for v in d), 'a denominator is positive'
    return [(Fraction(int(a), int(c)), Fraction(int(b), int(c))) for a, b, c in zip(r, i, d)]


def times(a, b):
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def reciprocal(a):
    norm = a[0] ** 2 + a[1] ** 2
    return (Fraction(0), Fraction(0)) if norm == 0 else (a[0] / norm, -a[1] / norm)


def power(a, k):
    out, base = (Fraction(1), Fraction(0)), a if k >= 0 else reciprocal(a)
    for _ in range(abs(k)):
        out = times(out, base)
    return out


pairs = st.integers(1, 5).flatmap(lambda n: st.tuples(st.lists(gaussian, min_size=n, max_size=n),
                                                       st.lists(gaussian, min_size=n, max_size=n)))


@settings(max_examples=300, deadline=None)
@given(pairs)
def test_arithmetic_is_the_fractions(pair):
    a, b = pair
    x, y = grid(a), grid(b)
    assert elements(x + y) == [(p[0] + q[0], p[1] + q[1]) for p, q in zip(a, b)]
    assert elements(x - y) == [(p[0] - q[0], p[1] - q[1]) for p, q in zip(a, b)]
    assert elements(-x) == [(-p[0], -p[1]) for p in a]
    assert elements(x.conj()) == [(p[0], -p[1]) for p in a]
    assert elements(x * y) == [times(p, q) for p, q in zip(a, b)]
    assert elements(x.divided_by(y)) == [times(p, reciprocal(q)) for p, q in zip(a, b)]  # s / 0 = 0
    assert list(np.broadcast_to(x.equals(y), x.shape)) == [p == q for p, q in zip(a, b)]
    assert list(np.broadcast_to(x.real_less(y), x.shape)) == [p[0] < q[0] for p, q in zip(a, b)]
    assert list(np.broadcast_to(x.real_less(y, or_equal=True), x.shape)) == [p[0] <= q[0] for p, q in zip(a, b)]
    assert list(np.broadcast_to(x.is_zero(), x.shape)) == [p == (0, 0) for p in a]
    assert list(np.broadcast_to(x.floor_of_real(), x.shape)) == [math.floor(p[0]) for p in a]
    assert list(np.broadcast_to(x.is_integer(), x.shape)) == [p[1] == 0 and p[0].denominator == 1 for p in a]
    mask = np.array([k % 2 == 0 for k in range(len(a))])
    assert elements(ComplexRationals.select(mask, x, y)) == [p if k % 2 == 0 else q
                                                            for k, (p, q) in enumerate(zip(a, b))]


@settings(max_examples=300, deadline=None)
@given(pairs)
def test_doubles_are_the_nearest(pair):
    a, _ = pair
    try:
        got = grid(a).doubles()
    except MarbleError:  # a value past a double's range
        assert any(abs(p[0]) > 2 ** 1023 or abs(p[1]) > 2 ** 1023 for p in a)
        return
    assert list(got) == [complex(float(p[0]), float(p[1])) for p in a]


@settings(max_examples=200, deadline=None)
@given(st.lists(gaussian, min_size=1, max_size=4), st.lists(st.integers(-3, 3), min_size=1, max_size=1))
def test_integer_powers_are_the_fractions(values, exponents):
    x = grid(values)
    k = exponents[0]
    got = x.power(k)
    assert elements(got) == [power(p, k) for p in values]
    by_point = x.power(np.array([k] * len(values)))
    assert elements(by_point) == [power(p, k) for p in values]


@pytest.mark.parametrize('unit', [(1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)])
@pytest.mark.parametrize('k', [0, 1, 2, 3, 4, 5, -1, -2, -5, 2 ** 70, -(2 ** 70) - 1])
def test_powers_of_units_take_no_steps_per_bit(unit, k):
    """±1, ±i and 0 to any power, however large: x^4 = 1 (0^k = 0 for k != 0)."""
    x = grid([(Fraction(unit[0]), Fraction(unit[1]))])
    want = (1, 0) if k == 0 else (0, 0) if unit == (0, 0) else power(unit, (k - 1) % 4 + 1)
    assert elements(x.power(k)) == [want]


@pytest.mark.parametrize('base, k', [((3, 0), MAX_BITS), ((Fraction(1, 3), 0), -MAX_BITS),
                                     ((Fraction(1, 3), 1), MAX_BITS)])
def test_a_power_past_max_bits_is_refused(base, k):
    """Refused where a part passes MAX_BITS bits on the way, never a double: 3^41000 has 64,983 bits and is exact."""
    with pytest.raises(MarbleError) as err:
        grid([(Fraction(base[0]), Fraction(base[1]))]).power(k)
    assert err.value.site == 'fe.bits'


def test_a_power_within_max_bits_is_exact():
    assert elements(grid([(Fraction(3), Fraction(0))]).power(41000)) == [(Fraction(3 ** 41000), 0)]
    assert elements(grid([(Fraction(1, 2), Fraction(0))]).power(-65535)) == [(Fraction(2 ** 65535), 0)]


@settings(max_examples=150, deadline=None)
@given(st.integers(1, 6).flatmap(lambda n: st.lists(gaussian, min_size=n, max_size=n)))
def test_sums_and_products_along_an_axis(values):
    x = grid(values)
    total = (sum(p[0] for p in values), sum(p[1] for p in values))
    assert elements(x.sum_along_first_axis()) == [total]
    product = x.product_along_first_axis()
    if product is not None:
        want = (Fraction(1), Fraction(0))
        for p in values:
            want = times(want, p)
        assert elements(product) == [want]


matrices = st.tuples(st.integers(1, 3), st.integers(1, 3), st.integers(1, 3)).flatmap(
    lambda s: st.tuples(st.just(s), st.lists(gaussian, min_size=s[0] * s[1], max_size=s[0] * s[1]),
                        st.lists(gaussian, min_size=s[1] * s[2], max_size=s[1] * s[2])))


@settings(max_examples=200, deadline=None)
@given(matrices)
def test_matrix_products_are_the_fractions(case):
    (m, n, p), a, b = case
    x, y = grid(a, (m, n)), grid(b, (n, p))
    want = []
    for r in range(m):
        for c in range(p):
            entry = (Fraction(0), Fraction(0))
            for k in range(n):
                q = times(a[r * n + k], b[k * p + c])
                entry = (entry[0] + q[0], entry[1] + q[1])
            want.append(entry)
    assert elements(x @ y) == want
    kron = x.kron(y)
    assert kron.shape == (m * n, n * p)
    assert elements(kron) == [times(a[(r // n) * n + c // p], b[(r % n) * p + c % p])
                              for r in range(m * n) for c in range(n * p)]
    assert elements(x.T) == [a[r * n + c] for c in range(n) for r in range(m)]


@pytest.mark.parametrize('denominator', [3, np.array([[2], [3]])], ids=['one denominator', 'one per value'])
def test_an_empty_axis_sums_to_0_and_multiplies_to_1(denominator):
    empty = ComplexRationals(np.zeros((0, 2, 1), dtype=np.int64), 0, denominator).broadcast_to((0, 2, 1))
    assert elements(empty.sum_along_first_axis()) == [(0, 0), (0, 0)]
    assert elements(empty.product_along_first_axis()) == [(1, 0), (1, 0)]
