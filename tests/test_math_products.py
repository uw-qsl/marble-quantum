"""A product of two polynomials (math/lib/Product.cpp's multiply) is their product, whichever way it is made.

The oracle is evaluation with Python's fractions at integer points of the domain: each side's value comes from the
description it was written from, never from the library; the product's from its terms as the library returns them
(Poly.terms, Poly.symbol), read by this file's own evaluator. No decision of the library's is shared with it.

The pairs are drawn way by way, so that each way multiply takes is tried on purpose:
- over one denominator: several terms on each side, no power of a prime, a fraction (in a scalar and in an index value);
- by base: several terms on each side, a scalar value, powers of 2 and 3 (and of 6, which is both) with constants in
  their exponents, near (like terms merge) and far apart (they stay apart), with integer coefficients or with fractions
  whose denominators have a part in a prime of the powers;
- by base over one denominator: the same with every denominator prime to every prime of the powers;
- powers that cancel: 2^(n + c) times 2^(-n + d), whose pair is the number 2^(c + d), beside pairs that do not cancel;
- the general loop: one term on a side, an index value with powers, integers without powers.
Each case also checks that its sides, as the library reads them, do take the way it was drawn for (`way`).

Beside the values, the laws the library promises of ids: a product is one id in either order (its memo is keyed by the
unordered pair of its sides, so the order must not matter); and where every constant of the exponents is near every
other (so that like terms always merge into one form: a value equal through far constants may have two, ids equal is
sound, not complete), one id however the product is associated or distributed, and the id of the sum of one side's
terms' products, each made by the general loop.

Then the work: on ladders of term counts a product's work grows no faster than its pairs of terms, for each new way,
and it does not grow with the size of its exponents' constants. Work is tests/work_measure.py's: the compiler's count
in the measure build, else the meter's steps."""
from fractions import Fraction
from math import gcd, lcm

import pytest
from hypothesis import example, given, strategies as st

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import growth_targets
from marble_quantum._native import math, measure

DOMAIN = 'n >= 1, m >= 1'
# Points of the domain. A constant of 200 in an exponent, or 2^(-n), is exact as a fraction.
POINTS = ({'n': 1, 'm': 1}, {'n': 2, 'm': 3}, {'n': 5, 'm': 2}, {'n': 9, 'm': 7})

# A side is a tuple of terms; a term is (coefficient, degree in n, degree in m, powers), and a power is
# (base, coefficient of n, coefficient of m, constant): base^(a·n + b·m + c), its base 2, 3 or 6.


def value(side, point):
    """A side's value at `point`, from its description."""
    total = Fraction(0)
    for coefficient, n_degree, m_degree, powers in side:
        term = coefficient * Fraction(point['n']) ** n_degree * Fraction(point['m']) ** m_degree
        for base, a, b, c in powers:
            term *= Fraction(base) ** (a * point['n'] + b * point['m'] + c)
        total += term
    return total


def text(side):
    """A side in the library's text syntax, as written (8 * 2^n, not 2^(n + 3))."""
    def term_text(term):
        coefficient, n_degree, m_degree, powers = term
        factors = [f'({coefficient})']
        factors += [f'n^{n_degree}'] if n_degree else []
        factors += [f'm^{m_degree}'] if m_degree else []
        factors += [f'{base}^(({a}) * n + ({b}) * m + ({c}))' for base, a, b, c in powers]
        return ' * '.join(factors)
    return ' + '.join(term_text(term) for term in side)


def read(ctx, side, sort):
    poly = ctx.parse(text(side), sort)
    assert not isinstance(poly, math.Error), (text(side), poly)
    return poly


def library_value(poly, point):
    """The value of a polynomial the library returned, from its terms."""
    total = Fraction(0)
    for coefficient, factors in poly.terms():
        term = Fraction(coefficient)
        for symbol, exponent in factors:
            term *= symbol_value(symbol.symbol, point) ** exponent
        total += term
    return total


def symbol_value(symbol, point):
    if symbol[0] == 'param':
        return Fraction(point[symbol[1]])
    if symbol[0] == 'power':
        exponent = library_value(symbol[2], point)
        assert exponent.denominator == 1, symbol
        base = symbol[1] if isinstance(symbol[1], int) else point[symbol[1]]
        return Fraction(base) ** int(exponent)
    raise AssertionError(f'a symbol these polynomials cannot have: {symbol}')


# ---------------------------------------------------------------------------------------------- the way taken


def prime_power_bases(poly):
    """The primes `poly` has a power of whose exponent is not a number."""
    return {symbol.symbol[1] for _, factors in poly.terms() for symbol, _ in factors
            if symbol.symbol[0] == 'power' and isinstance(symbol.symbol[1], int) and not symbol.symbol[2].is_constant()}


def common_denominator(*polys):
    return lcm(*(Fraction(coefficient).denominator for poly in polys for coefficient, _ in poly.terms()))


def way(a, b):
    """The way multiply takes for a * b, read from the sides as the library holds them (Product.cpp's dispatch, as its
    comments state it): for this file's coverage only, never its oracle."""
    if len(a.terms()) < 2 or len(b.terms()) < 2:
        return 'general loop'
    primes = prime_power_bases(a) | prime_power_bases(b)
    denominator = common_denominator(a, b)
    if primes:
        if a.sort == 'index' and b.sort == 'index':
            return 'general loop'
        if denominator == 1 or any(denominator % p == 0 for p in primes):
            return 'by base'
        return 'by base over one denominator'
    return 'over one denominator' if denominator != 1 else 'general loop'


# ---------------------------------------------------------------------------------------------- the pairs

NUMERATORS = (1, 1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 24, 2**40 + 1, 3**20)
SMALL_NUMERATORS = (1, 2, 3, 4, 5, 6, 7, 8, 9)
ANY_DENOMINATORS = (1, 1, 2, 3, 4, 6, 7, 9, 12, 30, 2**10, 10**6 + 3)
NEAR = st.integers(-6, 10)
FAR = st.sampled_from((-100, -70, 60, 64, 65, 66, 100, 130, 200))
SOME = st.integers(2, 6)
MANY = st.integers(7, 9)


@st.composite
def coefficients(draw, numerators=NUMERATORS, denominators=(1,)):
    sign = draw(st.sampled_from((1, -1)))
    return Fraction(sign * draw(st.sampled_from(numerators)), draw(st.sampled_from(denominators)))


@st.composite
def fractions(draw, denominators):
    """A fraction whose denominator is one of `denominators`, its numerator prime to it (never reduced away)."""
    denominator = draw(st.sampled_from(denominators))
    numerator = draw(st.sampled_from([k for k in NUMERATORS if gcd(k, denominator) == 1]))
    return Fraction(draw(st.sampled_from((1, -1))) * numerator, denominator)


@st.composite
def prime_powers(draw, bases, constants, n_coefficients=(1, 1, 2), m_coefficients=(0, 0, 1)):
    """One or two powers, of distinct bases."""
    chosen = draw(st.lists(st.sampled_from(bases), min_size=1, max_size=2, unique=True))
    return tuple((base, draw(st.sampled_from(n_coefficients)), draw(st.sampled_from(m_coefficients)), draw(constants))
                 for base in chosen)


@st.composite
def sides(draw, count, coefficient, powers, fraction=None, fraction_powers=None):
    """Terms of distinct degrees in n and m, so that no two of a side are like terms. `fraction`, if given, is the
    first term's coefficient (a side with a fraction for certain), and `fraction_powers` that term's powers: a scalar
    term gives its coefficient's part in a prime to its own power of that prime (1/2 * 2^n is 2^(n - 1)), so a
    denominator stays in a prime of the powers only on a term without that prime's power."""
    k = draw(count)
    degrees = draw(st.lists(st.tuples(st.integers(0, 3), st.integers(0, 2)), min_size=k, max_size=k, unique=True))
    terms = [(draw(coefficient), n, m, draw(powers)) for n, m in degrees]
    if fraction is not None:
        first_powers = terms[0][3] if fraction_powers is None else draw(fraction_powers)
        terms[0] = (draw(fraction), terms[0][1], terms[0][2], first_powers)
    return tuple(terms)


@st.composite
def index_fractions(draw):
    """An index value with fractions: a sum of h·n^(a + 1)·m^b·(n + 1)/2 for distinct (a, b), h odd, and a number."""
    out = []
    for a, b in draw(st.lists(st.tuples(st.integers(0, 2), st.integers(0, 1)), min_size=1, max_size=3, unique=True)):
        half = Fraction(draw(st.sampled_from((1, 3, 5, -1, -3))), 2)
        out += [(half, a + 2, b, ()), (half, a + 1, b, ())]
    return tuple(out) + ((Fraction(draw(st.integers(-4, 4))), 0, 0, ()),)


def pair(x, y, sort='scalar'):
    return st.tuples(st.just(sort), x, y)


NONE = st.just(())
ALL = prime_powers((2, 3, 6), NEAR)
ALL_FAR = prime_powers((2, 3, 6), st.one_of(NEAR, FAR))
TWOS = prime_powers((2,), st.one_of(NEAR, FAR))
THREES = prime_powers((3,), st.one_of(NEAR, FAR))
FRACTION = fractions(ANY_DENOMINATORS[2:])
ANY = coefficients(denominators=ANY_DENOMINATORS)
INTEGER = coefficients()

# Each way's pairs, and the way each must take.
CASES = {
    'over one denominator': (pair(sides(SOME, ANY, NONE, FRACTION), sides(SOME, ANY, NONE)), {'over one denominator'}),
    'over one denominator, many terms': (pair(sides(MANY, ANY, NONE, FRACTION), sides(MANY, ANY, NONE)),
                                         {'over one denominator'}),
    'over one denominator, index': (pair(index_fractions(), index_fractions(), 'index'), {'over one denominator'}),
    'by base': (pair(sides(SOME, INTEGER, ALL), sides(SOME, INTEGER, ALL)), {'by base'}),
    'by base, many terms': (pair(sides(MANY, INTEGER, ALL), sides(MANY, INTEGER, ALL)), {'by base'}),
    'by base, far constants': (pair(sides(SOME, ANY, ALL_FAR), sides(SOME, ANY, ALL_FAR)),
                               {'by base', 'by base over one denominator'}),
    'by base, a denominator in a prime of the powers': (
        pair(sides(SOME, ANY, TWOS, fractions((2, 4, 6, 12, 2**10)), st.one_of(NONE, THREES)),
             sides(SOME, ANY, TWOS)),
        {'by base'}),
    'by base over one denominator, powers of 2': (
        pair(sides(SOME, coefficients(denominators=(1, 3, 5, 7, 9, 15, 105, 10**6 + 3)), TWOS,
                   fractions((3, 5, 7, 9, 15, 105, 10**6 + 3))),
             sides(SOME, coefficients(denominators=(1, 3, 5, 7)), TWOS)),
        {'by base over one denominator'}),
    'by base over one denominator, powers of 3': (
        pair(sides(SOME, coefficients(denominators=(1, 2, 4, 5, 7, 2**10)), THREES,
                   fractions((2, 4, 5, 7, 2**10))),
             sides(SOME, coefficients(denominators=(1, 2, 5)), THREES)),
        {'by base over one denominator'}),
    'powers that cancel': (
        pair(sides(SOME, ANY, prime_powers((2, 3), st.one_of(NEAR, FAR), (1,), (0,))),
             sides(SOME, ANY, prime_powers((2, 3), st.one_of(NEAR, FAR), (-1, -1, 1), (0,)))),
        {'by base', 'by base over one denominator'}),
    'one term on a side': (st.one_of(pair(sides(st.just(1), ANY, ALL_FAR), sides(SOME, ANY, ALL_FAR)),
                                     pair(sides(SOME, ANY, ALL_FAR), sides(st.just(1), ANY, ALL_FAR))),
                           {'general loop'}),
    'index with powers': (pair(sides(SOME, INTEGER, prime_powers((2, 3), st.integers(-1, 10), (1, 2), (0, 1))),
                               sides(SOME, INTEGER, prime_powers((2, 3), st.integers(-1, 10), (1, 2), (0, 1))),
                               'index'),
                          {'general loop'}),
    'integers without powers': (pair(sides(SOME, INTEGER, NONE), sides(SOME, INTEGER, NONE)), {'general loop'}),
}


@st.composite
def cases(draw):
    name = draw(st.sampled_from(sorted(CASES)))
    sort, x, y = draw(CASES[name][0])
    return name, sort, x, y


ONE = Fraction(1)


@given(cases())
# 2^(n + 3) times 2^(-n + 1): the number 16, and like terms beside it
@example(('powers that cancel', 'scalar', ((ONE, 0, 0, ((2, 1, 0, 3),)), (Fraction(3), 0, 1, ())),
          ((ONE, 0, 0, ((2, -1, 0, 1),)), (Fraction(5), 1, 0, ()))))
# 2^(n + 100) + 2^n: far constants, two terms of one base on one side
@example(('by base, far constants', 'scalar', ((ONE, 0, 0, ((2, 1, 0, 100),)), (ONE, 0, 0, ((2, 1, 0, 0),))),
          ((ONE, 0, 0, ((2, 1, 0, 0),)), (ONE, 0, 0, ()))))
# 1/2 next to a power of 2: the denominator has a part in the power's prime
@example(('by base, a denominator in a prime of the powers', 'scalar',
          ((Fraction(1, 2), 1, 0, ()), (ONE, 0, 0, ((2, 1, 0, 0),))),
          ((Fraction(1, 4), 0, 1, ()), (Fraction(3), 0, 0, ((2, 1, 0, 0),)))))
def test_a_product_is_the_product_of_its_sides_values(case):
    name, sort, x, y = case
    ctx = math.Context(math.Domain.parse(DOMAIN))
    a, b = read(ctx, x, sort), read(ctx, y, sort)
    assert way(a, b) in CASES[name][1], (name, str(a), str(b), way(a, b))
    product = a * b
    assert not isinstance(product, math.Error), (name, str(a), str(b), product)
    assert product.sort == sort, (name, product.sort)
    for point in POINTS:
        assert library_value(product, point) == value(x, point) * value(y, point), (
            name, text(x), text(y), str(product), point)
    # either order, one id: a fresh Context, whose memo has no product, multiplies b by a
    other = math.Context(math.Domain.parse(DOMAIN))
    assert str(read(other, y, sort) * read(other, x, sort)) == str(product), (name, text(x), text(y))


# Every constant of every exponent in [0, 4] and small coefficients: the totals of a term's powers (constant and the
# coefficient's part in the prime) of a product of three such sides lie within 64 of one another, so like terms always
# merge into one term, and a value has one form.
SMALL = coefficients(SMALL_NUMERATORS, (1, 1, 2, 3, 4, 6))
NEAR_POWERS = prime_powers((2, 3, 6), st.integers(0, 4), (1, -1, 2), (0, 1))


@st.composite
def near_triples(draw):
    count = draw(st.sampled_from((st.just(1), SOME, MANY)))
    powers = draw(st.sampled_from((NONE, NEAR_POWERS)))
    return tuple(draw(sides(count, SMALL, powers)) for _ in range(3))


@given(near_triples())
def test_where_every_constant_is_near_a_product_has_one_form(case):
    x, y, z = case
    ctx = math.Context(math.Domain.parse(DOMAIN))
    a, b, c = (read(ctx, side, 'scalar') for side in case)
    ab = a * b
    assert (a * b) * c == a * (b * c), (text(x), text(y), text(z))
    assert a * (b + c) == ab + a * c, (text(x), text(y), text(z))
    # a term of a at a time: one term on a side, the general loop
    assert ctx.sum([read(ctx, (term,), 'scalar') * b for term in x]) == ab, (text(x), text(y))


# ---------------------------------------------------------------------------------------------- the work

COUNTS = measure.counts()  # the measure build: the compiler's count, else the meter's steps (tests/work_measure.py)
LADDER = (8, 16, 32, 64)
# Linear in the pairs of terms, with the log of sorting the product's terms and slack: P log P reads 1.13 over the
# ladder's upper half; a scan of a side for each pair, 1.5.
PAIRS_ORDER = 1.25


def product_work(x, y, sort='scalar'):
    """The work of x * y alone, on a Context that holds both."""
    ctx = math.Context(math.Domain.parse(DOMAIN))
    a, b = ctx.parse(x, sort), ctx.parse(y, sort)
    assert not isinstance(a, math.Error) and not isinstance(b, math.Error), (a, b)
    start = measure.count() if COUNTS else ctx.work_spent
    product = a * b
    assert not isinstance(product, math.Error), product
    return measure.count() - start if COUNTS else ctx.work_spent - start


def ladder_side(k, variable, power=None, denominators=(1,)):
    """k terms (2i + 1)/d · variable^i · power(i), each of its own degree."""
    return ' + '.join(f'({Fraction(2 * i + 1, denominators[i % len(denominators)])}) * {variable}^{i}'
                      + (f' * {power(i)}' if power else '') for i in range(k))


SHAPES = {
    # one variable on both sides: products of like bases, merged
    'by base, near constants': lambda k: (ladder_side(k, 'n', lambda i: f'2^(n + {i % 5})'),
                                          ladder_side(k, 'n', lambda j: f'2^(n + {2 * (j % 3)})')),
    'by base, far constants': lambda k: (ladder_side(k, 'n', lambda i: f'2^(n + {70 * i})'),
                                         ladder_side(k, 'n', lambda j: f'2^(n + {2 * (j % 3)})')),
    # every term of x of one base, 2^n, its constants far apart: the bases are multiplied once for each of y's
    'by base, one base on a side': lambda k: (' + '.join(f'({2 * i + 1}) * 2^(n + {100 * i})' for i in range(k)),
                                              ladder_side(k, 'n', lambda j: f'2^(n + {2 * (j % 3)})')),
    'by base, powers of 2 and 3': lambda k: (ladder_side(k, 'n', lambda i: f'6^(n + {i % 4})'),
                                             ladder_side(k, 'n', lambda j: f'3^(n + {j % 3}) * 2^(m + 1)')),
    'by base over one denominator': lambda k: (ladder_side(k, 'n', lambda i: f'2^(n + {i % 5})', (3, 5, 7)),
                                               ladder_side(k, 'n', lambda j: f'2^(n + {2 * (j % 3)})', (5, 3))),
    'over one denominator, like terms': lambda k: (ladder_side(k, 'n', denominators=(2, 3, 4, 6)),
                                                   ladder_side(k, 'n', denominators=(3, 5))),
    'over one denominator, no like terms': lambda k: (ladder_side(k, 'n', denominators=(2, 3, 4, 6)),
                                                      ladder_side(k, 'm', denominators=(3, 5))),
}


@pytest.mark.parametrize('shape', sorted(SHAPES))
def test_a_products_work_grows_with_its_pairs_of_terms(shape):
    """k terms times k terms: the order of the work in the k² pairs, over the ladder's upper half, at most linear with
    a sort's log; and the work rises with k (something is charged)."""
    works = [product_work(*SHAPES[shape](k)) for k in LADDER]
    assert all(a < b for a, b in zip(works, works[1:])), works
    order = growth_targets.order([(k * k, w) for k, w in zip(LADDER, works)])
    assert order is not None and order <= PAIRS_ORDER, (shape, works, order)


def test_an_index_products_work_over_one_denominator_grows_with_its_pairs_of_terms():
    """The same in an index value: k terms (2i + 1)·n^(i + 1)·(n + 1)/2 times k of m."""
    def side(k, variable):
        return ' + '.join(f'{2 * i + 1} * {variable}^{i} * ({variable} + 1) * {variable} / 2' for i in range(k))
    works = [product_work(side(k, 'n'), side(k, 'm'), 'index') for k in LADDER]
    order = growth_targets.order([(k * k, w) for k, w in zip(LADDER, works)])
    assert order is not None and order <= PAIRS_ORDER, (works, order)


def test_a_products_work_does_not_grow_with_its_exponents_constants():
    """A product by base adds its pairs' shifts as integers: constants of 2 limbs and of one cost about alike (at most
    a half more), where a power written out would cost its constant's value in bits."""
    def shape(scale):
        return (' + '.join(f'({2 * i + 1}) * n^{i} * 2^(n + {scale * i})' for i in range(16)),
                ladder_side(16, 'n', lambda j: f'2^(n + {scale * (j % 3)})'))
    small, large = product_work(*shape(100)), product_work(*shape(10**30))
    assert large <= 1.5 * small, (small, large)


# A side whose denominators share nothing has a common denominator as long as all of them together: over it every
# numerator would be that long. Such a side's pairs stay fractions (Product.cpp's over_one_denominator), so the
# product's work stays in its pairs of terms, as it was before a product was ever made over one denominator.
ODD_PRIMES = [p for p in range(3, 2000) if all(p % q for q in range(2, int(p ** 0.5) + 1))]


def coprime_side(k, variable, power=''):
    return ' + '.join(f'(1/{ODD_PRIMES[i]}) * {variable}^{i + 1}{power}' for i in range(k))


@pytest.mark.parametrize('power', ['', ' * 2^(n + 1)'], ids=['without powers', 'with powers of 2'])
def test_a_side_of_denominators_that_share_nothing_costs_its_terms(power):
    """k terms n^i / p_i, p_i the i-th odd prime, times n + 1 (and times 2^n + 1): 2k pairs, and work linear in k.
    Over one common denominator this read order 2.5 and was refused at the default budget from a few thousand terms."""
    other = '2^n + 1' if power else 'n + 1'
    ladder = (32, 64, 128, 256)
    works = [product_work(coprime_side(k, 'n', power), other) for k in ladder]
    order = growth_targets.order(list(zip(ladder, works)))
    assert order is not None and order <= growth_targets.LINEAR_ORDER, (works, order)


def test_two_sides_of_denominators_that_share_nothing_cost_their_pairs():
    """k terms n^i / p_i times k terms m^j / p_j: k² pairs, none alike."""
    ladder = (16, 32, 64, 128)
    works = [product_work(coprime_side(k, 'n'), coprime_side(k, 'm')) for k in ladder]
    order = growth_targets.order([(k * k, w) for k, w in zip(ladder, works)])
    assert order is not None and order <= PAIRS_ORDER, (works, order)
