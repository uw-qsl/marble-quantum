"""Phases and signs of a polynomial in the indices: each must avoid the entry loader's per-value loader, its
values tabulated, where no character construction reads it: a multiplier the transform does not take
(phase(3·i·j, N), phase(n·i·j, N): a unit mod N only where decided), a modulus that is not the side's extent
(phase(2·i·j, 2·N), (−1)^(i·j), the modulus 2), a row wider than the modulus (phase(k·j, N) on Range 2N), a degree past
2 (phase(i·i·j, N)). The phase polynomial class of the diagonal reads phase(P(x), M) and (−1)^P(x) for P any
polynomial in the components with closed coefficients (PhasePolynomial.h), so the entry loader's diagonal of any
such phase is built: efficient, α = √(R·C). Each headline efficient at 2^100 and its circuit the matrix at small
sizes."""
import re

import pytest

from simulated import report
from test_compositionality import assert_efficient, assert_exact

ENTRIES = {
    'a multiplier 3': ('phase(3 * i * j, N)', 'i, j : Range N'),
    'a multiplier n': ('phase(n * i * j, N)', 'i, j : Range N'),
    'a modulus 2N': ('phase(2 * i * j, 2 * N)', 'i, j : Range N'),
    'an odd row over 2N': ('phase((2 * i + 1) * j, 2 * N)', 'i, j : Range N'),
    'a square times the column': ('phase(i * i * j, N)', 'i, j : Range N'),
    'a row wider than the modulus': ('phase(k * j, N)', 'k : Range (2 * N), j : Range N'),
    'a sign of a product': ('(-1)^(i * j)', 'i, j : Range N'),
    'a sign of shifted indices': ('(-1)^((i + 1) * (j + 1))', 'i, j : Range N'),
    'a reflected sign': ('(-1)^((N - 1 - i) * j)', 'i, j : Range N'),
    'a power of a sum in a multiplier': ('phase(((n - 1)^3 * i + 1) * j, N)', 'i, j : Range N'),
    'a column pair': ('phase(x * (y.1 + y.2), N)', 'x : Range N, y : Range N * Range N'),
}


@pytest.mark.parametrize('name', ENTRIES)
def test_a_polynomial_phase_has_an_efficient_circuit(name):
    weight, binders = ENTRIES[name]
    text = f'param N >= 2\nparam n >= 2\n[| {weight} | {binders} |]'
    result = assert_efficient(text, {'N': [5, 2 ** 100], 'n': [3, 3]})
    assert 'per-value' not in result['realization'], result['realization']
    for n in (2, 3):  # n a number in the matrix checked
        assert_exact(f'param N >= 2\n[| {re.sub(r"\bn\b", str(n), weight)} | {binders} |]', 'N', [2, 3, 4])


DIAGONALS = {
    'a product of components': ('phase(x.1 * x.2, N)', 'Range N * Range N'),
    'a sign of components': ('(-1)^(x.1 * x.2 + x.1)', 'Range N * Range N'),
    'a cubic': ('phase(x * x * x, N)', 'Range N'),
    'a square of one times the other': ('phase(x.1 * x.1 * x.2 - 3 * x.2, N)', 'Range N * Range N'),
}


@pytest.mark.parametrize('name', DIAGONALS)
def test_a_polynomial_phase_is_a_diagonal(name):
    weight, shape = DIAGONALS[name]
    text = f'param N >= 2\n[| {weight} * [x == y] | x, y : {shape} |]'
    result = assert_efficient(text, {'N': [5, 2 ** 100]})
    assert 'phase polynomial' in result['realization'], result['realization']
    assert_exact(text, 'N', [2, 3, 5])


# A sign of degree 1 is the phase class's, which reads (−1)^e as phase(e, 2) and counts in closed form at any width: a
# Z a bit where the coefficient is odd, no rotation. When the polynomial class left degree 1 (a 2^100-qubit register's
# bits are no walk), the signs must not fall to the bit product (R 200 and 100 qubits more at 2^100).
SIGNS_OF_DEGREE_1 = {
    'a sign of the index': ('(-1)^x * [x == y]', 'x, y : Range N'),
    'a sign shifted': ('(-1)^(3 * x + 1) * [x == y]', 'x, y : Range N'),
    'a sign of a column': ('(-1)^j', 'i, j : Range N'),
    'a checkerboard': ('(-1)^(x + y)', 'x, y : Range N'),
}


@pytest.mark.parametrize('name', SIGNS_OF_DEGREE_1)
def test_a_sign_of_degree_1_takes_no_rotation(name):
    weight, binders = SIGNS_OF_DEGREE_1[name]
    text = f'param N >= 2\n[| {weight} | {binders} |]'
    result = assert_efficient(text, {'N': [5, 2 ** 100]})
    assert result['r']['at'][-1] == '0', (result['realization'], result['r'])
    assert 'bit product' not in result['realization'], result['realization']
    assert_exact(text, 'N', [2, 3, 5])


# The walk at 2^100: its small sets are made as the walk goes, pruned by the live monomials and by a power-of-2
# modulus's twos, and each set is charged. A component no live monomial reaches is not walked, and a leaf is charged
# its whole work, so phase(x^4, N) and phase(x.1^3 + x.2^3, N) stay within the budget.
AT_2_TO_100 = {
    'two squares': ('phase(x.1 * x.1 + x.2 * x.2, N) * [x == y]', 'x, y : Range N * Range N'),
    'a fourth power': ('phase(x * x * x * x, N) * [x == y]', 'x, y : Range N'),
    'two cubes': ('phase(x.1 * x.1 * x.1 + x.2 * x.2 * x.2, N) * [x == y]', 'x, y : Range N * Range N'),
}


@pytest.mark.parametrize('name', AT_2_TO_100)
def test_a_large_polynomial_is_counted_at_2_to_100(name):
    weight, binders = AT_2_TO_100[name]
    text = f'param N >= 2\n[| {weight} | {binders} |]'
    result = assert_efficient(text, {'N': [2 ** 100]})
    assert 'phase polynomial' in result['realization'], result['realization']
    assert_exact(text, 'N', [2, 3, 5])


# A phase of a sum of fractions, and a sign to a fractional power: the integer form read only a product's
# quotients, so phase(i·i / 2 + i / 2, N), the same phase as phase(i·(i + 1) / 2, N), and (−1)^((i + 1)·(j + 1) / 2)
# must not fall to the per-value loader. A sum is cleared by its fractions' denominator D, phase(e, m) = phase(D·e, D·m),
# and (−1)^e is phase(e, 2) for every e (exp(iπ·e), the principal power), read so (PhaseForms.cpp).
FRACTIONS = {
    'halves of a square': ('phase(x * x / 2 + x / 2, N) * [x == y]', 'x, y : Range N'),
    'a half square and the index': ('phase(x * x / 2 + x, N) * [x == y]', 'x, y : Range N'),
    'two fractions of the index': ('phase(x / 2 + x / 3, N) * [x == y]', 'x, y : Range N'),
    'a fraction and a constant': ('phase(x / 2 + 1 / 3, N) * [x == y]', 'x, y : Range N'),
    'a sign to a half product': ('(-1)^((x + 1) * (y + 1) / 2)', 'x, y : Range N'),
    'a sign to a third': ('(-1)^(x * y / 3)', 'x, y : Range N'),
    'a sign of a half sum on the diagonal': ('(-1)^(x * x / 2 + x / 2) * [x == y]', 'x, y : Range N'),
}


@pytest.mark.parametrize('name', FRACTIONS)
def test_a_phase_of_fractions_is_read_cleared(name):
    weight, binders = FRACTIONS[name]
    text = f'param N >= 2\n[| {weight} | {binders} |]'
    result = assert_efficient(text, {'N': [5, 2 ** 100]})
    assert 'per-value' not in result['realization'], result['realization']
    assert_exact(text, 'N', [2, 3, 4, 5])


# A product of factors is the polynomial it multiplies out to: phase((x + 1)·…·(x + d), N) has the circuit of its
# expansion written as monomials, gate for gate (the same T, R and qubits), in no more than a constant times the
# expansion's work: at a size that is a power of two, one more than a power of two, and three times one (only the
# first prunes the walk of the sets), and with more factors on a register of 21 bits. The first factored pricing took
# every set's subsets again for each set: 4.2 million steps at six factors where the expansion takes 232, and no phase
# polynomial at seven (review D, finding 1).
PRODUCTS = [(4, 2 ** 100), (4, 2 ** 100 + 1), (4, 3 * 2 ** 40), (5, 2 ** 20 + 1), (6, 2 ** 20 + 1), (7, 2 ** 20 + 1)]


def expansion(degree):
    """(x + 1)·…·(x + degree) as a sum of monomials."""
    coefficients = [1]  # of x^0, x^1, …
    for offset in range(1, degree + 1):
        coefficients = [(coefficients[e - 1] if e else 0) + offset * (coefficients[e] if e < len(coefficients) else 0)
                        for e in range(len(coefficients) + 1)]
    return ' + '.join([str(coefficients[0]), f'{coefficients[1]} * x']
                      + [f'{c} * x^{e}' for e, c in enumerate(coefficients) if e >= 2])


@pytest.mark.parametrize(('degree', 'size'), PRODUCTS)
def test_a_product_of_factors_is_priced_as_its_expansion(degree, size):
    product = ' * '.join(f'(x + {offset})' for offset in range(1, degree + 1))
    written, expanded = (report(f'param N >= 2\n[| phase({exponent}, N) * [x == y] | x, y : Range N |]', {'N': size})
                         for exponent in (product, expansion(degree)))
    for result in (written, expanded):
        assert 'phase polynomial' in result['frontier'][0]['realization'], result['frontier'][0]['realization']
        assert not result['selectionNotFinished'], result['selectionNotFinished']
    counts = [[result['frontier'][0][count]['at'] for count in ('t', 'r', 'qubits')] for result in (written, expanded)]
    assert counts[0] == counts[1], counts
    assert written['work']['steps'] <= 1.5 * expanded['work']['steps'], (written['work'], expanded['work'])


# A degree past the register's width, where every set of bits can have a term (the terms are then read from the
# polynomial's values at the register's points): six factors, a high power beside a square, a sign of a ninth power.
PAST_THE_WIDTH = ['phase((x + 1) * (x + 2) * (x + 3) * (x + 4) * (x + 5) * (x + 6), N)', 'phase(x^11 + 3 * x * x, N)',
                  '(-1)^(x^9 + x)']


@pytest.mark.parametrize('weight', PAST_THE_WIDTH)
def test_a_polynomial_of_a_degree_past_the_registers_width_is_its_matrix(weight):
    assert_exact(f'param N >= 2\n[| {weight} * [x == y] | x, y : Range N |]', 'N', [2, 3, 4, 5, 8])
