"""Every circuit for a product of interval partitions of one axis against the matrix derived by hand.

Each case writes the program a person would write, derives the diagonal entry by entry in Python (no compiler
reading), and simulates every circuit the compiler writes (headlines and frontier). Cut orders: ordered, unordered,
coincident, empty pieces, cuts at 0, at the extent, past it, and below 0 at the target. Weights: signs, zeros,
fractions; a closed constant inside the entry; the product under a sum's control and in a Kronecker product.
"""
from fractions import Fraction
from math import prod

import numpy as np
import pytest

from simulated import circuits_match, diagonal, report

N = 16


def weights(parts, extent, sizes):
    """parts: (cut expression as a Python function of the sizes, below, above)."""
    return [prod((below if j < cut(sizes) else above) for cut, below, above in parts) for j in range(extent)]


TWO = """param A >= 0
param B >= 0
param N >= 3
[| [i == j] * ({a} * [j < A] + {b} * [A <= j]) * ({c} * [j < B] + {d} * [B <= j]) | i, j : Range N |]
"""

ORDERS = [(0, 5), (5, 0), (0, 0), (5, 5), (16, 3), (3, 16), (16, 16), (20, 2), (2, 20), (15, 1), (1, 15)]


@pytest.mark.parametrize('a,b,c,d', [(3, -2, 5, 7), (1, -1, -1, 1), (0, 2, 3, 0), (2, 3, 3, 2), (-4, -4, 1, 2)])
@pytest.mark.parametrize('left,right', ORDERS)
def test_two_partitions_every_cut_order(a, b, c, d, left, right):
    source = TWO.format(a=a, b=b, c=c, d=d)
    sizes = {'A': left, 'B': right, 'N': N}
    values = weights([(lambda s: s['A'], a, b), (lambda s: s['B'], c, d)], N, sizes)
    circuits_match(source, sizes, diagonal(values), frontier='⟩')  # the zero matrix too, where every weight met is 0


def test_three_partitions_with_a_repeated_cut_and_an_empty_piece():
    source = """param A >= 0
param B >= 0
param N >= 3
[| [i == j] * (2 * [j < A] + 3 * [A <= j]) * (5 * [j < B] - 1 * [B <= j]) * (7 * [j < A] + 1 * [A <= j]) | i, j : Range N |]
"""
    for left, right in [(4, 4), (4, 9), (9, 4), (0, 16), (16, 0)]:
        sizes = {'A': left, 'B': right, 'N': N}
        values = weights([(lambda s: s['A'], 2, 3), (lambda s: s['B'], 5, -1), (lambda s: s['A'], 7, 1)], N, sizes)
        circuits_match(source, sizes, diagonal(values), frontier='⟩')


def test_fractional_weights_and_a_closed_constant():
    source = """param A >= 0
param B >= 0
param N >= 3
[| [i == j] * (-3) * (1/2 * [j < A] + 1/3 * [A <= j]) * (3/4 * [j < B] - 5/6 * [B <= j]) | i, j : Range N |]
"""
    for left, right in [(3, 11), (11, 3), (7, 7)]:
        sizes = {'A': left, 'B': right, 'N': N}
        values = [-3 * float(v) for v in weights(
            [(lambda s: s['A'], Fraction(1, 2), Fraction(1, 3)), (lambda s: s['B'], Fraction(3, 4), Fraction(-5, 6))],
            N, sizes)]
        circuits_match(source, sizes, diagonal(values), frontier='⟩')


@pytest.mark.parametrize('extent', [5, 7, 9, 13])
def test_extents_that_are_not_powers_of_two(extent):
    source = TWO.format(a=3, b=-2, c=5, d=7)
    for left, right in [(2, 4), (4, 2), (extent - 1, 1), (extent, extent)]:
        sizes = {'A': left, 'B': right, 'N': extent}
        values = weights([(lambda s: s['A'], 3, -2), (lambda s: s['B'], 5, 7)], extent, sizes)
        circuits_match(source, sizes, diagonal(values), frontier='⟩')


def test_cuts_offset_below_zero_at_the_target():
    source = """param A >= 1
param N >= 3
[| [i == j] * (3 * [j < A - 4] + 2 * [A - 4 <= j]) * (5 * [j < N - 20] + 7 * [N - 20 <= j]) | i, j : Range N |]
"""
    sizes = {'A': 1, 'N': N}
    values = weights([(lambda s: s['A'] - 4, 3, 2), (lambda s: s['N'] - 20, 5, 7)], N, sizes)
    circuits_match(source, sizes, diagonal(values), frontier='⟩')


def test_partitions_on_the_row_index():
    source = TWO.format(a=3, b=-2, c=5, d=7).replace('[j < A]', '[i < A]').replace('[A <= j]', '[A <= i]').replace(
        '[j < B]', '[i < B]').replace('[B <= j]', '[B <= i]')
    sizes = {'A': 3, 'B': 9, 'N': N}
    values = weights([(lambda s: s['A'], 3, -2), (lambda s: s['B'], 5, 7)], N, sizes)
    circuits_match(source, sizes, diagonal(values), frontier='⟩')


def test_the_product_under_a_sums_control():
    source = """param A >= 0
param B >= 0
param N >= 3
def d = [| [i == j] * (3 * [j < A] - 2 * [A <= j]) * (5 * [j < B] + 7 * [B <= j]) | i, j : Range N |]
def s = [| [i == ((j + 1) mod N)] | i, j : Range N |]
d + 2 * s
"""
    for left, right in [(3, 9), (9, 3), (0, 16)]:
        sizes = {'A': left, 'B': right, 'N': N}
        values = weights([(lambda s: s['A'], 3, -2), (lambda s: s['B'], 5, 7)], N, sizes)
        want = diagonal(values)
        for j in range(N):
            want[(j + 1) % N, j] += 2
        circuits_match(source, sizes, want, frontier='⟩')


def test_the_product_in_a_kronecker_product():
    source = """param A >= 0
param B >= 0
def d = [| [i == j] * (3 * [j < A] - 2 * [A <= j]) * (5 * [j < B] + 7 * [B <= j]) | i, j : Range 8 |]
def x = [| [i == 1 - j] | i, j : Range 2 |]
(d kron x)
"""
    sizes = {'A': 3, 'B': 6}
    values = weights([(lambda s: s['A'], 3, -2), (lambda s: s['B'], 5, 7)], 8, sizes)
    want = np.kron(diagonal(values), np.array([[0, 1], [1, 0]], dtype=complex))
    circuits_match(source, sizes, want, frontier='⟩')


def test_one_sided_rank_one_product():
    source = """param A >= 0
param B >= 0
[| (3 * [j < A] - 2 * [A <= j]) * (5 * [j < B] + 7 * [B <= j]) | i : Range 4, j : Range 8 |]
"""
    sizes = {'A': 3, 'B': 6}
    values = weights([(lambda s: s['A'], 3, -2), (lambda s: s['B'], 5, 7)], 8, sizes)
    want = np.array([values] * 4, dtype=complex)
    circuits_match(source, sizes, want, frontier='⟩')
    point = report(source, sizes)['frontier'][0]
    norm = float(np.sqrt(4 * sum(v * v for v in values)))
    assert float(point['hi']['decimal'][0]) == pytest.approx(norm, rel=1e-9)
