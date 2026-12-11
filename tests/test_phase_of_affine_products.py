"""A phase of a product of affine factors in one index, phase((x + a)·(x + b), M) and with a third factor, with and
without the diagonal bracket [x == y], in several spellings. The side cut separates a one-sided product's closed part
without expanding it: phase((x + 1)·(x + 2), M) is phase(2, M)·phase((x + 1)·(x + 2) + −2, M). Cut again, the rest's
closed parts cancel, 2 + −2, and the framework must write that sum 0, as it writes a + −a; otherwise the cut counts a
zero group as a piece and rewrites the rest into a product holding itself (the error "cannot normalize: replace: an
image holds the subformula it replaces"). Each program compiles, the side cut of its own output cuts nothing, and every
circuit written is the matrix built here from the exponent's values."""
import cmath

import numpy as np
import pytest

from marble_quantum._native import compiler
from simulated import applied, circuits_match, report

# Each spelling with the polynomial it denotes, evaluated here, not by the compiler.
PRODUCTS = {
    '(x + 1)(x + 2)': ('(x + 1) * (x + 2)', lambda x: (x + 1) * (x + 2)),
    '(x + 1)(x + 1)': ('(x + 1) * (x + 1)', lambda x: (x + 1) * (x + 1)),
    '(x + 2)(x + 1)': ('(x + 2) * (x + 1)', lambda x: (x + 2) * (x + 1)),
    '(1 + x)(2 + x)': ('(1 + x) * (2 + x)', lambda x: (1 + x) * (2 + x)),
    '(x + 3)(x + 5)': ('(x + 3) * (x + 5)', lambda x: (x + 3) * (x + 5)),
    '(2x + 1)(x + 2)': ('(2 * x + 1) * (x + 2)', lambda x: (2 * x + 1) * (x + 2)),
    '(x + 1)(x - 2)': ('(x + 1) * (x - 2)', lambda x: (x + 1) * (x - 2)),
    '(x - 1)(x - 2)': ('(x - 1) * (x - 2)', lambda x: (x - 1) * (x - 2)),
    'x(x + 1)': ('x * (x + 1)', lambda x: x * (x + 1)),
    'the rest as the cut writes it': ('(x + 1) * (x + 2) + -2', lambda x: (x + 1) * (x + 2) - 2),
    'the rest as a difference': ('(x + 1) * (x + 2) - 2', lambda x: (x + 1) * (x + 2) - 2),
    'a product plus a number': ('(x + 1) * (x + 2) + 3', lambda x: (x + 1) * (x + 2) + 3),
    'two products': ('(x + 1) * (x + 2) + (x + 3) * (x + 4)', lambda x: (x + 1) * (x + 2) + (x + 3) * (x + 4)),
    '(x + 1)(x + 2)(x + 3)': ('(x + 1) * (x + 2) * (x + 3)', lambda x: (x + 1) * (x + 2) * (x + 3)),
    '(x + 1)(x + 1)(x + 2)': ('(x + 1) * (x + 1) * (x + 2)', lambda x: (x + 1) * (x + 1) * (x + 2)),
    '(x + 2)(x + 1)(x + 3) - 6': ('(x + 2) * (x + 1) * (x + 3) - 6', lambda x: (x + 2) * (x + 1) * (x + 3) - 6),
}

# The modulus: the side's extent, another parameter, a number.
MODULI = {'N': lambda sizes: sizes['N'], 'M': lambda sizes: sizes['M'], '7': lambda sizes: 7}

SIZES = {'N': 5, 'M': 3}


def program(exponent, modulus, diagonal):
    head = 'param N >= 2\nparam M >= 2\n' if modulus == 'M' else 'param N >= 2\n'
    bracket = ' * [x == y]' if diagonal else ''
    return f'{head}[| phase({exponent}, {modulus}){bracket} | x, y : Range N |]\n'


def matrix(value, modulus, diagonal):
    n = SIZES['N']
    weights = [cmath.exp(2j * cmath.pi * value(x) / modulus) for x in range(n)]
    if diagonal:
        return np.diag(np.array(weights, dtype=complex))
    return np.array([[weights[x]] * n for x in range(n)], dtype=complex)


@pytest.mark.parametrize('diagonal', [True, False], ids=['diagonal', 'every column'])
@pytest.mark.parametrize('modulus', MODULI)
@pytest.mark.parametrize('name', PRODUCTS)
def test_a_phase_of_an_affine_product_compiles_to_its_matrix(name, modulus, diagonal):
    exponent, value = PRODUCTS[name]
    source = program(exponent, modulus, diagonal)
    sizes = {k: v for k, v in SIZES.items() if k == 'N' or modulus == 'M'}
    circuits_match(source, sizes, matrix(value, MODULI[modulus](SIZES), diagonal))


@pytest.mark.parametrize('diagonal', [True, False], ids=['diagonal', 'every column'])
@pytest.mark.parametrize('name', PRODUCTS)
def test_the_side_cut_of_its_own_output_cuts_nothing(name, diagonal):
    exponent, _ = PRODUCTS[name]
    once, _ = applied(program(exponent, 'N', diagonal), 'side cut')
    twice, cuts = compiler.apply_rule(once, 'side cut')
    assert cuts == 0, twice


@pytest.mark.parametrize('name', PRODUCTS)
def test_a_phase_of_an_affine_product_compiles_at_every_size(name):
    exponent, _ = PRODUCTS[name]
    result = report(program(exponent, 'N', True), {'N': 2 ** 100})
    assert result['frontier'], result
