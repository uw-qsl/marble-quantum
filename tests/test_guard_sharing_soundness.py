"""Sharing offset families between a reciprocal and its ordered restrictions never changes a
matrix, and the entry loader's shared coordinates are right at several shapes in one compilation.

Every expected matrix is written out by hand from the program's meaning, not taken from the compiler."""
import numpy as np
import pytest

from simulated import circuits_match

EXTENT = 8


def matrix(entry, rows=EXTENT, columns=EXTENT):
    return np.array([[entry(i, j) for j in range(columns)] for i in range(rows)], dtype=complex)


def bump(i, j):
    return 1 / (1 + (i - j) ** 2)


CASES = {
    # two restrictions of one reciprocal, both spelled through a complement so the unrestricted reading appears too
    'two restrictions': ('(1 - [i >= j]) / (1 + (i - j)^2) + 2 * (1 - [i <= j]) / (1 + (i - j)^2)',
                         lambda i, j: (i < j) * bump(i, j) + 2 * (i > j) * bump(i, j)),
    # a restriction and the reciprocal itself in one entry
    'restriction plus whole': ('(1 - [i >= j]) / (1 + (i - j)^2) + 1 / (1 + (i - j)^2)',
                               lambda i, j: (1 + (i < j)) * bump(i, j)),
    # the pole: 1/0 = 0 on the diagonal, the two halves summed
    'pole halves': ('(1 - [i >= j]) / (i - j) + [i > j] / (i - j)',
                    lambda i, j: 0 if i == j else 1 / (i - j)),
    # a shifted comparison
    'shifted guard': ('(1 - [i >= j + 1]) / (1 + (i - j)^2)', lambda i, j: (i <= j) * bump(i, j)),
    # opposite orientations with different weights
    'opposite weights': ('3 * [j < i] / (1 + (i - j)^2) - (1 - [j <= i]) / (1 + (i - j)^2)',
                         lambda i, j: 3 * (j < i) * bump(i, j) - (j > i) * bump(i, j)),
}


@pytest.mark.parametrize('name', CASES)
def test_shared_guard_families_keep_the_matrix(name):
    body, entry = CASES[name]
    source = f'param N >= 2\n[| {body} | i,j : Range N |]'
    circuits_match(source, {'N': EXTENT}, matrix(entry), frontier='⟨')


@pytest.mark.parametrize('rectangular', [False, True])
def test_entry_loader_coordinates_at_two_shapes(rectangular):
    # Two entry loaders in one compilation (every entry-loader reading of the compilation binds the same two
    # coordinate names p and q), at shapes 4x4 and 2x2, or 4x2 and 2x4. Powers of two: no padding rows.
    if rectangular:
        shapes = ('i : Range N, j : Range M', 'i : Range M, j : Range N')
        sizes = ((4, 2), (2, 4))
    else:
        shapes = ('i,j : Range N', 'i,j : Range M')
        sizes = ((4, 4), (2, 2))
    source = ('param N >= 2\nparam M >= 2\n'
              f'[| i * i + 2 * j + 1 | {shapes[0]} |] kron [| 3 * i + j * j + 2 | {shapes[1]} |]')
    left = matrix(lambda i, j: i * i + 2 * j + 1, *sizes[0])
    right = matrix(lambda i, j: 3 * i + j * j + 2, *sizes[1])
    _, checked = circuits_match(source, {'N': 4, 'M': 2}, np.kron(left, right), frontier='⟨')
    assert any(name.count('entry loader') == 2 for name in checked), checked
