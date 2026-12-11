"""An entry that is a sum of weighted comparisons, whose first summand is shift invariant and a later one is not, is no
Toeplitz matrix: offsets must not write it as one. Each entry's written circuit is simulated against its denotation;
the last entry is the first one's matrix written in the other order."""
import pytest

import integration

ENTRIES = [
    '2 * [i < j] + i * [i < j]',            # the upper triangle, i + 2 above the diagonal
    '3 * [j < i] + j * [j < i]',            # the lower triangle, j + 3 below the diagonal
    '2 * [i == j + 1] + i * [i == j + 1]',  # a subdiagonal of entries i + 2
    'i * [i < j] + 2 * [i < j]',            # the first matrix, its summands in the other order
]


@pytest.mark.parametrize('entry', ENTRIES)
def test_an_entry_that_is_no_toeplitz_matrix_compiles_to_its_matrix(entry):
    integration.check(f'param N >= 2\n[| {entry} | i, j : Range N |]\n', [{'N': 3}, {'N': 5}])
