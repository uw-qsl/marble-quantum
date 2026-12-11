"""Counterexamples at the sizes where they failed, and their neighbours. Every frontier result's lo is at most the dense σ₁ and
its hi at least it (tests/test_certificate_soundness.py's `check`)."""
import pytest

import marble_quantum as marble
from test_certificate_soundness import check

pytestmark = pytest.mark.corpus  # left out of the faults' runs (pyproject.toml)

N = 'param N >= 1\n'
DIRICHLET = '[| 2 * [i == j] - [j == i + 1] - [j == i - 1] | i, j : Range N |]'
RING = '[| 2 * [i == j] - [j == (i + 1) mod N] - [j == (i - 1) mod N] | i, j : Range N |]'
SHIFT = '[| [j == (i + 1) mod N] | i, j : Range N |]'
# a bound is checked at the sizes it claims, so the program is compiled at the large ones alone too (the thresholds of
# the small sizes then do not hide a bound that holds from the large)
SIZES = (1, 2, 3, 4, 5, 6, 8, 9, 10, 12)
GROUPS = (SIZES, (9, 10, 12), (12,), (6,), (3, 4))

# A bracket over two components of one side was read as a bound of the second alone ([i.1 < i.2] as
# [i.2 >= 1]), its first axis overwritten. On (Range N)^2 the first has sigma_1 = sqrt(N(N - 1)).
TWO_OF_ONE_SIDE = {
    'rows': N + '[| [i.1 < i.2] * [j.2 == i.2] | i, j : Range N * Range N |]\n',
    'rows, the other order': N + '[| [i.2 < i.1] * [j.1 == i.1] | i, j : Range N * Range N |]\n',
    'columns': N + '[| [j.1 < j.2] * [i.2 == j.2] | i, j : Range N * Range N |]\n',
    'columns, a pinned row': N + '[| [j.1 < j.2] * [i.1 == j.1] * [i.2 == j.2] | i, j : Range N * Range N |]\n',
    'rows, no pairing': N + '[| [i.1 < i.2] | i, j : Range N * Range N |]\n',
    'both rows and a weight': N + '[| (i.1 + 1) * [i.1 < i.2] * [j.2 == i.2] | i, j : Range N * Range N |]\n',
}

# An empty intersection summed as a negative interval. A = [5 < j], B = [i == j][i < 2]: AB = 0, and the
# column sum over [6, 2) was -8 at N >= 9 (lo = 4 against sigma_1 = 0).
EMPTY_CUTS = {
    'a separation against a short diagonal': N + '[| [5 < j] | i, j : Range N |] @ [| [i == j] * [i < 2] | i, j : Range N |]\n',
    'a separation against a long diagonal': N + '[| [j < 3] | i, j : Range N |] @ [| [i == j] * [4 < i] | i, j : Range N |]\n',
    'a shift past a short diagonal': N + '[| [j == i + 5] | i, j : Range N |] @ [| [i == j] * [i < 2] | i, j : Range N |]\n',
    'a diagonal past a shift': N + '[| [i == j] * [4 < j] | i, j : Range N |] @ [| [i == j] * [i < 2] | i, j : Range N |]\n',
    'two bounded shifts': N + '[| [j == i + 1] * [i < 3] | i, j : Range N |] @ [| [j == i + 1] * [5 < i] | i, j : Range N |]\n',
    'a shift down past a diagonal': N + '[| [j == i - 4] | i, j : Range N |] @ [| [i == j] * [i < 2] | i, j : Range N |]\n',
    'a chain of three': N + '[| [i == j] * [i < 3] | i, j : Range N |] @ [| [j == i + 1] | i, j : Range N |] '
                        '@ [| [i == j] * [5 < i] | i, j : Range N |]\n',
}

# The push's other branches, which no test covered: products of periodic and of bounded stencils.
PRODUCTS = {
    'a rotation and the ring Laplacian': N + f'{SHIFT} @ {RING}\n',
    'the ring Laplacian squared': N + f'{RING} @ {RING}\n',
    'a rotation and the Dirichlet Laplacian': N + f'{SHIFT} @ {DIRICHLET}\n',
    'the Dirichlet Laplacian squared': N + f'{DIRICHLET} @ {DIRICHLET}\n',
    'a box and a stencil': N + '[| [i == j] * [i < 5] | i, j : Range N |] @ ' + DIRICHLET + '\n',
    'a stencil and a box': N + DIRICHLET + ' @ [| [i == j] * [2 < i] | i, j : Range N |]\n',
    'a weighted product': N + '[| (i + 1) * [i == j] | i, j : Range N |] @ ' + DIRICHLET + '\n',
}


def holds(source, groups):
    prog = marble.check_source(source)
    for sizes in groups:
        check(prog, [{'N': n} for n in sizes], {})


# The symbol's supremum is hi = scale * sqrt(M), and the scale (a factor that reads a parameter) is negative
# here: hi was -68 at N = 20, below sigma_1 = 68. sigma_1 of s * A is |s| * sigma_1(A).
NEGATIVE_SCALES = {
    'a scale 3 - N on Range N': ('N', 'param N >= 1\n[| (3 - N) * (2 * [i == j] - [j == i + 1] - [j == i - 1]) '
                                 '| i, j : Range N |]\n', (1, 2, 3, 4, 5, 8, 20)),
    'a scale 1 - 2^n on Qubits n': ('n', 'param n >= 1\n[| (1 - 2^n) * (2 * [i == j] - [j == i + 1] - [j == i - 1]) '
                                    '| i, j : Qubits n |]\n', (1, 2, 3, 4, 5)),
    'a scale 2 - N, a long reach': ('N', 'param N >= 1\n[| (2 - N) * ([j == i + 3] - 2 * [i == j] + [j == i - 2]) '
                                    '| i, j : Range N |]\n', (1, 2, 3, 4, 5, 6, 12)),
    'a scale of both signs, 2 - N': ('N', 'param N >= 1\n[| (N - 2) * (3 * [i == j] - [j == i + 1]) '
                                     '| i, j : Range N |]\n', (1, 2, 3, 4, 5, 6, 12)),
}


@pytest.mark.parametrize('name', sorted(NEGATIVE_SCALES))
def test_a_negative_scale_does_not_flip_the_supremum(name):
    param, source, sizes = NEGATIVE_SCALES[name]
    prog = marble.check_source(source)
    for group in (sizes, sizes[-2:], sizes[-1:]):
        check(prog, [{param: n} for n in group], {})


@pytest.mark.parametrize('name', sorted(TWO_OF_ONE_SIDE))
def test_a_bracket_over_two_components_of_a_side_is_declined_or_right(name):
    holds(TWO_OF_ONE_SIDE[name], ((1, 2, 3, 4, 5, 6), (2, 3), (5,)))


@pytest.mark.parametrize('name', sorted(EMPTY_CUTS))
def test_an_empty_intersection_sums_to_zero(name):
    holds(EMPTY_CUTS[name], GROUPS)


@pytest.mark.parametrize('name', sorted(PRODUCTS))
def test_a_products_witnesses_hold_at_every_size(name):
    holds(PRODUCTS[name], GROUPS)


# Two periodic pairings of one row with different offsets are contradictory only from
# N > |c1 - c2| (they hold together wherever N divides c1 - c2), so the term counts only beyond that size.
SHIFT3 = '[| [j == (i + 1) mod N] * [j == (i + 3) mod N] - [j == (i + 1) mod N] | i, j : Range N |]'
PERIODIC_PAIRS = {
    'offsets 1 and 3': N + SHIFT3 + '\n',
    'offsets 1 and 3, times the identity': N + SHIFT3 + ' @ [| [i == j] | i, j : Range N |]\n',
    'offsets 1 and 3, times the Dirichlet Laplacian': N + SHIFT3 + ' @ ' + DIRICHLET + '\n',
    'the Dirichlet Laplacian times offsets 1 and 3': N + DIRICHLET + ' @ ' + SHIFT3 + '\n',
    'offsets 0 and 2': N + '[| [j == i mod N] * [j == (i + 2) mod N] - 2 * [j == i mod N] | i, j : Range N |] @ ' + DIRICHLET + '\n',
    'offsets 1 and -1': N + '[| 3 * [j == (i + 1) mod N] * [j == (i - 1) mod N] - 3 * [j == (i + 1) mod N] | i, j : Range N |] @ ' + RING + '\n',
}


@pytest.mark.parametrize('name', sorted(PERIODIC_PAIRS))
def test_two_periodic_pairings_are_contradictory_only_from_a_size(name):
    prog = marble.check_source(PERIODIC_PAIRS[name])
    for group in ((1,), (2,), (3,), (4,), (5,), (1, 2, 3, 4, 5)):
        check(prog, [{'N': n} for n in group], {})
