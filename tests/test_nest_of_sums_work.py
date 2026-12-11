"""A nest of k sums over Range 2 around a comprehension that reads every index, sum a0 : Range 2. ... [| (a0 + ... +
a_{k-1}) * [i <= j] | i, j : Range N |], is k 2^(k-1) times the upper triangle: its alpha is decided and its work does
not grow with the nest's 2^k points. Denoting the per-value loader's entries by visiting every point of the sunk sums'
box would take 737 / 4,090 / 662,472 steps at k = 4 / 8 / 16, cut at the step budget with alpha unknown from k = 32; a
sum whose canonical form is a number at the point is that number (ExactEval.h).

What is left is polynomial, not linear, and kept here as a strict expected failure: each sum sinking
writes the sunk formula again with its bound indices renumbered (formulaSize near k^2), and each canonical form
rescales the k terms its body holds at each of its k sums. Counts only, never time."""
import functools
import math

import pytest

import growth_targets
from simulated import report
import work_measure

LINEAR_WORK_ORDER = 1.1  # as tests/test_bracket_signs_work.py
NESTS = (8, 16, 32, 64)


def nest(k):
    sums = ''.join(f'sum a{m} : Range 2. ' for m in range(k))
    return f'param N >= 2\n{sums}[| (' + ' + '.join(f'a{m}' for m in range(k)) + ') * [i <= j] | i, j : Range N |]\n'


@functools.cache
def compiled(k):
    return report(nest(k), {'N': 16})


@pytest.mark.parametrize('k', NESTS)
def test_a_nest_of_sums_reading_every_index_is_decided(k):
    result = compiled(k)
    # sigma_1 of the upper triangle of 1s on 16 x 16 bounds alpha below; k 2^(k - 1) times it
    alpha = float(result['frontier'][0]['alpha']['decimal'][0])
    assert alpha >= k * 2 ** (k - 1) * (1 / (2 * math.sin(math.pi / (2 * (2 * 16 + 1))))) * (1 - 1e-9), (k, alpha)
    assert result['work']['steps'] < 10_000_000 // 4, result['work']


# Selection reports no unfinished attempt that cannot change a result. Not met: the bracket complement's
# [| a0 + ... |] under m sums has its entries loaded as a diagonal over the m sums' 2^m points, which Dense (from m = 6)
# and the diagonal table (from m = 9) refuse by size; building them changes nothing (k = 8), but no proof drops the
# notes yet. Strict, so that the proof shows here.
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='Dense and the diagonal table refuse the loaded diagonal over the sums by size, a refusal no '
                          'proof drops yet: FIX-C-REDS/FINDING-nested-load-refusals.md')
@pytest.mark.parametrize('k', NESTS)
def test_a_nest_of_sums_finishes_every_attempt(k):
    assert not compiled(k)['selectionNotFinished'], compiled(k)['selectionNotFinished']


@pytest.mark.xfail(strict=True, reason='the sunk formula is written again at each sinking (indices renumbered) and '
                                       "each canonical form rescales its body's k terms at each of k sums")
def test_a_nest_of_sums_takes_work_linear_in_its_depth():
    steps = [(k, work_measure.work(compiled(k))) for k in NESTS]
    order = growth_targets.order(steps)
    assert order is not None and order <= LINEAR_WORK_ORDER, (steps, order)
