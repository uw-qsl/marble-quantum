"""A shared subterm uses exactly its actual factors: absence contributes alpha 1.

The old shared fixture used positive-cost pieces beside identities and checked the headline only. The composition
family now includes missing pieces/residuals, repeated residuals, and one class in both roles; every written circuit
is simulated on every column, including the padding of a three-level register.
"""
from fractions import Fraction

import numpy as np
import pytest

import marble_quantum as marble
import simulated as S

from generators import compositions as G


def matrices(levels, slots, dimension, kind, scale, reverse, bounded=False):
    """The three diagonal block matrices, calculated directly from the family's scalar definitions."""
    phase = np.diag([(-1) ** a for a in range(dimension)])
    weight = (lambda a: a % 2) if bounded else (lambda a: a)
    factors = {'A': np.diag([1 + weight(a) for a in range(dimension)]), 'P': np.eye(dimension),
               'Z': phase, 'H': float(Fraction(scale)) * phase,
               'Q': np.diag([1 + (a == 0) for a in range(dimension)])}
    coordinates = list(np.ndindex(*([dimension] * slots)))
    factors['C'] = np.diag([1 + (a[0] == (0 if slots == 1 else a[-1])) for a in coordinates])
    factors['W'] = np.diag([1 + weight(a[0]) for a in coordinates])
    first = ['A'] + ['P'] * (slots - 1)
    second = (['A', 'Z' if kind in ('no_piece', 'positive_residual') else 'H'] + ['P'] * (slots - 2))[:slots]
    third = ['H'] + ['Z'] * (slots - 1)
    if kind == 'no_residual':
        third = ['C']
    elif kind == 'unique_piece':
        third = ['Q'] + ['P'] * (slots - 1)
    elif kind == 'positive_residual' and slots > 1:
        first[1] = 'A'
    elif kind == 'whole_pieces':
        first, second, third = ['W'], ['W'], ['C']
    blocks = []
    for names in (first, second, third):
        block = np.ones((1, 1))
        for name in reversed(names) if reverse else names:
            block = np.kron(block, factors[name])
        blocks.append(block)
    body = dimension ** slots
    want = np.zeros((levels * body, levels * body), dtype=complex)
    block_alphas = np.zeros((levels, levels))
    for (r, c), block in zip(((0, 0), (0, 1), (levels - 1, levels - 1)), blocks):
        want[r * body:(r + 1) * body, c * body:(c + 1) * body] = block
        block_alphas[r, c] = np.linalg.svd(block, compute_uv=False)[0]
    padded = np.zeros(((1 << (levels - 1).bit_length()) * body,) * 2, dtype=complex)
    padded[:len(want), :len(want)] = want
    return want, padded, np.linalg.svd(block_alphas, compute_uv=False)[0]


CASES = list(G.shared_cases())


def every_circuit_is_the_matrix(source, sizes, want, padded, expected_alpha):
    denotation = np.asarray(marble.evaluate_with_doubles(marble.check_source(source), sizes, {}).matrix, dtype=complex)
    np.testing.assert_allclose(denotation, want, atol=S.TOLERANCE, rtol=0)
    report, checked = S.circuits_match(source, sizes, padded, frontier='⟨')
    assert len(checked) == len(report['circuits'])  # none of these small circuits may go unchecked
    sigma = np.linalg.svd(want, compute_uv=False)[0]
    for member in report['frontier']:
        alpha = float(member['alpha']['decimal'][0])
        assert alpha >= sigma - S.TOLERANCE
        lower = member['lo']['decimal'][0]
        assert lower == 'unknown' or float(lower) <= sigma + S.TOLERANCE
        if member['realization'].startswith('blocks⟨Schur') and 'shared⟩' in member['realization'].split('(', 1)[0]:
            assert alpha == pytest.approx(expected_alpha, rel=S.TOLERANCE)
    return checked


@pytest.mark.parametrize('case', CASES, ids=lambda c: '-'.join(map(str, c)))
def test_shared_parts_encode_every_block_and_use_only_present_factors(case):
    checked = every_circuit_is_the_matrix(G.shared_blocks(*case), {}, *matrices(*case))
    # These witnesses keep the shared member on the frontier; its disappearance would hide a broken route.
    levels, slots, dimension, kind, scale, reverse = case
    if (levels, slots, dimension, reverse) == (2, 2, 4, False) and kind in ('no_piece', 'no_residual') and scale == '2':
        assert any('shared⟩' in name for name in checked)


@pytest.mark.parametrize('kind', ['no_piece', 'no_residual'])
def test_the_composition_generator_checks_the_non_headline_shared_circuit(kind):
    outcome, detail = G.judge(G.shared_blocks(2, 2, 4, kind, '2'))
    assert outcome == 'ok', detail


# The same family with the factors' dimension 2^(n + 1) and every factor's norm a number. The block register above the
# data is then not a whole number of the data's units, and where a register is cut is decided for every n of the
# domain, not at one number.
SIZED = [(levels, slots, kind, n) for levels in (2, 3) for slots, sizes in ((1, (0, 1)), (2, (0, 1)), (3, (0,)))
         for kind in G.SHARED_KINDS if (slots, kind) != (1, 'positive_residual') for n in sizes]


@pytest.mark.parametrize('case', SIZED, ids=lambda c: '-'.join(map(str, c)))
def test_shared_parts_whose_dimension_reads_a_size(case):
    levels, slots, kind, n = case
    source = 'param n\n' + G.shared_blocks(levels, slots, '2^(n + 1)', kind, '2', bounded=True)
    want, padded, expected_alpha = matrices(levels, slots, 2 ** (n + 1), kind, '2', False, bounded=True)
    checked = every_circuit_is_the_matrix(source, {'n': n}, want, padded, expected_alpha)
    if (levels, slots, kind, n) == (2, 2, 'no_piece', 1):  # this witness keeps the shared member among the checked
        assert any('shared⟩' in name for name in checked)
