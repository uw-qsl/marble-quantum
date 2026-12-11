"""A phase whose exponent multiplies a row part by a column part: phase((N − 1 − i)·j, N)
must not be (map⟨k − y⟩ @ fourier⟨Z_N⟩) at α √N, nor the entry loader at α N; phase((i + 1)·j, N) must not be the entry
loader either. The side cut rule also tries
the factor split by the sides its exponent's summands read, as written up to distributivity (math::components'
unimodular reading): phase((N − 1)·j, N)·phase(−i·j, N), a diagonal and the transform. Each headline efficient at
2^100 and its circuit the matrix at small sizes."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

from test_compositionality import assert_efficient, assert_exact

SIDES = {
    'a reflected row': ('param N >= 2', 'Range N', 'phase((N - 1 - i) * j, N)'),
    'a reflected column': ('param N >= 2', 'Range N', 'phase(i * (N - 1 - j), N)'),
    'a reflected row on 2^n': ('param n >= 1', 'Qubits n', 'phase((2^n - 1 - i) * j, 2^n)'),
    'both reflected on 2^n': ('param n >= 1', 'Qubits n', 'phase((2^n - 1 - i) * (2^n - 1 - j), 2^n)'),
    'a shifted row': ('param N >= 2', 'Range N', 'phase((i + 1) * j, N)'),
    'both shifted': ('param N >= 2', 'Range N', 'phase((i + 1) * (j + 1), N)'),
    'an odd row': ('param N >= 2', 'Range N', 'phase((2 * i + 1) * j, N)'),
    'a row summand beside the mixed one': ('param N >= 2', 'Range N', 'phase(i * j - i, N)'),
    'a reflection beside a product': ('param N >= 2', 'Range N', 'phase((N - 1 - i) * j, N) * phase(i, N)'),
}


@pytest.mark.parametrize('name', SIDES)
def test_a_phase_is_split_by_its_sides(name):
    head, register, weight = SIDES[name]
    text = f'{head}\n[| {weight} | i, j : {register} |]'
    small = {'n': [1, 2, 3], 'N': [2, 3, 4, 5]}
    param = 'n' if head.startswith('param n') else 'N'
    result = assert_efficient(text, {param: [3, 100] if param == 'n' else [5, 2 ** 100]})
    assert 'loader' not in result['realization'], result['realization']
    assert_exact(text, param, small[param])


# The cut reads only a mixed summand of degree at most 1 in each side: the cut of a product of more,
# phase((i + 1)·(j + 1)·(i + 2)·(j + 2)⋯, N), wrote its units as nested sums that index-map extraction made twenty
# components, and the phase polynomial's count ran long. The phase polynomial
# class reads such a factor whole. Each is no cut (the trace's side cut adds nothing), not per-value, and exact.
PAST_BILINEAR = {
    'two pairs': 'phase((i + 1) * (j + 1) * (i + 2) * (j + 2), N)',
    'four pairs': 'phase((i + 1) * (j + 1) * (i + 2) * (j + 2) * (i + 3) * (j + 3) * (i + 4) * (j + 4), N)',
    'a square row times the column': 'phase((i + 1) * (i + 1) * j, N)',
    'a bilinear summand beside a cubic one': 'phase((N - 1 - i) * j + i * i * j, N)',
    'a sign of two pairs': '(-1)^((i + 1) * (j + 1) * (i + 2) * (j + 2))',
}


def side_cuts(text, n):
    report = json.loads(compiler.compile(core_mlir.program(marble.check_source(text, '<cut>')), {'N': [str(n)]}, {},
                                         False, False, False)[0])
    head = next(r for r in report['frontier'] if r['headline'] in ('least α', 'both'))
    cut = compiler.apply_rule(core_mlir.program(marble.check_source(text, '<cut>')), 'side cut')[1]
    return cut, head['realization']


@pytest.mark.parametrize('name', PAST_BILINEAR)
def test_a_product_past_bilinear_is_not_cut(name):
    text = f'param N >= 2\n[| {PAST_BILINEAR[name]} | i, j : Range N |]'
    cuts, realization = side_cuts(text, 5)
    assert cuts == 0, (cuts, realization)
    assert 'per-value' not in realization, realization
    assert_exact(text, 'N', [2, 3])


@pytest.mark.parametrize('name', ['a reflected row', 'both shifted', 'a row summand beside the mixed one'])
def test_a_bilinear_phase_is_still_cut(name):
    head, register, weight = SIDES[name]
    cuts, _ = side_cuts(f'{head}\n[| {weight} | i, j : {register} |]', 5)
    assert cuts > 0, cuts
