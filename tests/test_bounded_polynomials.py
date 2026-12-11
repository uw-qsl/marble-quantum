"""Boundedness reads a polynomial lower bound by its leading term: ⟦(i·i + 1)·[i = j]⟧ has lo = N² − 2N + 2
(its last entry), which grows as N², so bounded must say no (the growing leading term is the proof of growth)
(math/lib/ExactGrowthSizes.cpp's leadingTermGrows). Boundedness is the matrix's, so every realization says the same."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.report_certificate import certificate_at
from marble_quantum.syntax import core_mlir

GROWS = {
    'a square diagonal': '(i * i + 1) * [i == j]',
    'a cubic less a square': '(i * i * i - 2 * i * i + 3) * [i == j]',
    'a line from its far end': '(2 * i - 1) * [i == j]',
}
BOUNDED = {
    'a fraction': '[i == j] / (i + 1)',
    'a constant': '3 * [i == j]',
}


def report(entry: str) -> dict:
    text = f'param N >= 2\n[| {entry} | i, j : Range N |]'
    out, *_ = compiler.compile(core_mlir.program(marble.check_source(text)), {'N': ['5', str(2 ** 100)]}, {}, False,
                               False, False)
    return json.loads(out)


@pytest.mark.parametrize('name', GROWS)
def test_a_polynomial_lower_bound_grows(name):
    r = report(GROWS[name])
    for member in r['frontier']:
        for k in range(len(r['targets'])):  # each size's own verdict
            bounded = certificate_at(member, k)['verdicts']['bounded']
            assert bounded['verdict'] == 'no', (member['realization'], k, bounded)
            assert bounded['witness'], bounded
    assert any(w['code'] == 'norm-grows' for w in r['warnings']), r['warnings']


@pytest.mark.parametrize('name', BOUNDED)
def test_a_bounded_diagonal_is_not_said_to_grow(name):
    r = report(BOUNDED[name])
    assert all(verdict != 'no' for m in r['frontier'] for verdict in m['verdicts']['bounded']['verdict']), r['frontier']
    assert not any(w['code'] == 'norm-grows' for w in r['warnings']), r['warnings']
