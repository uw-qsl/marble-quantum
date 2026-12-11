"""The fused sum at a product (compiler/lib/Select/SelectionFused.cpp): a product the scale split leaves whole, its sums
multiplying out multiplicatively, is one rank-one summand that its sides' sums make several. Each side is multiplied out
over one of its sums at a time, the others kept whole in each piece, whatever its components: a reading per sum, never
the whole expansion (which would grow as the product of the sums' summands at every product node). Each expected value here is computed from the program's
meaning, and every fused circuit is simulated against it."""
import itertools

import numpy as np
import pytest

import corpus_compile as C
import growth_targets
from simulated import circuits_match, report

# ---- one component: the parent's points

LBM = ('const ux, uy\ntype Q = Range 5\ntable cx : Q -> Index = (0, 1, 0, -1, 0)\n'
       'table cy : Q -> Index = (0, 0, 1, 0, -1)\ntable w  : Q -> Value = (1/3, 1/6, 1/6, 1/6, 1/6)\n'
       '[| {} | a : Q, b : Unit |]\n')
U = '(cx[a] * ux + cy[a] * uy)'
CX, CY, W = (0, 1, 0, -1, 0), (0, 0, 1, 0, -1), (1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6)


@pytest.mark.parametrize('body,value,costs', [
    (f'w[a] * (1 + 3 * {U}) * (1 + [a < 2])', lambda a, u: W[a] * (1 + 3 * u) * (1 + (a < 2)), {(32, 16)}),
    (f'w[a] * (1 + 3 * {U}) * (1 - 3 * {U})', lambda a, u: W[a] * (1 + 3 * u) * (1 - 3 * u), {(32, 16)}),
    (f'(w[a] + 1) * (1 + 3 * {U})', lambda a, u: (W[a] + 1) * (1 + 3 * u), {(32, 14), (34, 6)}),
])
def test_the_fused_sum_reads_a_product_of_two_sums(body, value, costs):
    """Each a vector of five entries, its σ₁ its length: a fused sum at it, α = σ₁, read by multiplying out one sum at a
    time (the costs of each sum's reading, as the scale split's pieces had them)."""
    want = np.array([[value(a, CX[a] / 5 + CY[a] / 10)] for a in range(5)], dtype=complex)
    out = report(LBM.format(body), {}, {'ux': '1/5', 'uy': '1/10'})
    fused = [m for m in out['frontier'] if m['realization'].startswith('fused sum')]
    assert {(int(m['t']['at'][0]), int(m['r']['at'][0])) for m in fused} == costs, fused
    for m in fused:
        assert abs(float(m['alpha']['decimal'][0]) - np.linalg.norm(want)) < 1e-8, m
    circuits_match(LBM.format(body), {}, want, consts={'ux': '1/5', 'uy': '1/10'}, frontier='fused')


# ---- two components: the points of the whole program, a sum coupling them read alone

Q2 = ('type Q = Range 5\ntable cx : Q -> Index = (0, 1, 0, -1, 0)\ntable cy : Q -> Index = (0, 0, 1, 0, -1)\n'
      'table w  : Q -> Value = (1/3, 1/6, 1/6, 1/6, 1/6)\n[| {} | a : Q * Q, b : Unit |]\n')


@pytest.mark.parametrize('body,value,costs', [
    ('w[a.1] * w[a.2] * (1 + [a.1 < 2]) * (1 + cy[a.1] + cy[a.2])',
     lambda x, y: W[x] * W[y] * (1 + (x < 2)) * (1 + CY[x] + CY[y]), {(92, 16)}),
    ('w[a.1] * w[a.2] * (1 + [a.1 < 2]) * (1 + cx[a.2]) * (1 + cy[a.1] + cy[a.2])',
     lambda x, y: W[x] * W[y] * (1 + (x < 2)) * (1 + CX[y]) * (1 + CY[x] + CY[y]), {(90, 12)}),
])
def test_the_fused_sum_reads_a_sum_that_couples_two_components(body, value, costs):
    """Each a vector of 25 entries over Q × Q, at its register's codes (3 bits a component): the reading of the
    coupling sum splits each piece by components."""
    rows = list(itertools.product(range(5), range(5)))
    want = np.zeros((64, 1), dtype=complex)
    for code, (x, y) in zip(C.codes(rows, [5, 5]), rows):
        want[code, 0] = value(x, y)
    out = report(Q2.format(body), {})
    fused = [m for m in out['frontier'] if m['realization'].startswith('fused sum')]
    assert {(int(m['t']['at'][0]), int(m['r']['at'][0])) for m in fused} == costs, fused
    for m in fused:
        assert abs(float(m['alpha']['decimal'][0]) - np.linalg.norm(want)) < 1e-8, m
    circuits_match(Q2.format(body), {}, want, frontier='fused')


def many_sums(m):
    sums = ' * '.join(f'(1 + {q + 1} * [a.{q % 2 + 1} < {q % 4 + 1}])' for q in range(m))
    return report(Q2.format(f'w[a.1] * w[a.2] * {sums} * (1 + cy[a.1] + cy[a.2])'), {})


def test_a_product_of_many_sums_reads_each_once():
    """m sums each of one component beside one coupling sum: a reading per sum, each as many rank-one summands as its
    summands, so the e-graph at the product grows with Σ|s|, not Π|s| (2^m·3 summands read whole): its classes linear
    in m, by the slope over the upper half of a ladder (classes stay linear in k)."""
    points = []
    for m in (2, 4, 6, 8, 12, 16, 24):
        out = many_sums(m)
        assert any(f['realization'].startswith('fused sum') for f in out['frontier']), (m, out['frontier'])
        points.append((m, out['work']['classes']))
    order = growth_targets.order(points)
    assert order is not None and order <= 1.1, (points, order)
