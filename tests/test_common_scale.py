"""The common scale (compiler/lib/Saturate/CommonScale.h): the summands that are scales by
one factor are also tried gathered, s·A + s·B = s·(A + B). It fires on the Dirichlet Laplacian's two shifts (L23: one
weight −1 where there were two), takes T from 36 to 28 at N = 2 at the same alpha, leaves the matrix unchanged (the
headline's circuit simulated against the denotation), and does not fire where the factors differ."""
import json

import pytest

import corpus_compile as C
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

LAPLACIAN = 'param N >= 2\n[| 2 * [i == j] - [i == j + 1] - [j == i + 1] | i, j : Range (N - 1) |]\n'
SHIFTS = 'param n >= 1\nsum k : Range 3. ([| [i == j + 1] | i, j : Qubits n |] + [| [i == j - 1] | i, j : Qubits n |])\n'


def compiled(source, point, without=(), budget=None):
    report, *_ = compiler.compile(core_mlir.program(marble.check_source(source)),
                                  {k: [str(v)] for k, v in point.items()}, {}, False, False, False, budget=budget,
                                  without_rules=list(without))
    return json.loads(report)


def assert_simulates(source, point):
    """The least-α circuit at the point, simulated, is the denotation."""
    import numpy as np
    prog = marble.check_source(source)
    text, blocks, _, _ = compiler.simulate(core_mlir.program(prog), {k: [str(v)] for k, v in point.items()}, {},
                                              False, False)
    rows, cols, entries, error, _ = blocks[0]
    assert not error, error
    alpha = float(json.loads(text)['frontier'][0]['alpha']['decimal'][0])
    assert C.compare(prog, point, {}, np.array(entries, dtype=complex).reshape(rows, cols), alpha) is None


def test_the_laplacians_two_shifts_share_their_weight():
    on = compiled(LAPLACIAN, {'N': 2})
    off = compiled(LAPLACIAN, {'N': 2}, without=['common scale'])
    assert on['trace']['explorationRules']['common scale'] > 0 and off['trace']['explorationRules']['common scale'] == 0
    assert on['frontier'][0]['alpha']['decimal'] == off['frontier'][0]['alpha']['decimal']
    assert (int(on['frontier'][0]['t']['at'][0]), int(off['frontier'][0]['t']['at'][0])) == (28, 36)


def test_a_sum_narrowed_out_of_a_family_is_gathered_under_its_multiple():
    assert compiled(SHIFTS, {'n': 4})['trace']['explorationRules']['common scale'] > 0  # Σ_{k<3} (A + B) is 3·A + 3·B


def test_the_gathered_form_has_the_same_matrix():
    for source, point in ((LAPLACIAN, {'N': 2}), (LAPLACIAN, {'N': 4}), (SHIFTS, {'n': 2})):
        assert_simulates(source, point)


def test_it_does_not_fire_where_the_factors_differ():
    source = 'param n >= 1\n[| 2 * [i == j + 1] + 3 * [i == j - 1] | i, j : Qubits n |]\n'
    assert compiled(source, {'n': 3})['trace']['explorationRules']['common scale'] == 0


# Summands that are equal scales, the whole sum one group: the rule's own sums are not gathered again under their
# factors (CommonScale.cpp), or it makes sums without end. These must compile at any n.
REPEATED = {
    'two halves of the identity': ('1/2 * [i == j] + 1/2 * [i == j]', 1),
    'two halves, parenthesized': ('(1) / 2 * [i == j] + (1) / 2 * [i == j]', 1),
    'two halves, one transposed': ('1/2 * [i == j] + 1/2 * [j == i]', 1),
    'two halves of a shift': ('1/2 * [j == (i + 2) mod 2^n] + 1/2 * [j == (i + 2) mod 2^n]', 1),
    'three thirds': ('1/3 * [i == j] + 1/3 * [i == j] + 1/3 * [i == j]', 1),
    'four halves': ('1/2 * [i == j] + 1/2 * [i == j] + 1/2 * [i == j] + 1/2 * [i == j]', 2),
    'two halves written 0.5': ('0.5 * [i == j] + 0.5 * [i == j]', 1),
}
EXPLORATION_NODES = 2000  # the exploration node limit in these tests: these programs take a few dozen
# What the build before the right-side test reports for each program, per n: the least
# subnormalization (σ₁ of the matrix), and T, R, qubits at the least-subnormalization point. The realization must hold
# each distinct summand once, under one scale: no ' + ', one construction, and the scale 2 · only where σ₁ = 2.
_IDENTITY = {3: (0, 0, 3), 100: (0, 0, 100)}
RESULT = {
    'two halves of the identity': (1, _IDENTITY),
    'two halves, parenthesized': (1, _IDENTITY),
    'two halves, one transposed': (1, _IDENTITY),
    'two halves of a shift': (1, {3: (0, 0, 3), 100: (388, 0, 197)}),
    'three thirds': (1, _IDENTITY),
    'four halves': (2, _IDENTITY),
    'two halves written 0.5': (1, _IDENTITY),
}


@pytest.mark.parametrize('name', sorted(REPEATED))
def test_equal_scaled_summands_gather_and_exploration_finishes(name):
    """At n = 3 and 100, under a small exploration node limit: exploration finishes within the limit, the least α is σ₁
    (the matrix is its factor sum times a permutation), the chosen realization holds each summand once (the equal scaled
    summands are one scaled construction, not a sum), and T, R, qubits there are the recorded ones. It asserts the
    result, not that the common-scale rule publishes a node: exploration turns away a right side the class already holds
    in a cheaper or equal form (A itself, or 2 · A), so the rule may publish none and the result is the same."""
    from marble_quantum._native import math
    body, _ = REPEATED[name]
    sigma, counts = RESULT[name]
    assert REPEATED[name][1] == sigma
    for n in (3, 100):
        report = compiled(f'param n >= 1\n[| {body} | i, j : Qubits n |]\n', {'n': n},
                          budget=math.Budget(exploration_nodes=EXPLORATION_NODES))
        assert 'explorationStopped' not in report and not report.get('explorationNotFinished'), (name, n)
        least = report['frontier'][0]
        assert float(least['alpha']['decimal'][0]) == sigma, (name, n, least['alpha'])
        assert (int(least['t']['at'][0]), int(least['r']['at'][0]), int(least['qubits']['at'][0])) == counts[n], (name, n)
        realization = least['realization']
        assert ' + ' not in realization and realization.count('⟨') == 1, (name, n, realization)
        assert realization.startswith('2 · ') == (sigma == 2), (name, n, realization)


@pytest.mark.parametrize('name', sorted(REPEATED))
def test_equal_scaled_summands_keep_their_matrix(name):
    """The least-α circuit of each, simulated at n = 2, is the denotation."""
    assert_simulates(f'param n >= 1\n[| {REPEATED[name][0]} | i, j : Qubits n |]\n', {'n': 2})


Y = '[| [j == (i + 1) mod 2^n] | i, j : Qubits n |]'
Z = '[| [j == (i - 1) mod 2^n] | i, j : Qubits n |]'


def test_a_sum_and_its_scaled_copy_give_one_frontier_in_either_order():
    """P = ½·Y + ½·Z and S = ½·(½·Y) + ½·(½·Z), summed in either order: gathering S makes the term ½·Y + ½·Z, P's own,
    which is no sum the rule made, so P is gathered under ½ whichever is read first, and the frontiers agree."""
    s, p = f'(1/2 * (1/2 * {Y}) + 1/2 * (1/2 * {Z}))', f'(1/2 * {Y} + 1/2 * {Z})'
    reports = [compiled(f'param n >= 1\n{body}\n', {'n': 4}) for body in (f'{s} + {p}', f'{p} + {s}')]
    fronts = [sorted((m['alpha']['decimal'][0], m['t']['at'][0], m['realization']) for m in r['frontier'])
              for r in reports]
    assert fronts[0] == fronts[1]
    assert all(r['trace']['explorationRules']['common scale'] > 0 for r in reports)


def test_nested_distinct_factors_gather_under_each():
    """2·(3·Y) + 2·(3·Z): gathered under 2, the sum made (3·Y + 3·Z) is gathered again under 3, a factor it was not
    made under, so the rule does more than on 6·Y + 6·Z; α is σ₁ = 12 both ways, and the circuit is the matrix."""
    nested = compiled(f'param n >= 1\n2 * (3 * {Y}) + 2 * (3 * {Z})\n', {'n': 4})
    flat = compiled(f'param n >= 1\n6 * {Y} + 6 * {Z}\n', {'n': 4})
    assert nested['trace']['explorationRules']['common scale'] > flat['trace']['explorationRules']['common scale'] > 0
    assert [float(r['frontier'][0]['alpha']['decimal'][0]) for r in (nested, flat)] == [12.0, 12.0]
    assert_simulates(f'param n >= 1\n2 * (3 * {Y}) + 2 * (3 * {Z})\n', {'n': 2})
