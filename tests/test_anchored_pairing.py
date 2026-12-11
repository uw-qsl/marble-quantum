"""The pairing interaction on m doubly degenerate levels:
Jordan-Wigner strings that cancel inside a pair, the diagonal P_k'P_k, the unordered pairs P_k'P_l + P_l'P_k over k < l as
a weighted dense family, and the whole Σ_(k,l) P_k'P_l as their sum by the order split, each circuit simulated against
the dense denotation.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json

import pytest

import marble_quantum as marble
from circuit_compare import PAIRING, every_circuit_matches
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

HEAD = PAIRING
PROGRAMS = {
    'the diagonal': HEAD + "sum k : Range m. pair(k)' @ pair(k)\n",
    'the unordered pairs': HEAD + "sum k : Range m. sum l : Range m. [k < l] * (pair(k)' @ pair(l) + pair(l)' @ pair(k))\n",
    'the whole sum': HEAD + "sum k, l : Range m. pair(k)' @ pair(l)\n",
}


def circuit_matches(text, m, expect):
    """Every anchored circuit of the frontier and the headline's against the denotation, and the headline's α."""
    report, _ = every_circuit_matches(text, {'m': m}, require='anchored')
    best = report['frontier'][0]
    assert best['headline'] in ('both', 'least α'), best['headline']
    assert 'anchored' in best['realization'], best['realization']
    alpha = float(best['alpha']['decimal'][0])
    assert abs(alpha - expect) < 1e-9, (m, alpha, expect)


@pytest.mark.parametrize('m', [1, 2, 3])
def test_the_diagonal(m):
    circuit_matches(PROGRAMS['the diagonal'], m, m)


@pytest.mark.parametrize('m', [2, 3])
def test_the_unordered_pairs(m):
    circuit_matches(PROGRAMS['the unordered pairs'], m, m * (m - 1) // 2)


@pytest.mark.parametrize('m', [1, 2, 3])
def test_the_whole_sum_is_the_diagonal_and_the_pairs(m):
    """Σ_(k, l) P_k' P_l: α = m(m + 1)/2 (1, 3, 6), compiled alone at its size so that the order split's sum, not the
    product of two sums (α m², tied with it at m = 1), is the headline."""
    circuit_matches(PROGRAMS['the whole sum'], m, m * (m + 1) // 2)


def test_the_sum_is_on_the_frontier_with_the_alpha_of_the_target():
    """eval/programs/pairing_levels.mb: at m = 1, 2, 3, 50 the order split's sum is a realization of α =
    m(m + 1)/2, 1275 at m = 50; the entry loaders' α (1.5·10^8 at m = 3) is no longer the least."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    prog = marble.check_file(root / 'eval' / 'programs' / 'pairing_levels.mb')
    text, _, _, _ = compiler.compile(core_mlir.program(prog), {'m': ['1', '2', '3', '50']}, {}, False, False, False)
    frontier = json.loads(text)['frontier']
    sums = [r for r in frontier if r['realization'] == '(anchored⟨dense window⟩ + anchored⟨dense window⟩)']
    assert len(sums) == 1, [r['realization'] for r in frontier]
    assert [float(a) for a in sums[0]['alpha']['decimal']] == [1.0, 3.0, 6.0, 1275.0]
    assert sums[0]['efficient'] is True
    assert min(float(r['alpha']['decimal'][2]) for r in frontier) == 6.0


@pytest.mark.parametrize('name', sorted(PROGRAMS))
def test_the_certificates_bounds_hold(name):
    from test_certificate_soundness import check
    check(marble.check_source(PROGRAMS[name]), [{'m': m} for m in (1, 2, 3, 4)], {})
