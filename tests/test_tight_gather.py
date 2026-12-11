"""The tight gather's neighbours: Gᵀ(I ⊗ k)G with free
boundaries on a 1D bar (one dimension, z itself), a 3D box of trilinear cells (D = 3, 8 corners), and the Q4 beam with
no supports (the class's ⊗ node read when the site's whole comp is none of a gather's, and Z = 0 on the tight frame:
‖W k W‖ = ‖k‖ = 10/7 at m = 1, where the padded frame pays 4‖k‖); a bar whose node register runs past m + 1 (no
element reaches the nodes past m: exploration's image extraction takes them out, and what is left is the bar, with its
tight frame and its alpha); and what keeps the padded gather: triangle cells (3 corners, no box), and a gather on one
side only (D^−½ on one side is no factorization). Each circuit simulated to the denotation; α at least σ₁, and the
lemma's counts at least the circuit's."""
import json
from pathlib import Path

import numpy as np
import pytest

import corpus_compile as C
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent

BAR = '''param m
table kel : Range 2 * Range 2 -> Value = (1, -1, -1, 1)
def G = [| [x == e.1 + e.2] | x : Range (NODES), e : Range m * Range 2 |]
def D = [| [e.1 == f.1] * kel[e.2, f.2] | e, f : Range m * Range 2 |]
G @ D @ G'
'''


def trilinear() -> str:
    """The unit cube's trilinear Laplacian stiffness: 1/3 on the diagonal, 0 along an edge, −1/12 across a face or the
    body."""
    return ', '.join({0: '1/3', 1: '0', 2: '-1/12', 3: '-1/12'}[bin(a ^ b).count('1')] for a in range(8)
                     for b in range(8))


BOX = f'''param m
table kel : Range 8 * Range 8 -> Value = ({trilinear()})
table ox : Range 8 -> Index = (0, 1, 0, 1, 0, 1, 0, 1)
table oy : Range 8 -> Index = (0, 0, 1, 1, 0, 0, 1, 1)
table oz : Range 8 -> Index = (0, 0, 0, 0, 1, 1, 1, 1)
def G = [| [x.1 == e.1 + ox[e.4] and x.2 == e.2 + oy[e.4] and x.3 == e.3 + oz[e.4]]
          | x : Range (m + 1) * Range (m + 1) * Range (m + 1), e : Range m * Range m * Range m * Range 8 |]
def D = [| [e.1 == f.1 and e.2 == f.2 and e.3 == f.3] * kel[e.4, f.4] | e, f : Range m * Range m * Range m * Range 8 |]
G @ D @ G'
'''
TRIANGLES = '''param m
table kel : Range 3 * Range 3 -> Value = (1, -1/2, -1/2, -1/2, 1/2, 0, -1/2, 0, 1/2)
table ox : Range 3 -> Index = (0, 1, 0)
table oy : Range 3 -> Index = (0, 0, 1)
def G = [| [x.1 == e.1 + ox[e.3] and x.2 == e.2 + oy[e.3]]
          | x : Range (m + 1) * Range (m + 1), e : Range m * Range m * Range 3 |]
def D = [| [e.1 == f.1 and e.2 == f.2] * kel[e.3, f.3] | e, f : Range m * Range m * Range 3 |]
G @ D @ G'
'''
ONE_SIDE = '''param m >= 2
table kel : Range 2 * Range 2 -> Value = (1, -1, -1, 1)
def G = [| [x == e.1 + e.2] | x : Range (m + 1), e : Range m * Range 2 |]
def P = [| [x == (e.1 + e.2) mod m] | x : Range m, e : Range m * Range 2 |]
def D = [| [e.1 == f.1] * kel[e.2, f.2] | e, f : Range m * Range 2 |]
G @ D @ P'
'''
FREE_BEAM = (ROOT / 'eval' / 'programs' / 'fem_q4_elasticity_beam.mb').read_text().replace(
    '{d : Range (m + 1) * Range (m + 1) * Range 2 | (d.1 != 0 or d.3 != 0) and (d.1 != m or d.2 != m or d.3 != 1)}',
    'Range (m + 1) * Range (m + 1) * Range 2')

# name: (source, sizes simulated, the tight frame expected, the least α by size where it is pinned)
CASES = {
    'a bar': (BAR.replace('NODES', 'm + 1'), [1, 2], True, {1: '2.000000000', 2: '3.000000000'}),
    'a box of trilinear cells': (BOX, [1], True, {1: '0.5000000000'}),
    'a free beam': (FREE_BEAM, [1, 2], True, {1: '1.428571429', 2: '3.107184064'}),
    'nodes past m + 1': (BAR.replace('NODES', 'm + 2'), [1, 2], True, {1: '2.000000000', 2: '3.000000000'}),
    'triangles': (TRIANGLES, [1, 2], False, {}),
    'one side': (ONE_SIDE, [2, 3], False, {}),
}


@pytest.mark.parametrize('name', sorted(CASES))
def test_the_frame_and_its_circuit(name):
    source, sizes, tight, alphas = CASES[name]
    prog = marble.check_source(source)
    for m in sizes:
        text, blocks, _, _ = compiler.simulate(core_mlir.program(prog), {'m': [str(m)]}, {}, False, False)
        report = json.loads(text)
        head = report['frontier'][0]
        assert ('tight gather' in head['realization']) == tight, (m, head['realization'])
        if m in alphas:
            assert head['alpha']['decimal'][0] == alphas[m], (m, head['realization'])
        sigma = float(np.linalg.norm(marble.evaluate_with_doubles(prog, {'m': m}, {}).matrix, 2))
        alpha = float(head['alpha']['decimal'][0])
        assert alpha >= sigma * (1 - 1e-9), (m, alpha, sigma)
        rows, cols, entries, error, _ = blocks[0]
        assert not error, error
        got = np.array(entries, dtype=complex).reshape(rows, cols)
        assert C.compare(prog, {'m': m}, {}, got, alpha) is None
        for circuit in report['circuits']:
            if circuit['headline'] in (head['headline'], 'both') and circuit['refusal'] is None:
                assert circuit['t'] + circuit['r'] <= int(head['t']['at'][0]) + int(head['r']['at'][0])
                assert circuit['qubits'] <= int(head['qubits']['at'][0])


def test_the_box_past_one_element():
    """D = 3 at m = 2: 8 classes, α = σ₁ (2.825876), far below the padded 8·‖k‖."""
    prog = marble.check_source(BOX)
    text, *_ = compiler.compile(core_mlir.program(prog), {'m': ['2']}, {}, False, False, False)
    head = json.loads(text)['frontier'][0]
    assert 'tight gather⟨1/√μ x3⟩' in head['realization'], head['realization']
    sigma = float(np.linalg.norm(marble.evaluate_with_doubles(prog, {'m': 2}, {}).matrix, 2))
    assert float(head['alpha']['decimal'][0]) == pytest.approx(sigma, rel=1e-8)
