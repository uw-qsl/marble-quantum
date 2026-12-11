"""One matrix, the same headline however its blocks are written:
a second-order Carleman matrix of D1Q3 written as E(r, s) kron blocks, and as one comprehension whose entry
is a sum guarded by the block index ([x.1 == r and y.1 == s]·X_rs), compiles to the same least α (σ₁ itself since the
reduction by minors: compression⟨12⟩ and dense⟨σ₁⟩) and the same least-cost one, the blocks' (the early split through
the entry's sum: Saturate/EarlySplit.cpp; a part of rows' axes alone and one of columns' alone at one place, one part:
Normalize/Pieces.cpp). The neighbours: a block written as two guarded summands (grouped, A ⊗ X +
A ⊗ Y = A ⊗ (X + Y)), a summand with a closed factor (a scale), the guards' conjunction in another order. The guarded
circuit simulates to the denotation."""
import json

import numpy as np
import pytest

import corpus_compile as C
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

HEADER = '''const omega
type Q = Range 3
table c : Q -> Index = (1, -1, 0)
table w : Q -> Value = (1/6, 1/6, 2/3)
def A(a, b) = (1 - omega) * [a == b] + omega * w[a] * (1 + 3 * c[a] * c[b])
def Bq(a, b, d) = omega * w[a] * (9 * c[a] * c[b] * c[a] * c[d] - 3 * c[b] * c[d])
'''
BLOCKS = HEADER + '''def E(r, s) = [| [p == r and q == s] | p, q : Range 2 |]
def A3 = [| A(a, b) | a, b : Q |]
def Z0 = [| [a == 0 and b == 0] | a, b : Q |]
def Bblk = [| [a.2 == 0] * Bq(a.1, b.1, b.2) | a, b : Q * Q |]
E(0, 0) kron A3 kron Z0 + E(0, 1) kron Bblk + E(1, 1) kron (A3 kron A3)
'''
FIRST = '[x.1 == 0 and y.1 == 0 and x.3 == 0 and y.3 == 0] * A(x.2, y.2)'
OFF = '[x.1 == 0 and y.1 == 1 and x.3 == 0] * Bq(x.2, y.2, y.3)'
LAST = '[x.1 == 1 and y.1 == 1] * A(x.2, y.2) * A(x.3, y.3)'
GUARDED = {
    'guards': f'{FIRST} + {OFF} + {LAST}',
    'a block in halves': f'{FIRST} + {OFF} + {LAST} / 2 + {LAST} / 2',
    'a scaled summand': f'{FIRST} + 2 * {OFF} / 2 + {LAST}',
    'another order': '[y.3 == 0 and x.3 == 0 and y.1 == 0 and x.1 == 0] * A(x.2, y.2) + [x.3 == 0 and y.1 == 1 and x.1 == 0] '
                     '* Bq(x.2, y.2, y.3) + [y.1 == 1 and x.1 == 1] * A(x.2, y.2) * A(x.3, y.3)',
}
CONSTS = {'omega': '3/2'}


def frontier_of(src: str) -> list:
    prog = marble.check_source(src)
    text, *_ = compiler.compile(core_mlir.program(prog), {}, CONSTS, False, False, False)
    return json.loads(text)['frontier']


@pytest.fixture(scope='module')
def blocks() -> list:
    return frontier_of(BLOCKS)


@pytest.mark.parametrize('name', GUARDED)
def test_the_guarded_form_has_the_blocks_headline(blocks, name):
    """Both forms reach σ₁ as their least α (the blocks' form by compression⟨12⟩, the guarded one by dense⟨σ₁⟩, reached
    through the reduction by minors), and the guarded form finds the blocks'
    route (the early split), the blocks' least-cost member at its α and lo, among its own (a block in halves finds a
    cheaper one besides, at α 8.0096 and T 294: forms need not find the same trade-offs, only the same routes)."""
    frontier = frontier_of(HEADER + f'[| {GUARDED[name]} | x, y : Range 2 * Q * Q |]\n')
    assert float(frontier[0]['alpha']['decimal'][0]) == pytest.approx(float(blocks[0]['alpha']['decimal'][0]), rel=1e-9)
    route = next(m for m in blocks if m['headline'] == 'least α·(T + R)')
    assert route['realization'].startswith('blocks⟨Schur'), route['realization'][:160]
    found = [m for m in frontier if m['realization'].startswith('blocks⟨Schur')
             and float(m['alpha']['decimal'][0]) == pytest.approx(float(route['alpha']['decimal'][0]), rel=1e-9)]
    assert found, [m['realization'][:80] for m in frontier]
    assert found[0]['lo']['decimal'][0] == route['lo']['decimal'][0] != 'unknown'


def test_the_guarded_circuit_is_the_denotation():
    prog = marble.check_source(HEADER + f'[| {GUARDED["guards"]} | x, y : Range 2 * Q * Q |]\n')
    text, simulated, _, _ = compiler.simulate(core_mlir.program(prog), {}, CONSTS, False, False)
    head = json.loads(text)['frontier'][0]
    rows, cols, entries, error, _ = simulated[0]
    assert not error, error
    block = np.array(entries, dtype=complex).reshape(rows, cols)
    assert C.compare(prog, {}, CONSTS, block, float(head['alpha']['decimal'][0])) is None


# A block matrix written as selectors ⊗ blocks, each position holding one term: its blocks realization's lower bound is
# the compression to a block, σ₁ of the 4·shift block, 4 = σ₁ (the class's blocks, Certifier.cpp; a block "alone").
E = '[| [i == {}] * [j == {}] | i, j : Range 2 |]'
SHIFT4 = '4 * [| [j == (i + 1) mod 2^n] | i, j : Qubits n |]'
HALF = '1/2 * [| [i == j] | i, j : Qubits n |]'


@pytest.mark.parametrize('where', [((0, 0), (1, 1)), ((0, 1), (1, 0))], ids=['diagonal', 'off-diagonal'])
def test_a_blocks_alone_position_bounds_sigma1_below(where):
    (r0, c0), (r1, c1) = where
    body = f'{E.format(r0, c0)} kron ({SHIFT4}) + {E.format(r1, c1)} kron ({HALF})'
    prog = marble.check_source(f'param n >= 1\n{body}\n')
    for n in (2, 5):
        report, *_ = compiler.compile(core_mlir.program(prog), {'n': [str(n)]}, {}, False, False, False)
        blocks = [m for m in json.loads(report)['frontier'] if m['realization'].startswith('blocks')]
        assert blocks, n
        head = blocks[0]
        assert head['lo']['ball'][0] == '[4, 4]' and f'the block ({r0}, {c0})' in head['lo']['rule'][0], (n, head['lo'])
        assert head['alpha']['decimal'][0] == '4.000000000', (n, head['alpha'])
