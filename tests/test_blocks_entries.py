"""The weighted blocks with a selector of several entries, or the selector the last factor:
each entry e of a parameter-free selector S is a term e·E(r, s) ⊗ X, and X ⊗ S has its level
register the lowest component. The queue reaches 38/5 exactly (the Schur test's A = 19/5 = λ + 3, a rational square
root: no dyadic rounding above it). The neighbours: a selector on the left, one on the right, entries below 1 and a
negative one (the σ₁ certificate's block bound carries |e|: without it the 1/16 · 1/4 block would claim σ₁ = 1 against
α = 3/16, an internal error at compile), a summand whose pairs collide with another's (summed beside the blocks), and
the circuits simulated to the denotation."""
import json
from pathlib import Path

import numpy as np
import pytest

import corpus_compile as C
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
QUEUE = (ROOT / 'eval' / 'programs' / 'queue_erlang3.mb').read_text()
SHIFT = '[| [j == (i + 1) mod 2^n] | i, j : Qubits n |]'
BACK = '[| [j == (i - 1) mod 2^n] | i, j : Qubits n |]'
IDENTITY = '[| [i == j] | i, j : Qubits n |]'
# S: 1/4 at (0, 1), -3 at (1, 2), 2 at (2, 0); T: 1/8 at (0, 0) alone. M's α: (1, 2) alone at 3, and the component
# {(0, 0), (0, 1), (2, 0)} of norm below 2.1: A = 3, σ₁ = 3 (the blocks permutations)
S = '[| (1/4) * [i == 0 and j == 1] - 3 * [i == 1 and j == 2] + 2 * [i == 2 and j == 0] | i, j : Range 3 |]'
T = '[| (1/8) * [i == 0 and j == 0] | i, j : Range 3 |]'
PROGRAMS = {
    'a selector on the left': (f'{S} kron {SHIFT} + {T} kron {BACK}', '3.000000000', False),
    'a selector on the right': (f'{SHIFT} kron {S} + {BACK} kron {T}', '3.000000000', True),
    'entries below 1': (f'(1/16) * {S} kron {SHIFT} + {T} kron {BACK}', '0.1875000000', False),
    'entries below 1, on the right': (f'{SHIFT} kron ((1/16) * {S}) + {BACK} kron {T}', '0.1875000000', True),
}
COLLIDING = f'{S} kron {SHIFT} + {T} kron {BACK} + [| [i == j] | i, j : Range 3 |] kron {IDENTITY}'
SIZES = [1, 2, 3]


def compiled(src: str, sizes: dict, consts: dict | None = None):
    prog = marble.check_source(src)
    text, simulated, _, _ = compiler.simulate(
        core_mlir.program(prog), {k: [str(v) for v in vs] for k, vs in sizes.items()}, consts or {}, False, False)
    return prog, json.loads(text), simulated


def expect_sound_and_simulated(prog, report, simulated, sizes: list[int]):
    """Every result's lo at most σ₁ and α at least it, at each size; the headline's circuit the denotation."""
    for k, n in enumerate(sizes):
        sigma = float(np.linalg.norm(marble.evaluate_with_doubles(prog, {'n': n}, {}).matrix, 2))
        for r in report['frontier']:
            lo = r['lo']['decimal'][k]
            if lo != 'unknown':
                assert float(lo) <= sigma * (1 + 1e-9) + 1e-9, (n, r['realization'], lo, sigma)
            assert float(r['alpha']['decimal'][k]) >= sigma * (1 - 1e-9), (n, r['realization'])
        rows, cols, entries, error, _ = simulated[k]
        assert not error, error
        block = np.array(entries, dtype=complex).reshape(rows, cols)
        alpha = float(report['frontier'][0]['alpha']['decimal'][k])
        assert C.compare(prog, {'n': n}, {}, block, alpha) is None


def test_the_queue_reaches_its_target_exactly():
    prog, report, simulated = compiled(QUEUE, {'b': [1, 2]}, {'lam': '4/5'})
    head = report['frontier'][0]
    assert head['realization'].startswith('(blocks⟨Schur, A = 3.800000000, low⟩'), head['realization'][:120]
    assert head['alpha']['expression'] == '34/5 + abs(@lam)'
    assert head['r']['at'][0] == '100'  # the Schur weights exact (130 with the dyadic ones), the scale split's diagonals (104 without)
    for k, b in enumerate([1, 2]):
        assert head['alpha']['at'][k] == '38/5'
        rows, cols, entries, error, _ = simulated[k]
        assert not error, error
        block = np.array(entries, dtype=complex).reshape(rows, cols)
        assert C.compare(prog, {'b': b}, {'lam': '4/5'}, block, 7.6) is None


@pytest.mark.parametrize('name', sorted(PROGRAMS))
def test_entries_and_a_low_selector(name):
    body, alpha, low = PROGRAMS[name]
    prog, report, simulated = compiled(f'param n >= 1\n{body}\n', {'n': SIZES})
    head = report['frontier'][0]
    assert head['realization'].startswith(f'blocks⟨Schur, A = {alpha}{", low" if low else ""}⟩'), head['realization']
    assert head['alpha']['decimal'] == [alpha] * len(SIZES)
    assert head['lo']['decimal'] == [alpha] * len(SIZES)  # the blocks permutations: the block (1, 2) is σ₁
    expect_sound_and_simulated(prog, report, simulated, SIZES)


def test_a_colliding_summand_is_summed_beside():
    """The identity's pairs (0, 0), (1, 1), (2, 2) meet T's (0, 0): T is read first (one entry), the identity summed to
    the blocks, A = 3, α = 3 + 1."""
    prog, report, simulated = compiled(f'param n >= 1\n{COLLIDING}\n', {'n': SIZES})
    head = report['frontier'][0]
    assert head['realization'].startswith('(blocks⟨Schur, A = 3.000000000⟩'), head['realization']
    assert head['alpha']['decimal'] == ['4.000000000'] * len(SIZES)
    expect_sound_and_simulated(prog, report, simulated, SIZES)


def test_the_queue_at_b_4():
    _, report, _ = compiled(QUEUE, {'b': [4]}, {'lam': '4/5'})
    assert report['frontier'][0]['alpha']['at'] == ['38/5']


E01 = '[| [i == 0 and j == 1] | i, j : Range 2 |]'
E10 = '[| [i == 1 and j == 0] | i, j : Range 2 |]'
# X = A ⊗ E(1, 0) and Y = −½·E(0, 1) ⊗ A, each one comprehension: E(0, 1) ⊗ X reads left at (0, 1), Y ⊗ E(1, 0) low at
# (1, 0), and M = ½·E(0, 1) ⊗ A ⊗ E(1, 0), σ₁ = ½ (the two terms one block, not two)
MIXED = ('[| [j.1 == (i.1 + 1) mod 2^n] * [i.2 == 1 and j.2 == 0] | i, j : Qubits n * Range 2 |]',
         '[| -1/2 * [i.1 == 0 and j.1 == 1] * [j.2 == (i.2 + 1) mod 2^n] | i, j : Range 2 * Qubits n |]')
OTHERS = {
    'a left and a right selector': (f'{E01} kron {MIXED[0]} + {MIXED[1]} kron {E10}', None),
    # (I + S) ⊗ E(1, 0) beside −E(0, 1) ⊗ I: σ₁ = 1, where a mixed reading would claim σ₁(I + S) = 2
    'a left and a right selector, cancelling': (
        f'{E01} kron [| ([i.1 == j.1] + [j.1 == (i.1 + 1) mod 2^n]) * [i.2 == 1 and j.2 == 0] '
        f'| i, j : Qubits n * Range 2 |] + [| -1 * [i.1 == 0 and j.1 == 1] * [j.2 == i.2] '
        f'| i, j : Range 2 * Qubits n |] kron {E10}', None),
    'a tall part on the left of S': ('[| [i == j] | i : Qubits (n + 1), j : Qubits n |] kron ' + S +
                                     ' + [| [i == j + 2^n] | i : Qubits (n + 1), j : Qubits n |] kron ' + T, True),
    'a wide part on the left of S': ('[| [j == i] | i : Qubits n, j : Qubits (n + 1) |] kron ' + S +
                                     ' + [| [j == i + 2^n] | i : Qubits n, j : Qubits (n + 1) |] kron ' + T, True),
    'selectors at both ends': (f'{E01} kron {SHIFT} kron {E10} + {E10} kron {BACK} kron {E01}', False),
}


@pytest.mark.parametrize('name', sorted(OTHERS))
def test_the_review_cases(name):
    """Sound at every result and simulated; where the blocks are expected, on the frontier with that orientation."""
    body, low = OTHERS[name]
    prog, report, simulated = compiled(f'param n >= 1\n{body}\n', {'n': SIZES})
    expect_sound_and_simulated(prog, report, simulated, SIZES)
    if low is not None:
        blocks = [r for r in report['frontier'] if 'blocks⟨Schur' in r['realization']]
        assert blocks, [r['realization'][:120] for r in report['frontier']]
        assert all((', low⟩' in r['realization']) == low for r in blocks), [r['realization'][:120] for r in blocks]


def dense(size: int) -> str:
    """A dense parameter-free selector, size × size, every entry nonzero."""
    entries = ', '.join(str(1 + (3 * a + 5 * b) % 7) for a in range(size) for b in range(size))
    return (f'table d : Range {size} * Range {size} -> Value = ({entries})\n'
            f'[| d[i, j] | i, j : Range {size} |] kron {SHIFT}\n')


def cycle(size: int) -> str:
    """A permutation selector (size entries: the cycle i → i + 1) ⊗ the shift, plus the identity's diagonal block."""
    return (f'[| [j == (i + 1) mod {size}] | i, j : Range {size} |] kron {SHIFT} + '
            f'[| (1/2) * [i == 0 and j == 0] | i, j : Range {size} |] kron {BACK}\n')


def test_a_dense_selector_is_no_blocks():
    _, report, _ = compiled('param n >= 1\n' + dense(16), {'n': [2]})
    assert not any('blocks⟨Schur' in r['realization'] for r in report['frontier'])


def test_a_permutation_selectors_work():
    """The blocks of L = 16 and 32 (K = L + 1 terms): the preparations' angles 2^(w(L) + w(K + 2)) grow as L·K, and the
    compile's expressions with them, at most about fourfold from 16 to 32."""
    work = {}
    for size in (16, 32):
        _, report, _ = compiled('param n >= 1\n' + cycle(size), {'n': [2]})
        assert any('blocks⟨Schur' in r['realization'] for r in report['frontier'])
        work[size] = report['work']['expressions']
    assert work[32] <= 5 * work[16], work
