"""Family 5 of the oracle tests: powers of a matrix and written chains. A power is A @ A @ ... @ A written out, 2 to 6
factors, for a shift, a cyclic shift, a complex diagonal, the Walsh matrix, a band and a triangle. A chain starts from a
piece and applies 2 to 6 operations in turn, each one of: add or subtract a piece, multiply by a piece on either side,
scale (by a negative, complex, root, phase or size, or twice by one scale), the adjoint, the conjugate, the transpose,
the negation, the square of the chain so far, its double; some chains end in a Kronecker product with a 2 × 2 piece.
The operations and pieces are taken by strides, so the enumeration is fixed. Each program is checked at n = 0, 1, 2, 3
or N = 1, 2, 3, 5.

The expectation is the same chain computed by numpy, step by step, on the pieces' matrices, each built by
tests/oracle_matrices.py from its entry with Python's own numbers; σ₁ is numpy's. Every frontier member is held to it
(α a real number at least σ₁, the lower bounds at most σ₁, hi at least σ₁, a tight claim's constant), every
written circuit is read and compared with it, and integration.check holds the rest of the report to the front end's
denotation, the same matrix."""
import numpy as np
import pytest

import oracle_matrices as O

SIZE = {'Qubits n': 'n', 'Range N': 'N'}
DIMENSION = {'Qubits n': '2^n', 'Range N': 'N'}
REGISTERS = ('Qubits n', 'Range N')

POWERED = ['[i == j + 1]', '[i == (j + 1) mod {d}]', '(i - 1 + im) * [i == j]', '(-1)^parity(i & j)',
           '[i <= j + 1] * [j <= i + 1]', '(i + 1) * [i <= j]']
PIECES = ['[i == j + 1]', '(i - 2 + im)^2 * [i == j]', 'phase(i * j, 4)', '[i & 5 == j & 5]', 'sqrt(i - 2) * [i == j]',
          '(i - j) * [i <= j + 1] * [j <= i + 1]', '[i == (j + 1) mod {d}]', '({s} - 2) * [i == j]']
SCALARS = ['-1', 'im', '(2 - im)', 'sqrt(-2)', 'phase({s}, 8)', '{s}', '1/2', '({s} - 1 + im)']
FINAL = '[| (1 + [i == j]) * phase(i * j, 3) | i, j : Range 2 |]'

# (the step in MARBLE, the same in numpy): X the chain so far, P a piece, c a scale
STEPS = [('({X}) + {P}', lambda X, P, c: X + P),
         ('({X}) - {P}', lambda X, P, c: X - P),
         ('({X}) @ {P}', lambda X, P, c: X @ P),
         ('{P} @ ({X})', lambda X, P, c: P @ X),
         ('{c} * ({X})', lambda X, P, c: c * X),
         ("({X})'", lambda X, P, c: X.conj().T),
         ('conj({X})', lambda X, P, c: X.conj()),
         ('transpose({X})', lambda X, P, c: X.T),
         ('-({X})', lambda X, P, c: -X),
         ('({X}) @ ({X})', lambda X, P, c: X @ X),
         ('({X}) + ({X})', lambda X, P, c: X + X),
         ('{c} * ({c} * ({X}))', lambda X, P, c: c * (c * X))]


def written_sequences():
    """(depth, the steps, the pieces, the scales, register, a final Kronecker product): twelve chains at each depth
    from 2 to 6, steps, pieces and scales taken by strides."""
    out = []
    for depth in range(2, 7):
        for seed in range(12):
            steps = [(7 * seed + 3 * k + depth) % len(STEPS) for k in range(depth)]
            pieces = [(5 * seed + 2 * k + depth) % len(PIECES) for k in range(depth + 1)]
            scales = [(3 * seed + k) % len(SCALARS) for k in range(depth)]
            out.append((steps, pieces, scales, REGISTERS[(seed + depth) % 2], seed % 4 == 3))
    return out


def written_sequence(steps, pieces, scales, register, final):
    """(source, the expectation at a point)."""
    names = {'s': SIZE[register], 'd': DIMENSION[register]}
    entries = [PIECES[p].format(**names) for p in pieces]
    texts = [SCALARS[c].format(**names) for c in scales]
    marble = f'[| {entries[0]} | i, j : {register} |]'
    for k, step in enumerate(steps):
        marble = STEPS[step][0].format(X=marble, P=f'[| {entries[k + 1]} | i, j : {register} |]', c=texts[k])
    if final:
        marble = f'({marble}) kron {FINAL}'
    source = f'param {SIZE[register]}\n{marble}\n'

    def want(point):
        d = O.dimension(register, point)
        mats = [O.matrix(entry, d, d, **point) for entry in entries]
        x = mats[0]
        for k, step in enumerate(steps):
            x = STEPS[step][1](x, mats[k + 1], O.matrix(texts[k], 1, 1, **point)[0, 0])
        if final:
            x = np.kron(x, O.matrix('(1 + [i == j]) * phase(i * j, 3)', 2, 2))
        return x
    return source, want


def power(piece, k, register):
    entry = POWERED[piece].format(s=SIZE[register], d=DIMENSION[register])
    source = f'param {SIZE[register]}\n' + ' @ '.join([f'[| {entry} | i, j : {register} |]'] * k) + '\n'

    def want(point):
        d = O.dimension(register, point)
        return np.linalg.matrix_power(O.matrix(entry, d, d, **point), k)
    return source, want


POWERS = [(piece, k, REGISTERS[(piece + k) % 2]) for piece in range(len(POWERED)) for k in range(2, 7)]
CHAINS = written_sequences()


@pytest.mark.parametrize('piece, k, register', POWERS, ids=[f'{POWERED[p]}^{k} {r}' for p, k, r in POWERS])
def test_a_written_power_is_held_to_the_power_of_the_matrix(piece, k, register):
    source, want = power(piece, k, register)
    assert O.check(source, O.sizes_of(register), want) == []


@pytest.mark.parametrize('steps, pieces, scales, register, final', CHAINS,
                         ids=[written_sequence(*c)[0].splitlines()[1][:150] for c in CHAINS])
def test_a_written_chain_is_held_to_the_chain_of_matrices(steps, pieces, scales, register, final):
    source, want = written_sequence(steps, pieces, scales, register, final)
    assert O.check(source, O.sizes_of(register), want) == []
