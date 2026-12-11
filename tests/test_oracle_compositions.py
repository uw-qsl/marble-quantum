"""Family 3 of the oracle tests: compositions. Small pieces of families 1 and 2, each a comprehension on R = Qubits n
or Range N (a diagonal of complex squares, a shift by a root of a negative value, a dense phase, the Walsh matrix, a
masked block, a triangle, a band, a weighted anti-diagonal, a Gaussian, a piece that vanishes), combined by sums,
differences, matrix products, Kronecker products and scalar multiples: also nested scales, a scale by 0, by a negative,
a complex number, the size, a root and a phase; a piece with itself (A + A, A @ A, A kron A, A - A) and with its
negation, conjugate, transpose and adjoint; and three pieces. Each program is checked at n = 0, 1, 2, 3 or
N = 1, 2, 3, 5 (a Kronecker product of three at the smaller three).

The expectation is the composition computed by numpy on the pieces' matrices, each built by tests/oracle_matrices.py
from its entry with Python's own numbers; a scale is read the same way; σ₁ is numpy's. Every frontier member is held
to it (α a real number at least σ₁, the lower bounds at most σ₁, hi at least σ₁, a tight claim's constant),
every written circuit is read and compared with it, and integration.check holds the rest of the report to the front
end's denotation, the same matrix."""
import pytest
import numpy as np

import oracle_matrices as O

SIZE = {'Qubits n': 'n', 'Range N': 'N'}
DIMENSION = {'Qubits n': '2^n', 'Range N': 'N'}
REGISTERS = ('Qubits n', 'Range N')

PIECES = ['(i - 2 + im)^2 * [i == j]', 'sqrt(i - 2) * [i == j + 1]', 'phase(i * j, 4)', '(-1)^parity(i & j)',
          '[i & 5 == j & 5]', '(i + 1) * [i <= j]', '(i - j) * [i <= j + 1] * [j <= i + 1]', 'im * [i + j == {d} - 1]',
          'exp(-(i - j) * (i - j))', '[i == j]', '[i == (j + 1) mod {d}]', '({s} - 2) * [i == j]']
SCALARS = ['0', '-1', 'im', '(2 - im)', '{s}', '1/2', 'sqrt(2)', '(2^{s} + im)^2', 'phase({s}, 8)', 'sqrt(-2)']

# (the composition in MARBLE, the same in numpy): A, B, C the pieces, c and e scalars
ON_TWO = [('{A} + {B}', lambda A, B, C, c, e: A + B),
          ('{A} - {B}', lambda A, B, C, c, e: A - B),
          ('{A} @ {B}', lambda A, B, C, c, e: A @ B),
          ('{A} kron {B}', lambda A, B, C, c, e: np.kron(A, B)),
          ('{c} * {A} + {B}', lambda A, B, C, c, e: c * A + B),
          ('{A} @ ({c} * {B})', lambda A, B, C, c, e: A @ (c * B)),
          ('({c} * {A}) kron {B}', lambda A, B, C, c, e: np.kron(c * A, B)),
          ("{A}' @ {B}", lambda A, B, C, c, e: A.conj().T @ B)]
ON_ONE = [('{c} * {A}', lambda A, B, C, c, e: c * A),
          ('{c} * ({e} * {A})', lambda A, B, C, c, e: c * (e * A)),
          ('{c} * ({c} * {A})', lambda A, B, C, c, e: c * (c * A)),
          ('({c} * {A}) @ ({c} * {A})', lambda A, B, C, c, e: (c * A) @ (c * A)),
          ('{A} + {A}', lambda A, B, C, c, e: A + A),
          ('{A} - {A}', lambda A, B, C, c, e: A - A),
          ('{A} @ {A}', lambda A, B, C, c, e: A @ A),
          ('{A} kron {A}', lambda A, B, C, c, e: np.kron(A, A)),
          ('{A} + (-{A})', lambda A, B, C, c, e: A - A),
          ('{A} + conj({A})', lambda A, B, C, c, e: A + A.conj()),
          ("{A} @ {A}'", lambda A, B, C, c, e: A @ A.conj().T),
          ("{A}' @ {A}", lambda A, B, C, c, e: A.conj().T @ A),
          ('{A} - transpose({A})', lambda A, B, C, c, e: A - A.T),
          ("{A} + {A}'", lambda A, B, C, c, e: A + A.conj().T),
          ('{c} * {A} - {c} * {A}', lambda A, B, C, c, e: c * A - c * A),
          ('conj({c} * {A})', lambda A, B, C, c, e: (c * A).conj())]
ON_THREE = [('{A} + {B} + {C}', lambda A, B, C, c, e: A + B + C),
            ('{A} @ {B} @ {C}', lambda A, B, C, c, e: A @ B @ C),
            ('({A} + {B}) @ {C}', lambda A, B, C, c, e: (A + B) @ C),
            ('{A} @ ({B} - {C})', lambda A, B, C, c, e: A @ (B - C)),
            ('{A} kron ({B} + {C})', lambda A, B, C, c, e: np.kron(A, B + C)),
            ('{A} kron {B} kron {C}', lambda A, B, C, c, e: np.kron(np.kron(A, B), C))]


def cases():
    """(composition index, pieces, scalars, register): each composition of two on the pieces paired by a stride, each
    of one on every piece, each of three on triples by a stride; the scalars and the register turn with them."""
    out = []
    p, s = len(PIECES), len(SCALARS)
    for k, _ in enumerate(ON_TWO):
        for a in range(p):
            out.append((('two', k), (a, (a + 3 * k + 1) % p, 0), ((a + k) % s, (a + 2 * k + 1) % s), (a + k) % 2))
    for k, _ in enumerate(ON_ONE):
        for a in range(p):
            out.append((('one', k), (a, 0, 0), ((a + k) % s, (3 * a + k + 2) % s), (a + k + 1) % 2))
    for k, _ in enumerate(ON_THREE):
        for a in range(0, p, 2):
            out.append((('three', k), (a, (a + 5) % p, (a + 7 + k) % p), ((a + k) % s, 0), (a + k) % 2))
    return [(kind, pieces, scalars, REGISTERS[r]) for kind, pieces, scalars, r in out]


TABLES = {'two': ON_TWO, 'one': ON_ONE, 'three': ON_THREE}


def compose(kind, pieces, scalars, register):
    """(source, the expectation at a point, the sizes)."""
    form, numpy_form = TABLES[kind[0]][kind[1]]
    names = {'s': SIZE[register], 'd': DIMENSION[register]}
    entries = [PIECES[x].format(**names) for x in pieces]
    texts = [SCALARS[x].format(**names) for x in scalars]
    marble = form.format(**{name: f'[| {entry} | i, j : {register} |]' for name, entry in zip('ABC', entries)},
                         c=texts[0], e=texts[1])
    source = f'param {SIZE[register]}\n{marble}\n'

    def want(point):
        d = O.dimension(register, point)
        mats = [O.matrix(entry, d, d, **point) for entry in entries]
        c, e = (O.matrix(text, 1, 1, **point)[0, 0] for text in texts)
        return numpy_form(*mats, c, e)
    sizes = O.sizes_of(register)
    if form.count('kron') == 2:
        sizes = sizes[:3]
    return source, want, sizes


CASES = cases()


def name(case):
    kind, pieces, scalars, register = case
    return compose(kind, pieces, scalars, register)[0].splitlines()[1]


@pytest.mark.parametrize('kind, pieces, scalars, register', CASES, ids=[name(c) for c in CASES])
def test_every_claim_is_held_to_the_composed_matrix(kind, pieces, scalars, register):
    source, want, sizes = compose(kind, pieces, scalars, register)
    assert O.check(source, sizes, want) == []
