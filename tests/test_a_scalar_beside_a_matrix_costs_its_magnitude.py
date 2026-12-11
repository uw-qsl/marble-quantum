"""A scalar beside a matrix costs its magnitude, whether it is written, 1, absent or negative: the least alpha of
c * M is |c| times that of M. A rule or construction whose left side or condition holds when a scalar is written and
not when it is 1 (image extraction's exclusion of matrices of a function: the bare pin [j == (i + 1) mod N] on N by
N + 1 cost 2 sqrt 3 where 5 * it cost 5) shows as a bare matrix dearer than its scaled spelling divided by |c|, or the
reverse. The generator: matrices of a function (shifts, wrap-arounds, reflections, strides at several moduli), a
bracket beside a conditional and beside weights, a sum, on square and on unequal extents, at two sizes, each at the
scalars below. The least alpha of the frontier is compared; the scale is the program's, parenthesized."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

SHAPES = {
    'N x N + 1': 'i : Range N, j : Range (N + 1)',
    'N + 1 x N': 'i : Range (N + 1), j : Range N',
    'N x N': 'i, j : Range N',
}
BODIES = [
    '[j == i]', '[j == i + 1]', '[j == (i + 1) mod N]', '[j == (i + 1) mod (N + 1)]', '[j == 2 * i]',
    '[j == (2 * i) mod N]', '[i == (j + 1) mod N]', '[j == N - 1 - i]', '[j == (i + 2) mod N]', '[i < j]',
    '[j == (i + 1) mod N] * [i != j]', '[j == (i + 1) mod N] * (if i == j then 3 else 5)', '[j == i] * (i + 1)',
    '[j == (i + 1) mod N] * (i + 1)', '[j == i] * [i < 2]', '[i == j] * (j + 2) * (i + 1)', '(i + 1) * (j + 1)',
    '[j == (i + 1) mod N] * j', '[j == (i + 1) mod N] + [j == i]',
]
SCALARS = [('1', 1.0), ('3', 3.0), ('-3', 3.0), ('(1 / 2)', 0.5), ('-1', 1.0)]


def least_alpha(body: str, shape: str, size: int, scalar: str | None) -> float | None:
    entry = body if scalar is None else f'({scalar}) * ({body})'
    source = f'param N >= 1\n[| {entry} | {SHAPES[shape]} |]\n'
    text, _, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_source(source)), {'N': [str(size)]},
                                                    lower=False)
    assert not failed, diagnostics
    frontier = json.loads(text)['frontier']
    return min(float(m['alpha']['decimal'][0]) for m in frontier) if frontier else None


@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('body', BODIES)
def test_a_scalar_beside_a_matrix_costs_its_magnitude(body, shape):
    for size in (1, 3):
        bare = least_alpha(body, shape, size, None)
        if not bare:
            continue
        for scalar, magnitude in SCALARS:
            scaled = least_alpha(body, shape, size, scalar)
            assert scaled is not None, (body, shape, size, scalar)
            assert abs(scaled - magnitude * bare) <= 1e-6 * max(scaled, magnitude * bare), \
                (body, shape, size, scalar, 'bare', bare, 'scaled', scaled, 'expected', magnitude * bare)
