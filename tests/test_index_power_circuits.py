"""An Index power, a size and a table through all three readers at once: the oracle, the front end's denotation and the
compiled circuits. Cases the readers must agree on: a size's 0^n, a table entry of an integer by its form, and a definition's
size, which is read for its own N alone."""
from fractions import Fraction  # noqa: F401
import numpy as np
import pytest

import marble_quantum as marble
import numbers_oracle as O
from numbers_circuits import circuit


CASES = [
    ('param n\n[| (sum k : Range (0^n + 1). k + 1) * [i == j] | i, j : Range 2 |]', [{'n': 0}, {'n': 2}]),
    ('param n\n[| (prod k : Range (0^n + 1). k + 2) * [i == j] | i, j : Range 2 |]', [{'n': 0}, {'n': 2}]),
    ('param n\n[| [j == (sum k : Range (0^n + 1). k + 1)] | i, j : Range 4 |]', [{'n': 0}, {'n': 2}]),
    ('param n\nsum k : Range (0^n + 1). k * [| [i == j] | i, j : Range 2 |]', [{'n': 0}, {'n': 2}]),
    ('param n\n[| (sum k : Range (3 - 2 * 0^n). k + 1) * [i == j] | i, j : Range 2 |]', [{'n': 0}, {'n': 2}]),
    ('param n >= 1\n[| 1 + 0^(n - 1) * i | i, j : Range 2 |]', [{'n': 1}, {'n': 2}]),
    ('param n >= 1\ntable t : Range 2 -> Index = (1 + [1 > 0], 2^(n - 1))\n[| t[i] * [i == j] | i, j : Range 2 |]',
     [{'n': 1}, {'n': 3}]),
    ('table t : Range 2 * Range 2 -> Index = (1, 2, 3, 4)\n[| t[i mod 2, [i > 0]] | i, j : Range 2 |]', [{}]),
    ('[| [(i, j) == (j, [i > 0])] | i, j : Range 2 |]', [{}]),
    ('[| [(j, i) == (2^[i > 0], i)] | i, j : Range 3 |]', [{}]),
    ('param n >= 1\n[| [j == (sum k : Range n. bit(i, k) * 2^(n - 1 - k))] | i, j : Range (2^n) |]', [{'n': 2}, {'n': 3}]),
    ('param n >= 1\n[| [j == (sum k : Range n. ((i div 3^k) mod 3) * 3^(n - 1 - k))] | i, j : Range (3^n) |]', [{'n': 2}]),
    ('sum t : Range 2. [t >= 1] * [| [j == 2^(t - 1)] | i, j : Range 3 |]', [{}]),
    ('dsum t : {t : Range 3 | t >= 1}. [| [j == 2^(t - 1)] | i, j : Range 3 |]', [{}]),
    ('def F(N) = [| [j == 2^(N - 3)] | i, j : Range N |]\nF(8)', [{}]),
]


@pytest.mark.parametrize('text, sizes', CASES, ids=[c[0].splitlines()[-1][:60] for c in CASES])
def test_the_three_readers_agree(text, sizes):
    for params in sizes:
        prog = marble.check_source(text)
        free = {k: v for k, v in params.items() if k not in prog.given}
        want = O.matrix(text + '\n', {**free, **{p: g.value for p, g in prog.given.items()}}, {})
        front = np.asarray(marble.evaluate_with_doubles(prog, free, {}).matrix, dtype=complex)
        assert np.allclose(front, want, atol=1e-9), f'the front end at {params}: {np.round(front, 3)}'
        got, why = circuit(text + '\n', {**free, **{p: g.value for p, g in prog.given.items()}}, {})
        assert why is None, f'at {params}: {why}'
        assert got.shape == want.shape and np.allclose(got, want, atol=1e-6), f'the circuits at {params}: {np.round(got, 3)}'
