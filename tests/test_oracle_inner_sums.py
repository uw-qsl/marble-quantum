"""Family 4 of the oracle tests: inner sums with closed forms. A program holds `sum t : Range N. f(i, t)` (or over
Qubits n, or two binders) in its entry, on a diagonal or as the full matrix, for polynomial, alternating, complex,
phase and cancelling summands, sums of brackets (which count), a sum empty at some rows or empty everywhere, a product,
and sums over matrices. Each program is checked at N = 1, 2, 3, 5 or n = 0, 1, 2, 3, and the ones of a declared minimum
from it.

The expectation is each sum's closed form, derived by hand and written below as a Python function of the row, the column
and the size (Σ t = N(N - 1)/2, Σ t² = (N - 1)N(2N - 1)/6, a geometric sum (1 - q^N)/(1 - q), the orthogonality of
characters, the count of a bracket's solutions, ...); σ₁ is numpy's on the matrix of those values. Every frontier
member is held to it (α a real number at least σ₁, the lower bounds at most σ₁, hi at least σ₁, a tight
claim's constant), every written circuit is read and compared with it, and integration.check holds the rest of the
report to the front end's denotation, which must be the same matrix."""
import cmath
import math

import numpy as np
import pytest

import oracle_matrices as O


def s1(N):
    return N * (N - 1) / 2


def s2(N):
    return (N - 1) * N * (2 * N - 1) / 6


def geometric(q, N):
    """Σ_{t < N} q^t = (1 - q^N)/(1 - q), and N where q = 1."""
    return N if abs(q - 1) < 1e-12 else (1 - q ** N) / (1 - q)


def omega(k, m):
    return cmath.exp(2j * math.pi * k / m)


# (entry, register, closed form f(i, j, size)); a diagonal's f is read at i = j only
CASES = [
    ('[i == j] * (sum t : Range N. t)', 'Range N', lambda i, j, N: s1(N) * (i == j)),
    ('[i == j] * (sum t : Range N. t^2)', 'Range N', lambda i, j, N: s2(N) * (i == j)),
    ('[i == j] * (sum t : Range N. (t + i)^2)', 'Range N',
     lambda i, j, N: (s2(N) + 2 * i * s1(N) + N * i * i) * (i == j)),
    ('[i == j] * (sum t : Range N. (-1)^t)', 'Range N', lambda i, j, N: (N % 2) * (i == j)),
    ('[i == j] * (sum t : Range N. (-1)^t * t)', 'Range N',
     lambda i, j, N: ((N - 1) / 2 if N % 2 else -N / 2) * (i == j)),
    ('[i == j] * (sum t : Range N. (t - i))', 'Range N', lambda i, j, N: (s1(N) - N * i) * (i == j)),
    ('[i == j] * (sum t : Range N. im^t)', 'Range N', lambda i, j, N: geometric(1j, N) * (i == j)),
    ('[i == j] * (sum t : Range N. (t + im))', 'Range N', lambda i, j, N: (s1(N) + 1j * N) * (i == j)),
    ('[i == j] * (sum t : Range N. phase(t * i, 3))', 'Range N', lambda i, j, N: geometric(omega(i, 3), N) * (i == j)),
    ('[i == j] * (sum t : Range N. (2 * im)^t / 2^t)', 'Range N', lambda i, j, N: geometric(1j, N) * (i == j)),
    ('[i == j] * (sum t : Range N. [t < i])', 'Range N', lambda i, j, N: i * (i == j)),
    ('[i == j] * (sum t : Range N. [t <= i] * t)', 'Range N', lambda i, j, N: i * (i + 1) / 2 * (i == j)),
    ('[i == j] * (sum t : Range N. [t < i] * 2^t)', 'Range N', lambda i, j, N: (2 ** i - 1) * (i == j)),
    ('[i == j] * (sum t : Range N. [t < 0] * (t + 1))', 'Range N', lambda i, j, N: 0),
    ('[i == j] * (sum t : {x : Range N | x > N}. t + 1)', 'Range N', lambda i, j, N: 0),
    ('[i == j] * (sum s, t : Range N. [s + t == i])', 'Range N', lambda i, j, N: (i + 1) * (i == j)),
    ('[i == j] * (sum s : Range N. sum t : Range N. [s < t])', 'Range N', lambda i, j, N: s1(N) * (i == j)),
    ('[i == j] * (prod t : Range N. 2)', 'Range N', lambda i, j, N: 2 ** N * (i == j)),
    ('[i == j] * (prod t : Range N. (-1))', 'Range N', lambda i, j, N: (-1) ** N * (i == j)),
    ('(sum t : Range N. phase(t * (i - j), N)) / N', 'Range N', lambda i, j, N: float(i == j)),
    ('sum t : Range N. [i <= t] * [t <= j]', 'Range N', lambda i, j, N: max(0, j - i + 1)),
    ('sum t : Range N. [i == t] * [t == j]', 'Range N', lambda i, j, N: float(i == j)),
    ('sum t : Range N. ([t == i] - [t == j])', 'Range N', lambda i, j, N: 0),
    ('sum t : Range N. [i + t == j]', 'Range N', lambda i, j, N: float(j >= i)),
    ('sum t : Range N. [t == (i + j) mod N]', 'Range N', lambda i, j, N: 1),
    ('sum t : Range N. (i + t) * (j - t)', 'Range N', lambda i, j, N: N * i * j + (j - i) * s1(N) - s2(N)),
    ('sum t : Range N. phase(t * i, N) * phase(-t * j, N)', 'Range N', lambda i, j, N: N * (i == j)),
    ('[i == j] * (sum t : Qubits n. bit(t, 0))', 'Qubits n', lambda i, j, n: (2 ** (n - 1) if n else 0) * (i == j)),
    ('[i == j] * (sum t : Qubits n. (-1)^parity(t & i))', 'Qubits n', lambda i, j, n: 2 ** n * (i == 0) * (i == j)),
    ('(sum t : Qubits n. (-1)^parity(t & (i xor j))) / 2^n', 'Qubits n', lambda i, j, n: float(i == j)),
    ('sum t : Qubits n. (-1)^parity(t & i) * (-1)^parity(t & j)', 'Qubits n', lambda i, j, n: 2 ** n * (i == j)),
    ('[i == j] * (sum t : Qubits n. t)', 'Qubits n', lambda i, j, n: s1(2 ** n) * (i == j)),
    ('[i == j] * (sum t : Range N. (t + 1) * im^t)', 'Range N',
     lambda i, j, N: (1 - (N + 1) * 1j ** N + N * 1j ** (N + 1)) / (1 - 1j) ** 2 * (i == j)),
    ('[i == j] * (sum t : Range N. conj(phase(t, 8)))', 'Range N',
     lambda i, j, N: geometric(omega(-1, 8), N) * (i == j)),
    ('[i == j] * (sum t : Range N. (-1)^t * (t + i))', 'Range N',
     lambda i, j, N: (((N - 1) / 2 if N % 2 else -N / 2) + i * (N % 2)) * (i == j)),
    ('[i == j] * (sum t : Range N. (t - (N - 1) / 2))', 'Range N', lambda i, j, N: 0),
    ('[i == j] * (sum t : Range N. t * (N - 1 - t))', 'Range N', lambda i, j, N: ((N - 1) * s1(N) - s2(N)) * (i == j)),
    ('[i == j] * (sum t : Range N. 2^t)', 'Range N', lambda i, j, N: (2 ** N - 1) * (i == j)),
    ('[i == j] * (sum t : Range N. (1/2)^t)', 'Range N', lambda i, j, N: (2 - 2 ** (1 - N)) * (i == j)),
    ('[i == j] * (sum t : Range N. (-2)^t)', 'Range N', lambda i, j, N: (1 - (-2) ** N) / 3 * (i == j)),
    ('[i == j] * (sum t : Range N. (t + im)^2)', 'Range N', lambda i, j, N: (s2(N) + 2j * s1(N) - N) * (i == j)),
    ('[i == j] * (sum t : Range N. (t + im) * (t - im))', 'Range N', lambda i, j, N: (s2(N) + N) * (i == j)),
    ('[i == j] * (sum t : Range N. (i - t)^2)', 'Range N',
     lambda i, j, N: (N * i * i - 2 * i * s1(N) + s2(N)) * (i == j)),
    ('[i == j] * (sum s, t : Range N. (s - t))', 'Range N', lambda i, j, N: 0),
    ('[i == j] * (sum s, t : Range N. [s == t] * (s + 1))', 'Range N', lambda i, j, N: (s1(N) + N) * (i == j)),
    ('[i == j] * (sum t : Range N. [2 * t == i])', 'Range N', lambda i, j, N: float(i % 2 == 0) * (i == j)),
    ('[i == j] * (sum t : Range N. [t * t == i])', 'Range N',
     lambda i, j, N: float(math.isqrt(i) ** 2 == i) * (i == j)),
    ('sum t : Range N. (i - t) * (j - t)', 'Range N', lambda i, j, N: N * i * j - (i + j) * s1(N) + s2(N)),
    ('sum t : Range N. [i == t] * (t + 1) * [j == t]', 'Range N', lambda i, j, N: (i + 1) * (i == j)),
    ('sum t : Range N. [t < i] * [t < j]', 'Range N', lambda i, j, N: min(i, j)),
    ('sum t : Range N. ([t <= i] - [t < j])', 'Range N', lambda i, j, N: i + 1 - j),
    ('[i == j] * (sum t : Qubits n. parity(t))', 'Qubits n', lambda i, j, n: (2 ** (n - 1) if n else 0) * (i == j)),
    ('[i == j] * (sum t : Qubits n. [t & i == t])', 'Qubits n', lambda i, j, n: 2 ** bin(i).count('1') * (i == j)),
    ('sum t : Qubits n. [t & i == t] * [t & j == t]', 'Qubits n', lambda i, j, n: 2 ** bin(i & j).count('1')),
]
# sums over matrices: (program after the declarations, register, closed form)
MATRIX_SUMS = [
    ('sum c : Range 3. [| [i == j + c] | i, j : Range N |]', 'Range N', lambda i, j, N: float(0 <= i - j <= 2)),
    ('sum c : Range N. [| [i == c] * [j == c] | i, j : Range N |]', 'Range N', lambda i, j, N: float(i == j)),
    ('sum c : Range N. (c + 1) * [| [i == j] | i, j : Range N |]', 'Range N', lambda i, j, N: (s1(N) + N) * (i == j)),
    ('sum c : Range N. phase(c, N) * [| [i == j] | i, j : Range N |]', 'Range N',
     lambda i, j, N: (1.0 if N == 1 else 0.0) * (i == j)),
    ('(1 / 2^n) * (sum c : Qubits n. [| [i == j xor c] | i, j : Qubits n |])', 'Qubits n', lambda i, j, n: 1 / 2 ** n),
]
# a declared or inferred minimum, checked from it
AT_A_MINIMUM = [
    ('param N >= 2', '[i == j] * (sum t : Range (N - 1). t)', 'Range N', (2, 3, 5),
     lambda i, j, N: s1(N - 1) * (i == j)),
    ('param n >= 1', '[i == j] * (sum t : Qubits n. (-1)^bit(t, 0))', 'Qubits n', (1, 2, 3), lambda i, j, n: 0),
    ('param N >= 3', 'sum t : Range N. [t < 3] * [i == (j + t) mod N]', 'Range N', (3, 4, 5),
     lambda i, j, N: float((i - j) % N < 3)),
    ('param n', '[i == j] * (sum t : Range n. bit(i, t))', 'Qubits n', (1, 2, 3),          # Range n: n >= 1, inferred
     lambda i, j, n: bin(i).count('1') * (i == j)),
]
SIZE = {'Qubits n': 'n', 'Range N': 'N'}
# refusals that name a limit (the kind asserted): none. The identity written as a sum of phases, whose circuit at N = 5
# needs an angle arg(1/5 + 2/5·cos(2π/5) - ...), is written: an angle of π and arccos, arctan and arg of algebraic values
# is decided exactly (ExactExprs::pi_multiple_of).
REFUSES = {}


def expectation(register, closed_form):
    def want(point):
        d = O.dimension(register, point)
        size = point[SIZE[register]]
        return np.array([[closed_form(i, j, size) for j in range(d)] for i in range(d)], dtype=complex)
    return want


@pytest.mark.parametrize('entry, register, closed_form', CASES, ids=[c[0] for c in CASES])
def test_every_claim_is_held_to_the_closed_form_of_the_sum(entry, register, closed_form):
    source = f'param {SIZE[register]}\n[| {entry} | i, j : {register} |]\n'
    refused = O.check(source, O.sizes_of(register), expectation(register, closed_form), REFUSES.get(entry))
    assert bool(refused) == (entry in REFUSES), refused


@pytest.mark.parametrize('program, register, closed_form', MATRIX_SUMS, ids=[c[0] for c in MATRIX_SUMS])
def test_a_sum_over_matrices_is_held_to_its_closed_form(program, register, closed_form):
    source = f'param {SIZE[register]}\n{program}\n'
    assert O.check(source, O.sizes_of(register), expectation(register, closed_form)) == []


@pytest.mark.parametrize('declaration, entry, register, sizes, closed_form', AT_A_MINIMUM,
                         ids=[c[1] for c in AT_A_MINIMUM])
def test_a_sum_of_a_declared_minimum_is_held_from_the_minimum(declaration, entry, register, sizes, closed_form):
    source = f'{declaration}\n[| {entry} | i, j : {register} |]\n'
    points = [{SIZE[register]: v} for v in sizes]
    assert O.check(source, points, expectation(register, closed_form)) == []
