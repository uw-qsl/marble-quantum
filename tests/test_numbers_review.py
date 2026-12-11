"""Hand-derived programs of the numbers: programs written with each value derived by hand
before MARBLE ran, held to the front end's denotation, the oracle and the compiled circuits; and the programs whose
circuit must stay polylog, compiled past any per-value size.

The finds, each now held to its value: a phase of a fraction (phase(i/3, 1): its bits' angles read as whole turns)
must not be the identity or refused; a number power must not split into an integer power at -1 (2^([i < 2] - 1): 2^-1
is a fraction); a bit position of a number must not be refused (bit(j, n/2): shl of the scalar n/2); and 2^(-i),
phase(i/2^n, 1) and phase(i·j/N, 1) must not be built by the per-value loader, which is not polylog."""
import cmath
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numbers_oracle as O  # noqa: E402
from numbers_circuits import circuit  # noqa: E402


def diag(f):
    return lambda i, j: f(i) if i == j else 0


def turns(t):
    return cmath.exp(2j * cmath.pi * t)


def bit(x, k):
    return (x >> k) & 1


def ranged(body):
    return f'param N\n[| {body} | i, j : Range N |]'


def qubits(body, param='param n'):
    return f'{param}\n[| {body} | i, j : Qubits n |]'


# (name, program, parameters, consts, the value by hand, its rows)
FINDS = [
    ('phase(i/3, 1)', ranged('[i == j] * phase(i / 3, 1)'), {'N': 4}, {}, diag(lambda i: turns(i / 3)), 4),
    ('phase(i/3, 2)', ranged('[i == j] * phase(i / 3, 2)'), {'N': 4}, {}, diag(lambda i: turns(i / 6)), 4),
    ('phase(i/2, 4)', ranged('[i == j] * phase(i / 2, 4)'), {'N': 5}, {}, diag(lambda i: turns(i / 8)), 5),
    ('phase(3i/2, 4)', ranged('[i == j] * phase(i * 3 / 2, 4)'), {'N': 5}, {}, diag(lambda i: turns(3 * i / 8)), 5),
    ('phase(i/3 + 1/5, 1)', ranged('[i == j] * phase(i / 3 + 1 / 5, 1)'), {'N': 4}, {},
     diag(lambda i: turns(i / 3 + 1 / 5)), 4),
    ('phase(i/2^n, 1)', qubits('[i == j] * phase(i / 2^n, 1)'), {'n': 3}, {}, diag(lambda i: turns(i / 8)), 8),
    ('phase(i*2^(0-n), 1)', qubits('[i == j] * phase(i * 2^(0 - n), 1)'), {'n': 3}, {}, diag(lambda i: turns(i / 8)),
     8),
    ('phase(i*0.5^n, 1)', qubits('[i == j] * phase(i * 0.5^n, 1)'), {'n': 3}, {}, diag(lambda i: turns(i / 8)), 8),
    ('phase(-(i/2^n), 1)', qubits('[i == j] * phase(-(i / 2^n), 1)'), {'n': 3}, {}, diag(lambda i: turns(-i / 8)), 8),
    ('phase(i*t, 1)', 'param N\nconst t\n[| [i == j] * phase(i * t, 1) | i, j : Range N |]', {'N': 4},
     {'t': Fraction(1, 3)}, diag(lambda i: turns(i / 3)), 4),
    ('DFT phase(ij/N, 1)', ranged('phase(i * j / N, 1) / sqrt(N)'), {'N': 3}, {},
     lambda i, j: turns(i * j / 3) / math.sqrt(3), 3),
    ('QFT phase(ij/2^n, 1)', qubits('phase(i * j / 2^n, 1) / sqrt(2^n)'), {'n': 2}, {},
     lambda i, j: turns(i * j / 4) / 2, 4),
    ('2^([i<2] - 1)', ranged('[i == j] * 2^([i < 2] - 1)'), {'N': 4}, {}, diag(lambda i: 1 if i < 2 else 0.5), 4),
    ('2^(i/1 - 1)', ranged('[i == j] * 2^(i / 1 - 1)'), {'N': 4}, {}, diag(lambda i: 2.0 ** (i - 1)), 4),
    ('3^([i<2] - 1)', ranged('[i == j] * 3^([i < 2] - 1)'), {'N': 4}, {}, diag(lambda i: 1 if i < 2 else 1 / 3), 4),
    ('2^(e[bit(i,0)] - 1)', 'param N\ntable e : Range 2 -> Value = (0, 1)\n'
     '[| [i == j] * 2^(e[bit(i, 0)] - 1) | i, j : Range N |]', {'N': 4}, {}, diag(lambda i: 1 if i % 2 else 0.5), 4),
    ('2^([N<3] - 1)', ranged('[i == j] * 2^([N < 3] - 1)'), {'N': 4}, {}, diag(lambda i: 0.5), 4),
    ('2^(i[N>1] - 2)', ranged('[i == j] * 2^(i * [N > 1] - 2)'), {'N': 4}, {}, diag(lambda i: 2.0 ** (i - 2)), 4),
    ('(-2)^([i<2] - 1)', ranged('[i == j] * (0 - 2)^([i < 2] - 1)'), {'N': 4}, {},
     diag(lambda i: 1 if i < 2 else -0.5), 4),
    ('2^(0-i)', qubits('[i == j] * 2^(0 - i)'), {'n': 2}, {}, diag(lambda i: 2.0 ** -i), 4),
    ('2^(n-1-i)', qubits('[i == j] * 2^(n - 1 - i)'), {'n': 2}, {}, diag(lambda i: 2.0 ** (1 - i)), 4),
    ('(1/2)^(0-i)', qubits('[i == j] * (1/2)^(0 - i)'), {'n': 2}, {}, diag(lambda i: 2.0 ** i), 4),
    ('2^(2i)', qubits('[i == j] * 2^(2 * i)'), {'n': 2}, {}, diag(lambda i: 4.0 ** i), 4),
    ('2^(i/2)', qubits('[i == j] * 2^(i / 2)'), {'n': 2}, {}, diag(lambda i: math.sqrt(2) ** i), 4),
    ('(-2)^(0-i)', qubits('[i == j] * (0 - 2)^(0 - i)'), {'n': 2}, {}, diag(lambda i: (-0.5) ** i), 4),
    ('(-1/2)^(i/2), principal', qubits('[i == j] * (0 - 1/2)^(i / 2)'), {'n': 2}, {},
     diag(lambda i: 0.5 ** (i / 2) * cmath.exp(1j * math.pi * i / 2)), 4),
    ('3^(0-i-1)', qubits('[i == j] * 3^(0 - i - 1)'), {'n': 2}, {}, diag(lambda i: 3.0 ** (-i - 1)), 4),
    # 0^t at an exponent exactly 0 must be decided (the circuit would otherwise encode -0.5·I);
    # (b^t)^k and |b^(i·k)| must be decided too (or no file is written); a negative modulus must not go per-value
    ('0^(log 4 - 2 log 2) - 1/2', ranged('[i == j] * (0^(log(4) - 2 * log(2)) - 1/2)'), {'N': 2}, {},
     diag(lambda i: 0.5), 2),
    ('i^(log 4 - 2 log 2)', ranged('[i == j] * i^(log(4) - 2 * log(2))'), {'N': 4}, {}, diag(lambda i: 1), 4),
    ('i * 0^t', ranged('[i == j] * i * 0^(log(4) - 2 * log(2))'), {'N': 4}, {}, diag(lambda i: i), 4),
    ('((-2)^(1/3))^3', ranged('[i == j] * ((0 - 2)^(1/3))^3'), {'N': 2}, {}, diag(lambda i: -2), 2),
    ('((-3)^(1/3))^3', ranged('[i == j] * ((0 - 3)^(1/3))^3'), {'N': 2}, {}, diag(lambda i: -3), 2),
    ('((-2)^(1/5))^5', ranged('[i == j] * ((0 - 2)^(1/5))^5'), {'N': 2}, {}, diag(lambda i: -2), 2),
    ('((-2)^(3/4))^4', ranged('[i == j] * ((0 - 2)^(3/4))^4'), {'N': 2}, {}, diag(lambda i: -8), 2),
    ('((-2)^(1/3))^(-3)', ranged('[i == j] * ((0 - 2)^(1/3))^(0 - 3)'), {'N': 2}, {}, diag(lambda i: -0.5), 2),
    ('((i - 2)^(1/3))^3', ranged('[i == j] * ((i - 2)^(1/3))^3'), {'N': 6}, {}, diag(lambda i: i - 2), 6),
    ('2^(im i)', ranged('[i == j] * 2^(im * i)'), {'N': 4}, {}, diag(lambda k: cmath.exp(1j * k * math.log(2))), 4),
    ('(1/2)^(im i)', ranged('[i == j] * (1/2)^(im * i)'), {'N': 4}, {},
     diag(lambda k: cmath.exp(-1j * k * math.log(2))), 4),
    ('(-1/2)^(im i)', ranged('[i == j] * (0 - 1/2)^(im * i)'), {'N': 4}, {},
     diag(lambda k: math.exp(-k * math.pi) * cmath.exp(-1j * k * math.log(2))), 4),
    ('phase(i/2^n, -1)', qubits('[i == j] * phase(i / 2^n, 0 - 1)'), {'n': 3}, {}, diag(lambda i: turns(-i / 8)), 8),
    ('phase(ij/N, -1)', ranged('phase(i * j / N, 0 - 1) / sqrt(N)'), {'N': 3}, {},
     lambda i, j: turns(-i * j / 3) / math.sqrt(3), 3),
]


@pytest.mark.parametrize('name, text, params, consts, want, rows', FINDS, ids=[f[0] for f in FINDS])
def test_each_find_has_its_value_by_hand(name, text, params, consts, want, rows):
    """The front end's denotation with doubles: a power of 0 to an exponent whose double is 0 (log 4 - 2 log 2) is 1
    there, as a double, marked; the compiler and the oracle decide that exponent exactly."""
    expect = np.array([[complex(want(i, j)) for j in range(rows)] for i in range(rows)])
    assert np.allclose(O.matrix(text, params, consts), expect, atol=1e-9), 'the oracle'
    front = np.asarray(marble.evaluate_with_doubles(marble.check_source(text), params, consts).matrix, dtype=complex)
    assert np.allclose(front, expect, atol=1e-9), f'the front end: {np.round(front, 4)}'
    got, why = circuit(text, params, consts)
    assert why is None, why
    assert np.allclose(got, expect, atol=1e-6), f'the circuits: {np.round(got, 4)}'


# (program, a size past any per-value circuit): the polylog constructions read each spelling (the diagonal's bit
# product a linear exponent, the phase classes a phase's quotient), so no piece falls back
POLYLOG = [
    (qubits('[i == j] * 2^(0 - i)'), {'n': 60}),
    (qubits('[i == j] * 2^(n - 1 - i)'), {'n': 60}),
    (qubits('[i == j] * (1/2)^(0 - i)'), {'n': 60}),
    (qubits('[i == j] * 2^(i / 2)'), {'n': 60}),
    (qubits('[i == j] * 3^(0 - i - 1)'), {'n': 60}),
    (ranged('[i == j] * 2^(i / 1 - 1)'), {'N': 2 ** 40}),
    (qubits('[i == j] * phase(i / 2^n, 1)'), {'n': 60}),
    (qubits('[i == j] * phase(i * 3 / 2^n, 1)'), {'n': 60}),
    (qubits('[i == j] * phase(i * 2^(0 - n), 1)'), {'n': 60}),
    (qubits('[i == j] * phase(i * 0.5^n, 1)'), {'n': 60}),
    (qubits('[i == j] * phase(-(i / 2^n), 1)'), {'n': 60}),
    (qubits('[i == j] * phase(i / 2, 1)'), {'n': 60}),
    (qubits('phase(i * j / 2^n, 1) / sqrt(2^n)'), {'n': 40}),
    (ranged('phase(i * j / N, 1) / sqrt(N)'), {'N': 1000}),
    (qubits('[i == j] * phase(i / 2^n, 0 - 1)'), {'n': 60}),
    (qubits('[i == j] * phase(i, 0 - 2^n)'), {'n': 60}),
]  # bit(j, n / 2) is n div 2's: per-value, so it is not in this list


@pytest.mark.parametrize('source, targets', POLYLOG, ids=[p[0].splitlines()[1] for p in POLYLOG])
def test_each_spelling_has_its_polylog_circuit(source, targets):
    text = core_mlir.program(marble.check_source(source))
    report, _, _, failed = compiler.compile(text, {k: [str(v)] for k, v in targets.items()}, {}, False, False, False)
    report = json.loads(report)
    assert not failed and report['frontier'], report
    assert [w['message'] for w in report['warnings'] if w['code'] == 'fallback'] == []


# The widened fuzzer's finds (tools/fuzz_numbers.py with phases, exp and log, diagonals and Qubits shapes), each held
# to the oracle by the front end and the circuits: a negative real made in doubles lands on the branch the exact value
# takes (sqrt(exp(-i pi)) is -i in all three), a root of unity's root has its modulus decided real
# (arccos(|√(e^(2πi/3))|)), and a constant 0 at the size beside a per-value loader has its bound made (arccos(1 / max|u|)).
FUZZ_PRELUDE = 'param N >= 1\nconst c\ntable w : Range 4 -> Value = (1, -2, 1/2, 3)\n'
WIDENED_FINDS = [
    ('sqrt(phase(((-3/2) / N), 3))', 'Range N', 1),
    ('[i == j] * ((sum k : Range 3. sqrt(phase((-3/2), 1))))', 'Range N', 1),
    ('log(exp(pi * im * phase(N, 2)))', 'Range N', 1),
    ('[i == j] * (sqrt(exp(pi * im * ((-1) + i))))', 'Qubits N', 1),
    ('phase((phase(i, 3) ^ j), 1)', 'Qubits N', 3),
    ('((phase((1/2), 3) ^ (-1/2)) ^ (2 * i))', 'Range N', 2),
    ('[i == j] * (sqrt(phase((i * (-2)), N)))', 'Range N', 3),
    ('phase((N / 3 ^ (i / 2)), (2 ^ N))', 'Qubits N', 1),
    ('[i == j] * ((sqrt(phase((-3/2), 4)) ^ (i / 2)))', 'Qubits N', 1),
    ('[i == j] * (exp(pi * im * ((1/2) ^ (i / 2) + (-3/2))))', 'Range N', 2),
    ('sqrt((exp(pi * im * (1/2)) ^ (-i)))', 'Qubits N', 1),
    ('[i == j] * ((((-2) + sqrt(0)) / sqrt(phase(i, 4))))', 'Qubits N', 1),
    # e^(iπ·x) of a real x by its form (e^y, a power, a const): α 1, not e^(π·e^4) (10^74), whose
    # amplitudes lie below a double's resolution
    ('exp(pi * im * exp((1/2) ^ (i - 2)))', 'Range N', 1),
    ('exp(pi * im * exp(j))', 'Qubits N', 2),
    ('exp(pi * im * ((N / (-2)) ^ (i - j)))', 'Qubits N', 3),
    # a Value table of real literals read in an imaginary exponent: α 2^N, not e^(π·(|w| + 2^N)) (10^13)
    ('exp(pi * im * ((if 2 < j then j else (-2)) - w[1]))', 'Qubits N', 3),
    ('exp(pi * im * (j - w[1]))', 'Qubits N', 3),
    ('[i == j] * (sum k : Range 3. [2 * k == i])', 'Range N', 4),
]


@pytest.mark.parametrize('body, shape, n', WIDENED_FINDS, ids=[f[0] for f in WIDENED_FINDS])
def test_the_widened_fuzzers_finds(body, shape, n):
    text = f'{FUZZ_PRELUDE}[| {body} | i, j : {shape} |]\n'
    consts = {'c': Fraction(-3, 2)}
    want = O.matrix(text, {'N': n}, consts)
    front = np.asarray(marble.evaluate_with_doubles(marble.check_source(text), {'N': n}, consts).matrix, dtype=complex)
    assert np.allclose(front, want, atol=1e-9), f'the front end: {np.round(front, 4)}'
    got, why = circuit(text, {'N': n}, consts)
    assert why is None, why
    assert np.allclose(got, want, atol=1e-6 * max(1.0, float(np.abs(want).max()))), f'the circuits: {np.round(got, 4)}'
