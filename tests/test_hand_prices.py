"""The G-examples against their hand prices: the compiler's α must not exceed them
G1, G2 and G11 are reached by the offsets rule."""
import json
import math

import numpy as np
import pytest

import simulated

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

# (name, program, target, hand price)
REACHED = [
    ('G1', 'param N >= 2\n[| [i < j] | i, j : Range N |]', {'N': 4}, 3),
    ('G2', 'param N >= 2\n[| 1 - [j <= i] | i, j : Range N |]', {'N': 4}, 3),
    ('G11', 'param N >= 2\n[| [i.1 == j.1] * exp(-1.0 * ((i.2 - j.2) mod N)) | i, j : Range 2 * Range N |]', {'N': 3},
     1 + math.exp(-1) + math.exp(-2)),  # the hand price 1.503 is this, rounded: σ₁ of the circulant
    ('G3', 'param N >= 2\n[| [i == (j + 1) mod N] | i, j : Range N |]', {'N': 4}, 1),
    ('G5 on Range N', 'param N >= 2\n[| phase(i * j, N) / sqrt(N) | i, j : Range N |]', {'N': 6}, 1),
    ('G5 on Range N at N = 4', 'param N >= 2\n[| phase(i * j, N) / sqrt(N) | i, j : Range N |]', {'N': 4}, 1),
    ('G5 on Range N at a huge N', 'param N >= 2\n[| phase(i * j, N) / sqrt(N) | i, j : Range N |]',
     {'N': 3 ** 80 * 2 ** 7}, 1),
    ('G5 on Qubits n', 'param n >= 1\n[| phase(i * j, 2^n) / sqrt(2^n) | i, j : Qubits n |]', {'n': 2}, 1),
    ('G6', 'param n >= 1\n[| (-1)^parity(i & j) / sqrt(2^n) | i, j : Qubits n |]', {'n': 2}, 1),
    ('G7', 'param n >= 1\n[| prod k : Range n. (if bit(i, k) == bit(j, k) then 1 - 1/4 else 1/4) | i, j : Qubits n |]',
     {'n': 2}, 1),
    ('G8', 'param N >= 2\n[| 2 * [i == j] - [i == j + 1] - [j == i + 1] | i, j : Range N |]', {'N': 4}, 4),
    ('G10', 'param N >= 1\n[| [i == j] | i, j : Range 2 * Range N |]', {'N': 4}, 1),
    ('G12', 'param N >= 2\n[| [i.1 * j.1 == 1] * [i.2 == (j.2 + 1) mod N] | i, j : Range 2 * Range N |]', {'N': 4}, 1),
    ('G16', 'param n >= 1\n[| [i == (j + 1) mod 2^n] | i : Qubits (n + 1), j : Qubits n |]', {'n': 2}, 1),
    ('G21', '[| [i == (j + 1) mod 3] | i, j : Range 3 |]', {}, 1),
    ('G24', 'param N >= 2\n[| [(i - j) mod N == 1] | i, j : Range N |]', {'N': 4}, 1),
    ('G27', '[| if i == 1 and j == 1 then -1 else 1 | i, j : Range 2 |]', {}, math.sqrt(2)),
    ('G30', 'param n >= 1\ntype V = Range 3\ntable vel : V -> Index = (1, -1, 0)\ntable w : V -> Value = (1/4, 1/4, 1)\n'
     '[| [i == j] | i, j : Qubits n |] kron [| w[a.1] * w[a.2] * w[a.3] * (1 + 3 * (vel[a.1] * vel[b.1] + '
     'vel[a.2] * vel[b.2] + vel[a.3] * vel[b.3])) - [a == b] | a, b : V * V * V |]', {'n': 3}, 5.790087099),
]
def alpha(tmp_path, source, target):
    path = tmp_path / 'g.mb'
    path.write_text(source + '\n')
    program = core_mlir.program(marble.check_file(path))
    report, *_ = compiler.compile(program, {k: [str(v)] for k, v in target.items()}, {}, False, False, False)
    head = json.loads(report)['frontier'][0]
    return float(head['alpha']['decimal'][0]), head['efficient']


@pytest.mark.parametrize('name, source, target, price', REACHED, ids=[r[0] for r in REACHED])
def test_at_or_below_the_hand_price(tmp_path, name, source, target, price):
    a, efficient = alpha(tmp_path, source, target)
    assert a <= price * (1 + 1e-9) and efficient, (name, a, price)


# Each penalty is nonnegative and vanishes at (0, 0). Thus the largest entry modulus
# is exactly exp(0) = 1, also after masking the band or multiplying by a phase.
PENALTIES = [
    '((i - j) / 4)^2',
    '((i - j) / 4)^2.0',
    '((i - j) / 4) * ((i - j) / 4)',
    '((i - j) / 4)^2 + (j / 4)^2',
    '(if i - j >= j - i then i - j else j - i)',
    '0.25 * (i - j)^2',
    '2.0 * (i - j)^2',
    '((i - j)^2) / 16',
]


def check_circuits_and_norm(source, size, members):
    matrix = np.asarray(marble.evaluate_with_doubles(marble.check_source(source), size, {}).matrix, dtype=complex)
    norm = np.linalg.svd(matrix, compute_uv=False)[0]
    for member in members:
        assert float(member['alpha']['decimal'][0]) >= norm * (1 - 1e-9), member['realization']
    simulated.circuits_match(source, size, matrix, frontier='⟨')


@pytest.mark.parametrize('penalty', PENALTIES)
@pytest.mark.parametrize('band', ['', ' * [-3 <= i - j and i - j <= 3]'], ids=['full', 'band'])
@pytest.mark.parametrize('phase', ['', ' * phase(i + j, 4)'], ids=['real', 'phase'])
@pytest.mark.parametrize('n', [1, 2, 3, 20])
def test_exponential_kernel_prices(penalty, band, phase, n):
    source = f'param n\n[| exp(-({penalty})){band}{phase} | i, j : Qubits n |]'
    size = {'n': n}
    rows = 2**n
    frontier = simulated.report(source, size)['frontier']
    assert frontier
    for member in frontier:
        # A sum over offsets pays for each shift, of which there are at most 2N-1.
        price = 2 * rows - 1 if 'Σ' in member['realization'] else rows
        assert float(member['alpha']['decimal'][0]) <= price * (1 + 1e-9), (member['realization'], member['alpha'])
    if n != 20:
        check_circuits_and_norm(source, size, frontier)


@pytest.mark.parametrize('weight, n, modulus', [
    ('exp(-(i + j))', 2, 1),
    ('exp(im * (i - j))', 2, 1),
    ('exp((1 + im) * (i - j))', 2, math.exp(3 * math.sqrt(2))),
    ('exp(((i - j)^2))', 1, math.exp(1)),
    ('exp(((i - j) / 2)^2)', 2, math.exp(9 / 4)),
    ('(i - j) / 4', 2, 3 / 4),
    ('im * (i - j) / (-4)', 2, 3 / 4),
])
def test_entry_loader_keeps_scale_and_the_upper_end(weight, n, modulus):
    source = f'param n\n[| {weight} | i, j : Qubits n |]'
    size = {'n': n}
    frontier = simulated.report(source, size)['frontier']
    loader = next(member for member in frontier if member['realization'] == 'entry loader⟨per-value loader⟩')
    assert float(loader['alpha']['decimal'][0]) == pytest.approx(2**n * modulus, rel=1e-9)
    check_circuits_and_norm(source, size, frontier)


@pytest.mark.parametrize('n', [1, 2, 3, 20])
def test_entry_loader_uses_the_proved_sign_of_an_expanded_square(n):
    source = 'param n\n[| exp(-(i*i - 2*i*j + j*j) / 16) | i, j : Qubits n |]'
    size = {'n': n}
    members = simulated.report(source, size)['frontier']
    loader = next(m for m in members if m['realization'] == 'entry loader⟨per-value loader⟩')
    assert float(loader['alpha']['decimal'][0]) == pytest.approx(2**n)
    if n != 20:
        check_circuits_and_norm(source, size, members)


@pytest.mark.parametrize('exponent, upper', [
    ('(if i < 2*j then i else 2*j)', 3),
    ('-(if i + 2 > 2*j then i + 2 else 2*j)', -2),
])
def test_extrema_of_distinct_index_ranges(exponent, upper):
    source = f'param n\n[| exp({exponent}) | i, j : Qubits n |]'
    size = {'n': 2}
    entries = simulated.report(source, size)['frontier']
    loader = next(m for m in entries if m['realization'] == 'entry loader⟨per-value loader⟩')
    assert float(loader['alpha']['decimal'][0]) == pytest.approx(4 * math.exp(upper), rel=1e-9)
    check_circuits_and_norm(source, size, entries)
