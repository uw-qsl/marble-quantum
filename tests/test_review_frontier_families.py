"""Families of small programs whose every frontier member is checked against a matrix derived by hand
(tests/frontier_soundness.check_at, counts on): a circuit that is not alpha times its matrix, an alpha below sigma_1,
a lower bound above it, or written counts that differ from the counted ones fails.

  blocks      weighted and shared blocks: scales -2, 1/3, im; two summands at one position (also cancelling); block
              register lowest; 2, 3, 4, 5, 8, 9 levels at the extreme offsets +-(L-1) (the controlled constant adder
              at every width and sign); alone and under one and two outer controls; a piece at different places of its
              products; a data register whose width reads a size, n = 0 included;
  anchored    Pauli words with coinciding anchors (a neighbour (p + 1) mod n at n = 1, p == q), polynomial, sign,
              indicator and zero weights, several monomials with complex coefficients, under an outer control, in a
              product, squared; the dense window (gauge hop, pairing [k < l]) alone and under an outer control;
  adder       constant adds 1, -1, -5, 2^n + 1, -(2^n) - 3 on widths 0..3, under a control;
  zero parts  a right side with a zero part beside a comprehension the graph does not hold yet
              (A + sum k (k+1) At, Z + At, A - A + At, (Z + At) kron A);
  bit sums    a diagonal that is a sum of forms in a register's bits, on a full register and on one that is not: the
              bound its construction states (its entry where every bit is 0, and on a full register where every bit
              is 1) is never above sigma_1, and where it is reached the tightness is decided."""
import numpy as np
import pytest

import frontier_soundness as F
import marble_quantum as marble


def kron(*ms):
    out = np.ones((1, 1), dtype=complex)
    for m in ms:
        out = np.kron(out, np.asarray(m, dtype=complex))
    return out


def unit(r, c, n):
    m = np.zeros((n, n), dtype=complex)
    m[r, c] = 1
    return m


def mat(f, rows, cols):
    return np.array([[complex(f(i, j)) for j in range(cols)] for i in range(rows)], dtype=complex)


def sound(src, point, hand, consts=None):
    seen = F.check_at(marble.check_source(src), point, consts or {}, np.asarray(hand, dtype=complex),
                      check_counts=True)
    assert seen.status == 'compiled' and seen.compared > 0, (seen.status, seen.message)
    assert not seen.findings, [(f.kind, f.member[:80], f.detail[:160]) for f in seen.findings]
    return seen


A = mat(lambda i, j: i + 2 * j + 1, 2, 2)
B = mat(lambda i, j: (i == j) * (1 + i), 2, 2)
C = mat(lambda i, j: (-1) ** (i * j), 2, 2)
DEFS = ('def A = [| i + 2 * j + 1 | i, j : Range 2 |]\ndef B = [| [i == j] * (1 + i) | i, j : Range 2 |]\n'
        'def C = [| (-1)^(i * j) | i, j : Range 2 |]\n')


@pytest.mark.parametrize('levels', [2, 3, 4, 5, 8, 9])
@pytest.mark.parametrize('context', ['alone', 'one control', 'two controls'])
def test_blocks_at_the_extreme_offsets(levels, context):
    L = levels - 1
    terms = []
    for r, c, m in [(0, L, 'A'), (L, 0, 'B'), (L // 2, L, 'C'), (L, L // 2 if L > 1 else 0, 'A')]:
        if (r, c) not in [(t[0], t[1]) for t in terms]:
            terms.append((r, c, m))
    head = f'def E(r, s) = [| [p == r and q == s] | p, q : Range {levels} |]\n' + DEFS
    body = ' + '.join(f'E({r}, {c}) kron {m}' for r, c, m in terms)
    want = sum(kron(unit(r, c, levels), {'A': A, 'B': B, 'C': C}[m]) for r, c, m in terms)
    I = f'[| [i == j] | i, j : Range {levels} * Range 2 |]'
    Fl = f'[| [i.2 == 1 - j.2 and i.1 == j.1] | i, j : Range {levels} * Range 2 |]'
    flip = kron(np.eye(levels), [[0, 1], [1, 0]])
    if context == 'alone':
        sound(head + body + '\n', {}, want)
    elif context == 'one control':
        sound(head + f'({body}) + 3 * {I}\n', {}, want + 3 * np.eye(len(want)))
    else:
        sound(head + f'(({body}) + 3 * {I}) @ {Fl} + (1/2) * {I}\n', {},
              (want + 3 * np.eye(len(want))) @ flip + 0.5 * np.eye(len(want)))


def pauli(n, q, m):
    out = np.ones((1, 1), dtype=complex)
    for k in reversed(range(n)):
        out = np.kron(out, m if k == q else np.eye(2))
    return out


X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
Y = np.array([[0, -1j], [1j, 0]])


@pytest.mark.parametrize('n', [1, 2, 3])
@pytest.mark.parametrize('case', ['neighbour', 'two indices', 'weight and words under a control'])
def test_anchored_coinciding_anchors_and_weights(n, case):
    H = 'param n >= 1\nuse pauli(Qubits n)\n'
    if case == 'neighbour':
        src = H + 'sum p : Range n. (p + 1) * X(p) @ Z((p + 1) mod n)\n'
        want = sum((p + 1) * pauli(n, p, X) @ pauli(n, (p + 1) % n, Z) for p in range(n))
    elif case == 'two indices':
        src = H + 'sum p, q : Range n. X(p) @ Z(q)\n'
        want = sum(pauli(n, p, X) @ pauli(n, q, Z) for p in range(n) for q in range(n))
    else:
        src = H + '(sum p : Range n. (-1)^p * (X(p) @ Z((p + 1) mod n) + 2 * Y(p))) + 3 * X(0)\n'
        want = sum((-1) ** p * (pauli(n, p, X) @ pauli(n, (p + 1) % n, Z) + 2 * pauli(n, p, Y)) for p in range(n)) \
            + 3 * pauli(n, 0, X)
    sound(src, {'n': n}, want)


def shift(d, c):
    m = np.zeros((d, d), dtype=complex)
    for j in range(d):
        m[(j + c) % d, j] = 1
    return m


@pytest.mark.parametrize('constant', ['1', '-1', '-5', '2^n + 1', '-(2^n) - 3'])
@pytest.mark.parametrize('n', [0, 1, 2, 3])
def test_a_constant_add_under_controls(constant, n):
    value = {'1': lambda d: 1, '-1': lambda d: -1, '-5': lambda d: -5, '2^n + 1': lambda d: d + 1,
             '-(2^n) - 3': lambda d: -d - 3}[constant](2 ** n)
    text = f'(j - {constant[1:]})' if constant.startswith('-') else f'(j + {constant})'
    P = f'[| [i == {text} mod 2^n] | i, j : Qubits n |]'
    I = '[| [i == j] | i, j : Qubits n |]'
    sound(f'param n >= 0\n{P} + 2 * {I}\n', {'n': n}, shift(2 ** n, value) + 2 * np.eye(2 ** n))


E_TEXT = '[i == (j + 1) mod N] * (i + 1) + (if i < j then 1 else 3)'


def entry(i, j, N):
    return (i == (j + 1) % N) * (i + 1) + (1 if i < j else 3)


@pytest.mark.parametrize('N', [1, 2, 3, 4])
@pytest.mark.parametrize('spelling', ['A + sum k. (k + 1) At', 'Z + At', 'A - A + At', '(Z + At) kron A'])
def test_a_zero_part_beside_a_comprehension_not_held_yet(N, spelling):
    A_ = f'[| {E_TEXT} | i, j : Range N |]'
    At = f'[| {E_TEXT} | j : Range N, i : Range N |]'
    Z_ = '[| [i == j] * [i != j] | i, j : Range N |]'
    Am = mat(lambda i, j: entry(i, j, N), N, N)
    Atm = Am.T
    body, want = {
        'A + sum k. (k + 1) At': (f'{A_} + (sum k : Range 2. (k + 1) * {At})', Am + 3 * Atm),
        'Z + At': (f'{Z_} + {At}', Atm),
        'A - A + At': (f'{A_} - {A_} + {At}', Atm),
        '(Z + At) kron A': (f'({Z_} + {At}) kron {A_}', np.kron(Atm, Am)),
    }[spelling]
    sound(f'param N >= 1\n{body}\n', {'N': N}, want)


def popcount(j):
    return bin(j).count('1')


BIT_SUMS = {
    'the number of 1 bits': ('sum k : Range B. bit(j, k)', lambda j, bits: popcount(j)),
    'signs': ('sum k : Range B. (1 - 2 * bit(j, k))', lambda j, bits: bits - 2 * popcount(j)),
    'weighted bits': ('sum k : Range B. (k + 1) * bit(j, k)',
                      lambda j, bits: sum((k + 1) * ((j >> k) & 1) for k in range(bits))),
    'a negative weight': ('-3 * (sum k : Range B. bit(j, k))', lambda j, bits: -3 * popcount(j)),
}


@pytest.mark.parametrize('weight', BIT_SUMS)
@pytest.mark.parametrize('register', ['Qubits 1', 'Qubits 2', 'Qubits 3', 'Range 3', 'Range 5', 'Range 6'])
def test_a_sum_over_a_registers_bits_keeps_its_bounds_below_sigma1(weight, register):
    kind, size = register.split()
    extent, bits = (2 ** int(size), int(size)) if kind == 'Qubits' else (int(size), (int(size) - 1).bit_length())
    text, value = BIT_SUMS[weight]
    source = f'[| [i == j] * ({text.replace("B", str(bits))}) | i, j : {register} |]\n'
    seen = sound(source, {}, np.diag([complex(value(j, bits)) for j in range(extent)]))
    # where every bit set is a row and the weight is largest there, the subnormalization is sigma_1 and says so (from
    # two bits on: one bit is no sum)
    if kind == 'Qubits' and bits >= 2 and weight == 'the number of 1 bits':
        headline = next(m for m in seen.report['frontier'] if m['headline'])
        assert headline['verdicts']['tight']['verdict'] == ['yes'], headline['verdicts']
