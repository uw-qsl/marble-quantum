"""Independent oracle for the language corpus: the matrix each program denotes.

Every matrix here is written directly in numpy from its mathematical definition. Nothing here parses or evaluates
MARBLE, so a bug in the evaluator cannot hide behind a bug shared with this file.

Conventions: a matrix has one row per value of its row type and one column per value of its column
type. Products are ordered lexicographically, first component slowest (itertools.product order), so a Kronecker
product is numpy.kron with the first factor slowest.

Use from tests:
    from corpus_matrices import CASES, matrix, MINIMA, DOMAIN_ERRORS, REJECTED
    for pid, params, consts in CASES: compare marble's denotation with matrix(pid, params, consts) to 1e-12.

Run directly for the self-checks:  python corpus_matrices.py
"""
import itertools
import numpy as np

# ---------------------------------------------------------------- helpers

def par(x):
    """parity of the number of 1 bits of |x|"""
    return bin(abs(x)).count('1') % 2

def bit(x, k):
    return (x >> k) & 1

def rng(m):
    return list(range(m))

def prod(*ts):
    return list(itertools.product(*ts))  # lexicographic, first component slowest

def comp(rows, cols, f):
    return np.array([[f(x, y) for y in cols] for x in rows], dtype=complex)

def phase(e, m):
    return 1.0 if m == 0 else np.exp(2j * np.pi * e / m)

I2 = np.eye(2, dtype=complex)
PX = np.array([[0, 1], [1, 0]], dtype=complex)
PY = np.array([[0, -1j], [1j, 0]], dtype=complex)
PZ = np.array([[1, 0], [0, -1]], dtype=complex)

def on_bit(P, p, w):
    """P acting on bit p (bit 0 = lowest) of a w-bit value; the highest bit is the first Kronecker factor."""
    out = np.array([[1.0 + 0j]])
    for k in reversed(range(w)):
        out = np.kron(out, P if k == p else I2)
    return out

def kron_all(ms):
    out = np.array([[1.0 + 0j]])
    for m in ms:
        out = np.kron(out, m)
    return out

# ---------------------------------------------------------------- the programs

def L01(n):
    R = rng(2**n); return comp(R, R, lambda i, j: i == j)

def L02(N):
    R = rng(N); return comp(R, R, lambda i, j: (i + 1) * (i == j))

def L03(n):
    R = rng(2**n); return comp(R, R, lambda i, j: 1)

def L04(N):
    R = rng(N); return comp(R, R, lambda i, j: i + j)

def L05(N):
    R = rng(N); return comp(R, R, lambda i, j: np.exp(-0.5 * ((i - j) % N)))

def L06(n):
    R = rng(2**n); return comp(R, R, lambda i, j: np.exp(-((i - j) ** 2) / 16) * (-3 <= i - j <= 3))

def L07(N):
    R = rng(N); return comp(R, R, lambda i, j: phase(i * j, N)) / np.sqrt(N)

def L08(n):
    R = rng(2**n); return comp(R, R, lambda i, j: (-1) ** par(i & j))

def L09(N):
    R = rng(N); return comp(R, R, lambda i, j: i < j)

def L10(n):
    R = rng(2**n); return comp(R, R, lambda i, j: j == (i - 1) >> 1)

VEL3 = [1, -1, 0]

def L11(n):
    N = 2**n; T = prod(rng(3), rng(N))
    return comp(T, T, lambda x, y: (x[0] == y[0]) * (x[1] == (y[1] + VEL3[x[0]]) % N))

def L12(n):
    R = rng(2**n)
    return sum(comp(R, R, lambda i, j, p=p: (-1) ** par(j & ((1 << p) - 1)) * (i == j ^ (3 << p))
                    * (bit(j, p) != bit(j, p + 1))) for p in range(n - 1))

def L13(N, v, w):
    R = rng(N); T = comp(R, R, lambda i, j: (v if j % 2 == 0 else w) * (i == j + 1))
    return T + T.conj().T

def L14(n):
    A = comp(rng(2**(n - 1)), rng(2**n), lambda i, j: i == j >> 1)
    B = comp(rng(2**n), rng(2**n), lambda i, j: i == j ^ 1)
    return A @ B

def L15(n):
    A = comp(rng(2), rng(2), lambda i, j: i == j)
    B = comp(rng(2**n), rng(2**n), lambda i, j: i == j ^ 1)
    C = comp(rng(3), rng(3), lambda i, j: phase(i * j, 3))
    return kron_all([A, B, C])

def stiffness(N):
    K = 2 * np.eye(N + 1) - np.eye(N + 1, k=1) - np.eye(N + 1, k=-1)
    K[0, 0] = K[N, N] = 1
    return K.astype(complex)

def L16(N):
    return stiffness(N)

def L16_assembled(N):
    kel = {(0, 0): 1, (0, 1): -1, (1, 0): -1, (1, 1): 1}
    E = prod(rng(N), rng(2))
    G = comp(rng(N + 1), E, lambda i, j: i == j[0] + j[1])
    Q = comp(E, E, lambda i, j: (i[0] == j[0]) * kel[(i[1], j[1])])
    return G @ Q @ G.conj().T

W3 = [0.25, 0.25, 1.0]

def L17():
    V = prod(rng(3), rng(3), rng(3))
    return comp(V, V, lambda a, b: W3[a[0]] * W3[a[1]] * W3[a[2]]
                * (1 + 3 * sum(VEL3[a[r]] * VEL3[b[r]] for r in range(3))) - (a == b))

DX = [1, -1, 0, 0]
DY = [0, 0, 1, -1]

def L18(L, t, u):
    w = 2 * L * L
    mode = lambda s, x, y: s * L * L + x * L + y
    Zb = lambda p: kron_all([PZ if k < p else I2 for k in reversed(range(w))])
    g0 = lambda p: Zb(p) @ on_bit(PX, p, w)
    g1 = lambda p: Zb(p) @ on_bit(PY, p, w)
    H = np.zeros((2**w, 2**w), dtype=complex)
    for s in range(2):
        for x in range(L):
            for y in range(L):
                for d in range(4):
                    H += (-t / 2 * 1j) * g0(mode(s, x, y)) @ g1(mode(s, (x + DX[d]) % L, (y + DY[d]) % L))
    for x in range(L):
        for y in range(L):
            H += (u / 4) * on_bit(PZ, mode(0, x, y), w) @ on_bit(PZ, mode(1, x, y), w)
    return H

def L18_second_quantized(L, t, u):
    """-t times the sum over directed bonds of c_a^dagger c_b, plus (u/4) Z Z, with c_p = Z_{<p} |0><1|_p."""
    w = 2 * L * L
    mode = lambda s, x, y: s * L * L + x * L + y
    lower = np.array([[0, 1], [0, 0]], dtype=complex)  # |0><1|: removes the fermion stored as bit value 1
    c = lambda p: kron_all([lower if k == p else (PZ if k < p else I2) for k in reversed(range(w))])
    H = np.zeros((2**w, 2**w), dtype=complex)
    for s in range(2):
        for x in range(L):
            for y in range(L):
                for d in range(4):
                    a, b = mode(s, x, y), mode(s, (x + DX[d]) % L, (y + DY[d]) % L)
                    H += -t * c(a).conj().T @ c(b)
    for x in range(L):
        for y in range(L):
            H += (u / 4) * on_bit(PZ, mode(0, x, y), w) @ on_bit(PZ, mode(1, x, y), w)
    return H

def L19(n, p):
    return kron_all([np.array([[1 - p, p], [p, 1 - p]], dtype=complex)] * n)

def L19_entrywise(n, p):
    R = rng(2**n)
    return comp(R, R, lambda i, j: np.prod([(1 - p) if bit(i, k) == bit(j, k) else p for k in range(n)]))

def L20(n):
    R = rng(2**n); return comp(R, R, lambda i, j: (i == j) * (par(i) == 0) * (par(j) == 0))

def L21(n):
    R = rng(2**n); return comp(R, R, lambda i, j: phase(6 * i * j, 2**n))

def L22():
    c = [0.5, 0.1]
    R = rng(2)
    # 2^1^2 = 2^(1^2) = 2 (right-associative); -1^2 = -(1^2) = -1; i - 1 >> 1 = (i - 1) >> 1
    return comp(R, R, lambda i, j: c[i] * 2 * (-1) + ((i - 1) >> 1) * (i == j))

def L23(N):
    R = rng(N - 1); return comp(R, R, lambda i, j: 2 * (i == j) - (i == j + 1) - (j == i + 1))

def L24(N):
    R = rng(N); return comp(R, R, lambda i, j: sum(0.25 * (i == (j + k) % N) for k in range(4)))

def L25(n):
    R = rng(2**n)
    A = comp(R, R, lambda i, j: i == j); B = comp(R, R, lambda i, j: i == j ^ 1)
    return -(A - 2 * B) * 0.5

def L26(N):
    R = rng(N); return comp(R, R, lambda i, j: 0.5 ** ((i - j) ** 2) * (i + 1))

def L27(n):
    R = rng(n - 1); return comp(R, R, lambda i, j: i == j)

def L28(a, b):
    return comp(prod(rng(a), rng(b)), prod(rng(b), rng(a)), lambda i, j: (i[0] == j[1]) * (i[1] == j[0]))

def L29(n):
    return sum(on_bit(PZ, p, n) for p in range(n)) + on_bit(PY, 0, n)

# ---------------------------------------------------------------- div, Index sums, qualified use

def L30(n):  # n >= 1: a most significant digit, n - 1
    N = 3 ** n
    top = lambda x: (x // 3 ** (n - 1)) % 3
    step = 3 ** (n - 1)
    return comp(rng(N), rng(N), lambda i, j: i == j + ((top(j) + 1) % 3 - top(j)) * step)

def L31():
    return np.array([[v] for v in (-4, -4, 3, 0, -7, 0)], dtype=complex)

def L32(n):
    return np.diag([bin(j).count('1') for j in range(2 ** n)]).astype(complex)

def L33(n):
    rev = lambda j: sum(bit(j, k) << (n - 1 - k) for k in range(n))
    return comp(rng(2 ** n), rng(2 ** n), lambda i, j: i == rev(j))

def L34(N, m):
    rf = lambda j: int(np.prod([j + k for k in range(m)]))
    return comp(rng(N), rng(N), lambda i, j: (i == j) * rf(j) + (i == rf(j) % N))

def L35(n, A):
    return sum(A * (np.kron(PX, on_bit(PX, k, n)) + np.kron(PY, on_bit(PY, k, n)) + np.kron(PZ, on_bit(PZ, k, n)))
               for k in range(n))

def L36(n, h):
    return (sum(on_bit(PX, p, n) @ on_bit(PX, p + 1, n) + on_bit(PY, p, n) @ on_bit(PY, p + 1, n) for p in range(n - 1))
            + sum(h * on_bit(PZ, p, n) for p in range(n)))

def L37(n, i):
    return i * on_bit(PZ, 1, n) + on_bit(PX, 0, n)

# ---------------------------------------------------------------- parameter bases, log, transpose, conj, warnings

def L38(L, d, J, U):
    b1 = np.diag(np.sqrt(np.arange(1, d)), 1).astype(complex)
    bop = lambda p: kron_all([b1 if q == p else np.eye(d) for q in reversed(range(L))])  # digit L - 1 is the first factor
    nop = lambda p: bop(p).conj().T @ bop(p)
    I = np.eye(d ** L)
    H = sum(-J * (bop(p).conj().T @ bop(p + 1) + bop(p + 1).conj().T @ bop(p)) for p in range(L - 1))
    return H + sum(U / 2 * nop(p) @ (nop(p) - I) for p in range(L))

def L39(n, J0, alpha):
    return sum(J0 * (q - p) ** (-alpha) * (on_bit(PX, p, n) @ on_bit(PX, q, n) + on_bit(PY, p, n) @ on_bit(PY, q, n))
               for p in range(n) for q in range(p + 1, n))

def L40(n, Omega, g, phi):
    H = sum(Omega / 2 * on_bit(PY, p, n) for p in range(n))
    low = np.array([[0, 1], [0, 0]], dtype=complex)
    Ls = [np.exp(1j * phi) * on_bit(low, p, n) for p in range(n)]
    I = np.eye(2 ** n)
    out = -1j * (np.kron(H, I) - np.kron(I, H.T))
    for Lk in Ls:
        out = out + g * (np.kron(Lk, Lk.conj()) - 0.5 * np.kron(Lk.conj().T @ Lk, I) - 0.5 * np.kron(I, (Lk.conj().T @ Lk).T))
    return out

def L41(N, w):
    P = comp(rng(N), rng(2 * N), lambda i, j: j == 2 * i)
    M = comp(rng(N), rng(N), lambda i, j: np.conj(w) * (i == j + 1) + w * (j == i + 1))
    return P.T @ M

def W01(n):  # i^(i - 1), the number power: 0^(-1) = 1/0 = 0 at i = 0
    return np.diag([0 if i == 0 else float(i) ** (i - 1) for i in range(n)]).astype(complex)

def W02():
    sh = lambda x, k: x >> k if k >= 0 else x << -k
    return comp(rng(4), rng(4), lambda i, j: i == sh(j, j - 1))

def W03(n):
    return np.zeros((2 ** n, 2 ** n), dtype=complex)

def W04(n):
    return sum((on_bit(PX, p, n) @ on_bit(PX, p + 1, n) if p + 1 < n else np.zeros((2 ** n, 2 ** n))) for p in range(n))

def W05(N):
    return np.zeros((N, N), dtype=complex)

def W06(N):
    return comp(rng(N), rng(N), lambda i, j: 0 if i == j else 1 / (i - j))

W07 = W06
W08 = W06

def W09(N, M):
    return comp(rng(N), rng(N), lambda i, j: i == ((j + 1) % M if M != 0 else j + 1))

def W10(N):
    return comp(rng(N), rng(N), lambda i, j: (1.0 if i == j else 1 / (i - j)) * (i >= j))

def W11(N):
    return comp(rng(N), rng(N), lambda i, j: 0 if i == j else 1 / (i - j) ** 2)

# ---------------------------------------------------------------- what the tests run

def matrix(pid, params, consts):
    """The denotation of corpus program pid at the given parameter and const values."""
    f = globals()[pid]
    if pid == 'L13':
        return f(params['N'], consts['v'], consts['w'])
    if pid == 'L18':
        return f(params['L'], consts['t'], consts['u'])
    if pid == 'L19':
        return f(params['n'], consts['p'])
    if pid == 'L28':
        return f(params['a'], params['b'])
    if pid == 'L34':
        return f(params['N'], params['m'])
    if pid == 'L35':
        return f(params['n'], consts['A'])
    if pid == 'L36':
        return f(params['n'], consts['h'])
    if pid == 'L37':
        return f(params['n'], consts['i'])
    if pid == 'L38':
        return f(params['L'], params['d'], consts['J'], consts['U'])
    if pid == 'L39':
        return f(params['n'], consts['J0'], consts['alpha'])
    if pid == 'L40':
        return f(params['n'], consts['Omega'], consts['g'], consts['phi'])
    if pid == 'L41':
        return f(params['N'], consts['w'])
    if pid == 'W09':
        return f(params['N'], params['M'])
    return f(*params.values())

V_SSH, W_SSH = 0.5 + 0.25j, 1.0
CASES = (
    [('L01', {'n': n}, {}) for n in (0, 1, 2, 3)]
    + [('L02', {'N': N}, {}) for N in (1, 3, 5)]
    + [('L03', {'n': n}, {}) for n in (0, 2, 3)]
    + [('L04', {'N': N}, {}) for N in (1, 3, 4)]
    + [('L05', {'N': N}, {}) for N in (3, 5, 8)]
    + [('L06', {'n': n}, {}) for n in (2, 3, 4)]
    + [('L07', {'N': N}, {}) for N in (1, 3, 5, 6, 8)]
    + [('L08', {'n': n}, {}) for n in (1, 2, 3)]
    + [('L09', {'N': N}, {}) for N in (1, 3, 5)]
    + [('L10', {'n': n}, {}) for n in (1, 2, 3)]
    + [('L11', {'n': n}, {}) for n in (1, 2, 3, 4)]
    + [('L12', {'n': n}, {}) for n in (2, 3, 4)]
    + [('L13', {'N': N}, {'v': V_SSH, 'w': W_SSH}) for N in (1, 3, 4)]
    + [('L14', {'n': n}, {}) for n in (1, 2, 3)]
    + [('L15', {'n': n}, {}) for n in (1, 2)]
    + [('L16', {'N': N}, {}) for N in (1, 3, 4)]
    + [('L17', {}, {})]
    + [('L18', {'L': L}, {'t': 1.0, 'u': 4.0}) for L in (1, 2)]
    + [('L19', {'n': n}, {'p': 0.1}) for n in (1, 2, 3)]
    + [('L20', {'n': n}, {}) for n in (1, 2, 3)]
    + [('L21', {'n': n}, {}) for n in (2, 3, 4)]
    + [('L22', {}, {})]
    + [('L23', {'N': N}, {}) for N in (2, 4, 6)]
    + [('L24', {'N': N}, {}) for N in (3, 5, 6)]
    + [('L25', {'n': n}, {}) for n in (0, 1, 2, 3)]
    + [('L26', {'N': N}, {}) for N in (1, 3, 4)]
    + [('L27', {'n': n}, {}) for n in (3, 4)]
    + [('L28', {'a': a, 'b': b}, {}) for a, b in ((1, 1), (2, 3), (3, 2))]
    + [('L29', {'n': n}, {}) for n in (1, 2, 3)]
    + [('L30', {'n': n}, {}) for n in (1, 2, 3)]
    + [('L31', {}, {})]
    + [('L32', {'n': n}, {}) for n in (1, 2, 3)]
    + [('L33', {'n': n}, {}) for n in (1, 2, 3, 4)]
    + [('L34', {'N': N, 'm': m}, {}) for N, m in ((4, 2), (5, 3), (3, 1))]
    + [('L35', {'n': n}, {'A': 0.5}) for n in (1, 2, 3)]
    + [('L36', {'n': n}, {'h': 0.3}) for n in (2, 3, 4)]
    + [('L37', {'n': n}, {'i': 0.5}) for n in (2, 3)]
    + [('L38', {'L': L, 'd': d}, {'J': 1.0, 'U': 2.0}) for L, d in ((2, 2), (2, 3), (3, 3))]
    + [('L39', {'n': n}, {'J0': 1.0, 'alpha': 1.5}) for n in (2, 3, 4)]
    + [('L40', {'n': n}, {'Omega': 0.7, 'g': 0.4, 'phi': 0.3}) for n in (1, 2)]
    + [('L41', {'N': N}, {'w': 0.5 + 0.2j}) for N in (1, 3)]
    + [('W01', {'n': n}, {}) for n in (1, 3)] + [('W02', {}, {})] + [('W03', {'n': n}, {}) for n in (0, 2)]
    + [('W04', {'n': n}, {}) for n in (1, 2, 3)] + [('W05', {'N': 2}, {})]
    + [(w, {'N': 3}, {}) for w in ('W06', 'W07', 'W08', 'W10', 'W11')]
    + [('W09', {'N': N, 'M': M}, {}) for N, M in ((3, 2), (3, 0))]
)

# The domain the compiler must report: the least value of each parameter, or {} for no constraint.
MINIMA = {
    'L01': {}, 'L02': {'N': 1}, 'L03': {}, 'L04': {'N': 1}, 'L05': {'N': 1}, 'L06': {}, 'L07': {'N': 1},
    'L08': {}, 'L09': {'N': 1}, 'L10': {}, 'L11': {}, 'L12': {'n': 2}, 'L13': {'N': 1}, 'L14': {'n': 1},
    'L15': {}, 'L16': {'N': 1}, 'L17': {}, 'L18': {'L': 1}, 'L19': {'n': 1}, 'L20': {}, 'L21': {},
    'L22': {}, 'L23': {'N': 2}, 'L24': {'N': 1}, 'L25': {}, 'L26': {'N': 1}, 'L27': {'n': 3},
    'L28': {'a': 1, 'b': 1}, 'L29': {'n': 1},
    'L30': {'n': 1}, 'L31': {}, 'L32': {'n': 1}, 'L33': {'n': 1}, 'L34': {'N': 1, 'm': 1}, 'L35': {'n': 1}, 'L36': {'n': 2},
    'L37': {}, 'L38': {'L': 2, 'd': 2}, 'L39': {'n': 1}, 'L40': {'n': 1}, 'L41': {'N': 1},
    'W01': {'n': 1}, 'W02': {}, 'W03': {}, 'W04': {'n': 1}, 'W05': {'N': 1}, 'W06': {'N': 1}, 'W07': {'N': 1},
    'W08': {'N': 1}, 'W09': {'N': 1}, 'W10': {'N': 1}, 'W11': {'N': 1},
}

# Evaluating outside the domain must give error[domain].
DOMAIN_ERRORS = [('L12', {'n': 1}), ('L14', {'n': 0}), ('L19', {'n': 0}), ('L23', {'N': 1}), ('L27', {'n': 2}),
                 ('L02', {'N': 0}), ('L32', {'n': 0}), ('L34', {'N': 4, 'm': 0}), ('L36', {'n': 1}),
                 ('L38', {'L': 1, 'd': 2}), ('L38', {'L': 2, 'd': 1})]

REJECTED = {
    'E01': 'error[table-size]', 'E02': 'error[table-length]', 'E03': 'error[type]', 'E04': 'error[def]',
    'E05': 'error[parse]', 'E06': 'error[type]', 'E07': 'error[type]', 'E08': 'error[type]', 'E09': 'error[def]',
    'E10': 'error[def]', 'E11': 'error[def]', 'E12': 'error[parse]', 'E13': 'error[type]', 'E14': 'error[def]',
    'E15': 'error[type]', 'E16': 'error[parse]',
    'E17': 'error[parse]', 'E18': 'error[def]', 'E19': 'error[def]', 'E20': 'error[type]', 'E21': 'error[type]',
    'E22': 'error[parse]', 'E23': 'error[def]', 'E24': 'error[type]',
    'E25': 'error[parse]', 'E26': 'error[parse]', 'E27': 'error[type]', 'E28': 'error[type]', 'E29': 'error[type]',
}

# The warnings `check` must report, by code. Every program not listed is expected to give none.
WARNINGS = {
    'W01': ['zero'], 'W02': ['shift'], 'W03': ['position'], 'W04': ['position'], 'W05': ['never'],
    'W06': ['zero'], 'W07': [], 'W08': [], 'W09': ['modulus'], 'W10': ['zero'], 'W11': [],
    'L31': ['modulus'], 'L37': ['position'],
}

# ---------------------------------------------------------------- self-checks

def _close(A, B):
    return A.shape == B.shape and np.allclose(A, B, atol=1e-12)

def selfcheck():
    ok = True
    def want(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(('ok   ' if cond else 'FAIL ') + name)
    for N in (1, 3, 5, 6, 8):
        U = L07(N); want(f'L07 QFT unitary, N={N}', _close(U @ U.conj().T, np.eye(N)))
    for n in (1, 2, 3, 4):
        P = L11(n); want(f'L11 permutation, n={n}', np.all(np.abs(P).sum(axis=1) == 1) and np.all(np.abs(P).sum(axis=0) == 1))
    for N in (1, 3, 4):
        H = L13(N, V_SSH, W_SSH); want(f'L13 Hermitian, N={N}', _close(H, H.conj().T))
    for N in (1, 3, 4, 6):
        want(f'L16 assembly G Q G\' = stiffness, N={N}', _close(L16_assembled(N), stiffness(N)))
    F = L17()
    want('L17 F1 is 27 x 27', F.shape == (27, 27))
    want('L17 sigma_1 = 5.790087', abs(np.linalg.norm(F, 2) - 5.790087) < 1e-6)
    for L in (1, 2):
        H = L18(L, 1.0, 4.0)
        want(f'L18 Hermitian, L={L}', _close(H, H.conj().T))
        w = 2 * L * L
        Ntot = sum((np.eye(2**w) - on_bit(PZ, p, w)) / 2 for p in range(w))
        want(f'L18 conserves particle number, L={L}', _close(H @ Ntot, Ntot @ H))
    H2 = L18(2, 1.0, 4.0)
    want('L18 Majorana form = second-quantized form, L=2', _close(H2, L18_second_quantized(2, 1.0, 4.0)))
    want('L18 sigma_1 = 4 + 4 sqrt(2) at t=1, u=4, L=2', abs(np.linalg.norm(H2, 2) - (4 + 4 * np.sqrt(2))) < 1e-9)
    for n in (1, 2, 3):
        want(f'L19 Kronecker power = entrywise product, n={n}', _close(L19(n, 0.1), L19_entrywise(n, 0.1)))
    for n in (1, 2, 3):
        diag = np.diag([n - 2 * bin(j).count('1') for j in range(2**n)]).astype(complex)
        want(f'L29 sum of Z = diag(n - 2 popcount), plus Y on bit 0, n={n}',
             _close(L29(n), diag + kron_all([I2] * (n - 1) + [PY])))
    want('L22 corner cases', _close(L22(), np.array([[-2, -1], [-0.2, -0.2]])))
    for n in (1, 2, 3):
        P = L30(n); want(f'L30 a permutation of order 3, n={n}', np.allclose(P @ P.T, np.eye(3 ** n)) and np.allclose(P @ P @ P, np.eye(3 ** n)))
    for n in (1, 2, 3, 4):
        want(f'L33 a symmetric involution, n={n}', np.allclose(L33(n), L33(n).T) and np.allclose(L33(n) @ L33(n), np.eye(2 ** n)))
    for n in (1, 2, 3):
        H = L35(n, 0.5); Sz = np.kron(PZ, np.eye(2 ** n)) + sum(np.kron(I2, on_bit(PZ, k, n)) for k in range(n))
        want(f'L35 Hermitian, conserves total Z, n={n}', np.allclose(H, H.conj().T) and np.allclose(H @ Sz, Sz @ H))
    for L, d in ((2, 2), (2, 3), (3, 3)):
        H = L38(L, d, 1.0, 2.0); Ntot = sum(np.diag([((x // d ** p) % d) for x in range(d ** L)]) for p in range(L))
        want(f'L38 Hermitian, conserves boson number, ({L}, {d})', np.allclose(H, H.conj().T) and np.allclose(H @ Ntot, Ntot @ H))
    for n in (1, 2):
        Lv = L40(n, 0.7, 0.4, 0.3)
        want(f'L40 trace preserving, n={n}', np.allclose(np.eye(2 ** n).reshape(1, -1) @ Lv, 0))
        H = sum(0.35 * on_bit(PY, p, n) for p in range(n)); I = np.eye(2 ** n)
        Ls = [np.exp(0.3j) * on_bit(np.array([[0, 1], [0, 0]], dtype=complex), p, n) for p in range(n)]
        shortcut = -1j * (np.kron(H, I) - np.kron(I, H)) + 0.4 * sum(np.kron(L, L) - 0.5 * np.kron(L.conj().T @ L, I) - 0.5 * np.kron(I, L.conj().T @ L) for L in Ls)
        want(f'L40 differs from the real-matrix shortcut, so transpose and conj matter, n={n}', not np.allclose(Lv, shortcut))
    print('ALL OK' if ok else 'SOME CHECKS FAILED')
    return ok

if __name__ == '__main__':
    import sys
    for pid, params, consts in CASES:
        matrix(pid, params, consts)
    print(len(CASES), 'cases evaluated;', len(MINIMA), 'programs;', len(REJECTED), 'rejected programs')
    sys.exit(0 if selfcheck() else 1)
