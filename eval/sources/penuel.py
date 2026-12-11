"""Reference matrices from Penuel et al., arXiv:2406.06323v3, written from the
equations alone (read from rendered page images).

Physical blocks (Eqs. 122a, 122b, 123, 124; PDF p. 59), derived from the
truncated equilibrium (Eq. 12d, p. 17) and BGK (Eq. 13b / 19d / 72, pp. 17-19, 48):
  F1x[i,i]   = (-1 + w_i + 3 w_i (c_i.c_i)) / tau
  F1x[i,j]   = (1 + 3 c_i.c_j) w_i / tau                         (i != j)
  F2x[i,(j,k)]   = (3(c_i.c_j)(c_i.c_k) - c_j.c_k) * 3 w_i / tau
  F3x[i,(j,k,l)] = (3(c_i.c_k)(c_i.c_l) - c_k.c_l) * (3 w_i / tau) * (-1/2)
Streaming (Eq. 74, p. 48; Eq. 141, p. 69; all-fluid, periodic per p. 18):
  S[(x,i),(x',i)] = [x' == x - c_i]  - [x' == x]      (= P - I)
Velocity order, Table 15 (p. 77): i = 9*iz + 3*iy + ix, digit 0->+1, 1->-1, 2->0.
Weights: 8/27 * (1/4)^{|c|_1}  (Eq. 135, p. 62; Table 15).

Quarter-weight (Penuel's block-encoded) versions, Sec. E.4 pp. 62-68:
  F1q = W~(J + 3C) - I     (p. 62 'F1 = Z(W(1+3C) - I6)Z', W~ = diag((1/4)^{|c|_1}),
                             Eq. 136; Thm E.5 encodes this F1, no tau, no 8/27)
  F2q ~ W~ (-3(c_i.c_j)(c_i.c_k) + c_j.c_k)  (Lemma E.12 + Fig. 24, p. 67)
  F3q ~ F2q tensored with the all-ones row over the extra index (Prop E.14, p. 68)
"""
from fractions import Fraction as Fr
import itertools
import numpy as np

DIGIT = {0: 1, 1: -1, 2: 0}


def d3q27_penuel_order():
    """List of (cx,cy,cz) in Penuel's Table 15 order."""
    vs = []
    for iz in range(3):
        for iy in range(3):
            for ix in range(3):
                vs.append((DIGIT[ix], DIGIT[iy], DIGIT[iz]))
    return vs


def d3q27_weight(c):
    a = sum(abs(t) for t in c)
    return Fr(8, 27) * Fr(1, 4) ** a


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def f1_local(vels, w, tau, minus_identity=Fr(1)):
    """F1x[i,j] = w_i(1 + 3 c_i.c_j)/tau - delta_ij/tau  (Eq. 122)."""
    Q = len(vels)
    M = np.zeros((Q, Q), dtype=object)
    for i in range(Q):
        for j in range(Q):
            M[i, j] = w[i] * (1 + 3 * dot(vels[i], vels[j])) / tau
            if i == j:
                M[i, j] -= minus_identity / tau
    return M


def kern(ci, cj, ck):
    return 3 * dot(ci, cj) * dot(ci, ck) - dot(cj, ck)


def f2_local(vels, w, tau):
    """F2x[i, j*Q+k] = 3 w_i/tau * (3(ci.cj)(ci.ck) - cj.ck)   (Eq. 123)."""
    Q = len(vels)
    M = np.zeros((Q, Q * Q), dtype=object)
    for i in range(Q):
        for j in range(Q):
            for k in range(Q):
                M[i, j * Q + k] = 3 * w[i] / tau * kern(vels[i], vels[j], vels[k])
    return M


def f3_local(vels, w, tau):
    """F3x[i, j*Q^2+k*Q+l] = -(1/2) 3 w_i/tau (3(ci.ck)(ci.cl) - ck.cl)  (Eq. 124)."""
    Q = len(vels)
    M = np.zeros((Q, Q ** 3), dtype=object)
    for i in range(Q):
        for j in range(Q):
            for k in range(Q):
                for l in range(Q):
                    M[i, j * Q * Q + k * Q + l] = Fr(-1, 2) * 3 * w[i] / tau * kern(vels[i], vels[k], vels[l])
    return M


def to_float(M):
    return np.array(M, dtype=float)


def sites(dim, L):
    """Site list, Penuel order (Eq. 66c): index = x + L*y + L^2*z (x fastest)."""
    out = []
    for idx in range(L ** dim):
        coords = []
        r = idx
        for _ in range(dim):
            coords.append(r % L)
            r //= L
        out.append(tuple(coords))  # (x, y, z)
    return out


def streaming(vels, dim, L):
    """S = P - I on (site, velocity), site-major, Penuel Eq. 74 all-fluid periodic.
    Row (x,i), col (x - c_i mod L, i) gets +1; diagonal gets -1."""
    st = sites(dim, L)
    sidx = {s: k for k, s in enumerate(st)}
    Q = len(vels)
    N = len(st) * Q
    S = np.zeros((N, N))
    for a, s in enumerate(st):
        for i, c in enumerate(vels):
            r = a * Q + i
            src = tuple((s[d] - c[d]) % L for d in range(dim))
            S[r, sidx[src] * Q + i] += 1
            S[r, r] -= 1
    return S


def full_f1(F1x, nsites):
    return np.kron(np.eye(nsites), F1x)


def full_fr(Frx, nsites, r):
    """Full F_r on Kronecker ordering of f^{(x)r}: rows (x,i), cols ((x1,j1),...,(xr,jr)),
    nonzero only when x1 = ... = xr = x (local collision; Figs. 11-13)."""
    Q = Frx.shape[0]
    nQ = nsites * Q
    M = np.zeros((nQ, nQ ** r))
    for x in range(nsites):
        for i in range(Q):
            for loc in range(Q ** r):
                v = Frx[i, loc]
                if v == 0:
                    continue
                js = []
                t = loc
                for _ in range(r):
                    js.append(t % Q)
                    t //= Q
                js = js[::-1]
                col = 0
                for j in js:
                    col = col * nQ + (x * Q + j)
                M[x * Q + i, col] = v
    return M


def carleman3(F1p, F2, F3):
    """Eq. 21 (p. 19) with Eqs. 22-24: the truncated third-order Carleman matrix
    on f + f^(x)2 + f^(x)3 (Kronecker ordering).  F1p = S + F1."""
    N = F1p.shape[0]
    I = np.eye(N)
    A11 = F1p
    A12 = F2
    A13 = F3
    A22 = np.kron(I, F1p) + np.kron(F1p, I)
    A23 = np.kron(I, F2) + np.kron(F2, I)
    A33 = np.kron(np.kron(I, I), F1p) + np.kron(np.kron(I, F1p), I) + np.kron(np.kron(F1p, I), I)
    d1, d2, d3 = N, N ** 2, N ** 3
    A = np.zeros((d1 + d2 + d3, d1 + d2 + d3))
    A[:d1, :d1] = A11
    A[:d1, d1:d1 + d2] = A12
    A[:d1, d1 + d2:] = A13
    A[d1:d1 + d2, d1:d1 + d2] = A22
    A[d1:d1 + d2, d1 + d2:] = A23
    A[d1 + d2:, d1 + d2:] = A33
    return A


def embedded_carleman3(F1p, F2, F3, variant='consistent'):
    """Penuel's extended matrix A~ (Sec. E.7, Eqs. 152-161, p. 73-74) on R^3 (x) (R^N)^(x)3.

    The printed formulas are not mutually consistent (see report).  'literal' uses
    Eqs. 152-157 with e0 as a column vector (zero-row padding as the text says), placed at
    |alpha><beta| for A_{alpha,beta} (Eq. 162's |k><k+r-1| convention, not the bra/ket of
    Eqs. 160-161).  Returned matrix has block order 1,2,3 for the R^3 register."""
    N = F1p.shape[0]
    I = np.eye(N)
    e0 = np.zeros((N, 1)); e0[0, 0] = 1
    T11 = np.kron(np.kron(F1p, I), I)
    T12 = np.kron(np.kron(e0, F2), I)
    T13 = np.kron(np.kron(e0, e0), F3)
    T22 = np.kron(np.kron(F1p, I) + np.kron(I, F1p), I)
    T23 = np.kron(e0, np.kron(F2, I) + np.kron(I, F2))
    T33 = (np.kron(np.kron(F1p, I), I) + np.kron(np.kron(I, F1p), I) + np.kron(np.kron(I, I), F1p))
    D = N ** 3
    A = np.zeros((3 * D, 3 * D))
    blocks = {(0, 0): T11, (0, 1): T12, (0, 2): T13, (1, 1): T22, (1, 2): T23, (2, 2): T33}
    for (a, b), T in blocks.items():
        assert T.shape == (D, D), (a, b, T.shape)
        A[a * D:(a + 1) * D, b * D:(b + 1) * D] = T
    return A
