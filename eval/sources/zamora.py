"""Reference from Bastida Zamora, Budinski, Lahtinen, Sagaut, arXiv:2511.13072 (PRE 113, 035307 (2026)),
written from equations read in page images:
  Fig. 1 (p. 2): D2Q9 channel order 0:(0,0) 1:(+1,0) 2:(-1,0) 3:(0,+1) 4:(0,-1) 5:(+1,+1) 6:(-1,+1) 7:(-1,-1) 8:(+1,-1)
  Eq. 3 (p. 2): f_eq = w rho (1 + u.c/cs^2 + (u.c)^2/(2cs^4) - u.u/(2cs^2)), cs^2 = 1/3
  Eq. 6 (p. 3): L_ij = w_i(1 + ci.cj/cs^2);  Q_ijk = (w_i/cs^4)(ci.cj ci.ck - cs^2 cj.ck);  T_ijkl = -Q_ijk/2
  Eq. 9 (p. 3): A = (1-w)I + w L;  B = w Q;  C = -(w/2) Q
  Eq. 10 (p. 3): f(x1) = A f(x1) + B g(x1,x1);  g(x1,x2) = A (x) A g(x1,x2)   (second-order truncation)
  Eq. 14 (p. 4): local collision on c1 (x) c2 (x) tau:
     A (x) |0><0|_c2 (x) |0><0|_tau  +  sum B_ijk |i><j|_c1 (x) |0><k|_c2 (x) |0><1|_tau  +  A (x) A (x) |1><1|_tau
Weights: the paper does not list them ('calculated to obtain the right symmetry relations'); the standard D2Q9
weights 4/9, 1/9, 1/36 are used (the only ones with cs^2 = 1/3 and the D2Q9 isotropy).
"""
from fractions import Fraction as Fr
import numpy as np

VEL = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
W = [Fr(4, 9)] + [Fr(1, 9)] * 4 + [Fr(1, 36)] * 4
CS2 = Fr(1, 3)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def L_mat():
    return [[W[i] * (1 + dot(VEL[i], VEL[j]) / CS2) for j in range(9)] for i in range(9)]


def Q_tensor(half=False):
    s = Fr(1, 2) if half else Fr(1)
    return {(i, j, k): s * W[i] / CS2 ** 2 * (dot(VEL[i], VEL[j]) * dot(VEL[i], VEL[k]) - CS2 * dot(VEL[j], VEL[k]))
            for i in range(9) for j in range(9) for k in range(9)}


def A_mat(omega):
    L = L_mat()
    return [[(1 - omega) * (i == j) + omega * L[i][j] for j in range(9)] for i in range(9)]


def local_collision(omega, half=False):
    """Eq. 14 per-site operator, basis (c1, c2, tau) with tau least significant; Fractions."""
    A = A_mat(omega)
    Q = Q_tensor(half)
    D = 9 * 9 * 2
    idx = lambda i, j, t: (i * 9 + j) * 2 + t
    M = np.zeros((D, D), dtype=object)
    M[:, :] = Fr(0)
    for i in range(9):
        for j in range(9):
            M[idx(i, 0, 0), idx(j, 0, 0)] += A[i][j]                       # A (x) |0><0| (x) |0><0|
            for k in range(9):
                M[idx(i, 0, 0), idx(j, k, 1)] += omega * Q[(i, j, k)]     # B_ijk |i><j| (x) |0><k| (x) |0><1|
    for i in range(9):
        for j in range(9):
            for k in range(9):
                for l in range(9):
                    M[idx(i, j, 1), idx(k, l, 1)] += A[i][k] * A[j][l]   # A (x) A (x) |1><1|
    return M


def feq_coefficients(inv_rho):
    """Expand Eq. 3 into polynomial coefficients in f with 1/rho replaced by inv_rho in {'2-rho', '1'}.
    Returns (lin[i][j], quad[i][(j,k)], cub[i][(j,k,l)]) as Fractions (symmetric sums over orderings kept
    as the natural non-symmetrized tensors used in Eq. 5)."""
    # rho*w*(u.c)^2/(2cs^4) = w (rho u.c)^2 /(2 cs^4 rho);  -rho*w*u.u/(2cs^2) = -w |rho u|^2/(2 cs^2 rho)
    quad_core = {(i, j, k): W[i] / (2 * CS2 ** 2) * (dot(VEL[i], VEL[j]) * dot(VEL[i], VEL[k]) - CS2 * dot(VEL[j], VEL[k]))
                 for i in range(9) for j in range(9) for k in range(9)}
    if inv_rho == '1':
        return quad_core, {}
    # 1/rho ~ 2 - rho:  quadratic gets 2 * core, cubic gets -rho * core = sum_l f_l * (-core)
    quad = {key: 2 * v for key, v in quad_core.items()}
    cub = {(i, j, k, l): -v for (i, j, k), v in quad_core.items() for l in range(9)}
    return quad, cub
