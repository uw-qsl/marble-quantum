"""Reference from Ueno, Kanno and Lee (2026), first-order Carleman D2Q9 time marching (rows 36-38), written from the
paper (page images, PDF pages 7-15):
  Table 1 (p. 5): w_R = w_U = w_L = w_D = 1/9, w_UR = w_UL = w_DL = w_DR = 1/36, w_rest = 4/9; Fig. 2 directions.
  Eq. 2.10/2.11 (p. 5-6): f* = f - (1/tau)(f - f_eq), lattice units; omega := 1/tau.
  Eq. 2.20 (p. 10): (F1)_{(nQ+q*)(nQ+q)} = (1/tau)(-delta_{q*q} + w_{q*}(1 + c_q.c_{q*}/cs^2)), cs^2 = 1/3.
  Eq. 2.21-2.22 (p. 10): S_{(n_out Q + q_out)(n Q + q*)} = 1 with (n_out, q_out) = (x_n + c_{q*}, q*) (interior/periodic).
  Eq. 2.32 (p. 12): A^(1) = S (I + F1).  Eq. 2.30-2.31: A~ = (1-h) I + h A^(1).
  Eq. 2.33 (p. 13): L = block lower bidiagonal, I on the diagonal, -A~ on block rows 2..N_t+1 subdiagonal,
                    -I on block rows N_t+2..2^W N_t subdiagonal (idling).
  Eq. 2.34 (p. 14): node register order |n_x>|n_y>|q> (n_x slowest).
"""
from fractions import Fraction as Fr

import numpy as np

# Table 1 / Fig. 2 order: R, U, L, D, UR, UL, DL, DR, rest
UV = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1), (0, 0)]
UW = [Fr(1, 9)] * 4 + [Fr(1, 36)] * 4 + [Fr(4, 9)]
CS2 = Fr(1, 3)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def ueno_blocks(Nx, Ny, tau):
    Q = 9
    N = Nx * Ny
    node = lambda nx, ny: nx * Ny + ny
    F1 = np.zeros((N * Q, N * Q))
    S = np.zeros((N * Q, N * Q))
    for nx in range(Nx):
        for ny in range(Ny):
            n = node(nx, ny)
            for qs in range(Q):          # q*
                for q in range(Q):
                    F1[n * Q + qs, n * Q + q] = float((-(qs == q) + UW[qs] * (1 + dot(UV[q], UV[qs]) / CS2)) / tau)
                nout = node((nx + UV[qs][0]) % Nx, (ny + UV[qs][1]) % Ny)
                S[nout * Q + qs, n * Q + qs] = 1
    return F1, S


def ueno_L(F1, S, h, Nt, n_idle):
    d = F1.shape[0]
    I = np.eye(d)
    A1 = S @ (I + F1)                       # Eq. 2.32
    At = (1 - h) * I + h * A1               # Eq. 2.31
    T = Nt + 1 + n_idle
    L = np.zeros((T * d, T * d))
    for r in range(T):
        L[r * d:(r + 1) * d, r * d:(r + 1) * d] = I
        if 1 <= r <= Nt:
            L[r * d:(r + 1) * d, (r - 1) * d:r * d] = -At
        elif r > Nt:
            L[r * d:(r + 1) * d, (r - 1) * d:r * d] = -I
    return L
