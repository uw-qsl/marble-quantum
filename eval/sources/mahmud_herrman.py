"""Mahmud & Herrman, arXiv:2607.11596, from the page images.

Eq. 1 (p.3): A_h = sum_t c_t S_t with S_t |j> = |j + t mod N>, so S_t[j+t, j] = 1:
   row i holds c_t in column i - t.  Grid (p.3): N = 2^n, h = 1/N.
Eq. 49 (p.20): c_{+1} = a/2 + b, c_0 = -2b, c_{-1} = -a/2 + b, at h = 1; "restoring the grid spacing replaces
   a and b in the stencil by a/h and b/h^2".
Remark VII.1 (p.20): Eq. 49 under Eq. 1 realizes -a d_x + b d_x^2; the reflected c~_t = c_{-t} realizes
   a d_x + b d_x^2; "We present all results for the representative coefficients in Eq. (49)".
Eq. 27 (p.16): fourth-order second-derivative stencil (1/64)(-1, 16, -30, 16, -1), normalized (||H||_inf = 1).
"""
from fractions import Fraction as F
import numpy as np


def shift(N, t):
    S = np.zeros((N, N), dtype=object)
    S[:] = F(0)
    for j in range(N):
        S[(j + t) % N, j] = F(1)
    return S


def stencil_op(N, coeffs):
    """coeffs: {t: c_t}; A = sum_t c_t S_t (Eq. 1)."""
    A = np.zeros((N, N), dtype=object)
    A[:] = F(0)
    for t, c in coeffs.items():
        A = A + c * shift(N, t)
    return A


def adv_diff_eq49(N, a, b, h=F(1)):
    a, b = F(a) / h, F(b) / h ** 2
    return stencil_op(N, {+1: a / 2 + b, 0: -2 * b, -1: -a / 2 + b})


def adv_diff_reflected(N, a, b, h=F(1)):
    a, b = F(a) / h, F(b) / h ** 2
    return stencil_op(N, {+1: b - a / 2, 0: -2 * b, -1: b + a / 2})


def second_deriv_eq27(N):
    return stencil_op(N, {-2: F(-1, 64), -1: F(16, 64), 0: F(-30, 64), 1: F(16, 64), 2: F(-1, 64)})
