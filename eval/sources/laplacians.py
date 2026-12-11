"""Kharazi et al. (Quantum 9, 1764 (2025)) and Boutot & Dsouza (arXiv:2603.12405), from page images.

Kharazi: Eq. 7 (pdf p.9): (1/h^2) circ(1,-2,1) on N points of [0,1], h = 1/N (Eq. 5), u(0) = u(1).
         Eq. 42/43 (pdf p.18): L = S^-1 - 2I + S^1, "the overall scaling constant of 1/h^2 has been multiplied
         through" (p.17).  Eq. 44: L ~ (1/h^2) sum_{j=-a}^a r_j S^j, r_j from Eq. 9 (pdf p.10) [k! read as a!].
         d-dim (pdf p.20): L = sum_i I^{(x)i} (x) L_1D (x) I^{(x)(d-i-1)}; sign: +Laplacian (negative semidefinite).
Boutot & Dsouza: L_p = (1/h_d^2) circ(1,-2,1) (pdf p.4), Eq. 2 Kronecker sum; scaled L~ = (h^2/4) L in 1D (p.5),
         L~^(D) = (Lambda/4) L, Lambda = (sum_d 1/h_d^2)^-1 (Eq. 3-4); Theorem 1 (p.6) block-encodes L~_p^(1) with alpha 1.
"""
from fractions import Fraction as F
from math import factorial
import numpy as np


def circ_sym(N, coeffs):
    """coeffs {offset: value}, symmetric stencil: row i gets value at column i+offset (mod N), summed."""
    A = np.zeros((N, N), dtype=object)
    A[:] = F(0)
    for i in range(N):
        for t, c in coeffs.items():
            A[i, (i + t) % N] += c
    return A


def lap1d(N, h=F(1)):
    return circ_sym(N, {-1: 1 / h ** 2, 0: -2 / h ** 2, 1: 1 / h ** 2})


def kron_sum(Ls):
    """Kronecker sum over axes (all same size here, so the axis order is immaterial)."""
    N = Ls[0].shape[0]
    d = len(Ls)
    tot = None
    for k, L in enumerate(Ls):
        term = np.array([[F(1)]], dtype=object)
        for j in range(d):
            M = L if j == k else np.identity(N, dtype=object) * F(1)
            term = np.kron(term, M)
        tot = term if tot is None else tot + term
    return tot


def kharazi_r(a):
    """Eq. 9, with the undefined k! read as a!."""
    r = {}
    for j in range(1, a + 1):
        r[j] = F(2 * (-1) ** (j + 1) * factorial(a) ** 2, j ** 2 * factorial(a - j) * factorial(a + j))
        r[-j] = r[j]
    r[0] = -2 * sum(r[j] for j in range(1, a + 1))
    return r
