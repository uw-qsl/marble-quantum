"""Helle et al., arXiv:2512.22163v3, from the page images.

Sec. 3 (pdf p.5): x_j = j*dx, 0 <= j < N, dx = d/N, periodic (x_{j+Nk} = x_j).
Eq. 3.1: delta_j f(x) = (f(x + j dx/2) - f(x - j dx/2)) / (j dx)  ->  delta_{2j} f(x) = (f(x+j dx) - f(x-j dx))/(2j dx).
Thm 3.1: D_2p = sum_{j=1}^p alpha_j delta_{2j},  alpha_j = 2(-1)^{j+1} (p!)^2 / ((p+j)!(p-j)!).
Def. 4.1 (pdf p.6): T|k> = |k+1>.  Eq. 4.1: delta_{2j} = (T^j - T^-j)/(2 j dx) "as operators on H_n".
   With T|k> = |k+1>, (T^j v)_k = v_{k-j}, so the Eq. 4.1 MATRIX is the transpose (= negative) of the grid operator
   of Eq. 3.1.  Both are built here:
   grid  (Eq. 3.1/Thm 3.1): row i: +alpha_j/(2j dx) at column i+j, -alpha_j/(2j dx) at column i-j.
   ket   (Eq. 4.1 + Def 4.1): the transpose.
"""
from fractions import Fraction as F
from math import factorial
import numpy as np


def alpha(p, j):
    return F(2 * (-1) ** (j + 1) * factorial(p) ** 2, factorial(p + j) * factorial(p - j))


def D2p_grid(N, p, dx=F(1)):
    A = np.zeros((N, N), dtype=object)
    A[:] = F(0)
    for i in range(N):
        for j in range(1, p + 1):
            A[i, (i + j) % N] += alpha(p, j) / (2 * j * dx)
            A[i, (i - j) % N] -= alpha(p, j) / (2 * j * dx)
    return A


def D2p_ket(N, p, dx=F(1)):
    """Eq. 4.1 with T|k> = |k+1>: matrix T[k+1, k] = 1."""
    T = np.zeros((N, N), dtype=object)
    T[:] = F(0)
    for k in range(N):
        T[(k + 1) % N, k] = F(1)
    def Tp(e):
        M = np.identity(N, dtype=object) * F(1)
        for _ in range(e % N):
            M = T.dot(M)
        return M
    A = np.zeros((N, N), dtype=object)
    A[:] = F(0)
    for j in range(1, p + 1):
        A = A + alpha(p, j) * (Tp(j) - Tp(-j)) / (2 * j * dx)
    return A
