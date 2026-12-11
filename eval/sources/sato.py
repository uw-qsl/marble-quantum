"""Reference for row 53: Sato, Kato, Yano, Ito and Yamamoto (arXiv:2511.14420), from page images.

Paper:
  Eq. 2 (pdf p.3): du/dt = -A(xi) u.
  Eq. 71 (pdf p.14): u_t = (r - s^2/2) u_x + (s^2/2) u_xx - r u ; Eqs. 73/74: u -> 0 as x -> -inf, u_x -> 0 as x -> inf.
  Eq. 76 (pdf p.15): du/dt = ((r - s^2/2) D^pm_{D,N} + (s^2/2) L_{D,N} - r I) u, "both subject to Dirichlet boundary
     conditions on the left endpoint and Neumann conditions on the right endpoint"; Eq. 77: A = -(that bracket).
  App. A Eqs. A1-A3 (pdf p.20): D^pm u_j = (u_{j+1} - u_{j-1})/(2h), Lambda u_j = (u_{j+1} - 2u_j + u_{j-1})/h^2;
     ONLY the Dirichlet-Dirichlet matrices are printed (A3: shifts truncated at both ends).
  Grid: "uniform grid with N nodes" on [x_min, x_max] (p.15), h = "interval of adjacent nodes" (p.20); the
     experiment uses x_min = ln(1e-4), x_max = ln(10K), K = 30, N = 64, r = 0.02, sigma in [0.01, 0.5].
  NOT specified by the paper: the Neumann closure of the last row, and whether N nodes span N-1, N or N+1 intervals.
"""
from fractions import Fraction as F

import numpy as np


def ops_dirichlet(N, h):
    """A3: D^pm and Lambda with Dirichlet at both ends (zero ghosts)."""
    D = np.zeros((N, N), dtype=object); D[:] = F(0)
    L = np.zeros((N, N), dtype=object); L[:] = F(0)
    for j in range(N):
        L[j, j] = F(-2) / h ** 2
        if j + 1 < N:
            D[j, j + 1] = 1 / (2 * h); L[j, j + 1] = 1 / h ** 2
        if j - 1 >= 0:
            D[j, j - 1] = -1 / (2 * h); L[j, j - 1] = 1 / h ** 2
    return D, L


def ops_dir_neu(N, h, closure):
    """Dirichlet left (A3 truncation), Neumann right with a stated closure (the paper does not print one):
       'reflect': ghost u_N = u_{N-2} (second-order, symmetric);  'copy': ghost u_N = u_{N-1} (first-order)."""
    D, L = ops_dirichlet(N, h)
    j = N - 1
    if closure == 'reflect':
        D[j, j - 1] = F(0)
        L[j, j - 1] = 2 / h ** 2
    elif closure == 'copy':
        D[j, j] = 1 / (2 * h)
        L[j, j] = -1 / h ** 2
    return D, L


def generator(D, L, s, r):
    N = D.shape[0]
    return (r - s ** 2 / 2) * D + (s ** 2 / 2) * L - r * np.identity(N, dtype=object) * F(1)
