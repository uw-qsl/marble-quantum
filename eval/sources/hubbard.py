"""Reference for rows 64-65, written from Kan & Symons (arXiv:2411.02160v2) before reading the .mb body.

Paper (rendered PDF p. 13 = Supplementary p. 2):
  Eq. (12): H = t sum_{<i,j>,sigma} a^dag_{i sigma} a_{j sigma} + u sum_{i, sigma != sigma'} (n_{i sigma} - 1/2)(n_{i sigma'} - 1/2)
  Eq. (13): H = t/2 sum_{<i,j>,sigma} (X Zvec X + Y Zvec Y) + u/4 sum_{i, sigma != sigma'} Z_{i sigma} Z_{i sigma'}
  JW: "serpentine path, where fermions at the same site with opposite spins are neighbors, i.e., spin is the fastest
       changing variable"; L x L lattice with periodic boundary conditions.
  Eq. (14): PREP: per site one u-term |0>_sigma |1>_sigma' with weight u/(4 lambda); per (site, sigma) four hopping
       directions i +- x^, i +- y^ with weight t/(2 lambda).  Eq. (15): lambda = 4 L^2 t + u L^2 / 4.
Reading fixed by lambda (Eq. 15) and PREP (Eq. 14):
  * interaction = u sum_i (n_up - 1/2)(n_dn - 1/2) = (u/4) sum_i Z_up Z_dn  (once per site; no identity term);
  * hopping = t sum_i sum_{delta in {+x, +y}} sum_sigma (a^dag_{i} a_{i+delta} + h.c.)
            = t sum over the 4 directions of a^dag_i a_{i+delta}  (Eq. 12 with <i,j> ordered), sign +t;
    on L = 2 this counts each neighbour pair twice (i + x = i - x), as lambda = 4 L^2 t requires;
    on L = 1 every bond is a self-loop: Eq. (12) read literally gives t * 4 * (n_up + n_dn) ('literal'),
    Eq. (13) read literally gives a constant 4t ('pauli'), and the graph convention gives no hopping ('none').
Reference layout: JW mode p = 2 * snake(i) + s (s = 0 up, 1 down), snake = row y, x left-to-right on even y and
right-to-left on odd y; qubit p = mode p; kron(qubit_0, ..., qubit_{M-1}) with qubit_0 most significant.
"""
import numpy as np

A1 = np.array([[0, 1], [0, 0]], dtype=complex)
Zm = np.diag([1, -1]).astype(complex)
I2 = np.eye(2, dtype=complex)


def kron_all(ms):
    out = np.array([[1.0 + 0j]])
    for m in ms:
        out = np.kron(out, m)
    return out


def annihilators(M):
    return [kron_all([Zm] * k + [A1] + [I2] * (M - k - 1)) for k in range(M)]


def snake_index(L):
    order = []
    for y in range(L):
        xs = range(L) if y % 2 == 0 else range(L - 1, -1, -1)
        for x in xs:
            order.append((x, y))
    return {site: k for k, site in enumerate(order)}


def mode_of(L, x, y, s, snake=None):
    snake = snake or snake_index(L)
    return 2 * snake[(x, y)] + s


def H_hubbard(L, t, u, l1_mode='literal', mode_map=None):
    M = 2 * L * L
    c = annihilators(M)
    cd = [o.conj().T for o in c]
    mm = mode_map or (lambda x, y, s: mode_of(L, x, y, s))
    H = np.zeros((2 ** M, 2 ** M), dtype=complex)
    Id = np.eye(2 ** M)
    for y in range(L):
        for x in range(L):
            for (dx, dy) in ((1, 0), (0, 1)):
                xx, yy = (x + dx) % L, (y + dy) % L
                for s in (0, 1):
                    p, q = mm(x, y, s), mm(xx, yy, s)
                    if p == q:
                        if l1_mode == 'literal':
                            H += t * (cd[p] @ c[p] + cd[p] @ c[p])
                        elif l1_mode == 'pauli':
                            H += t * Id      # t/2 (X X + Y Y) = t I for each of the two directions in this pair
                        continue
                    H += t * (cd[p] @ c[q] + cd[q] @ c[p])
            nu = cd[mm(x, y, 0)] @ c[mm(x, y, 0)]
            nd = cd[mm(x, y, 1)] @ c[mm(x, y, 1)]
            H += u * (nu - 0.5 * Id) @ (nd - 0.5 * Id)
    return H


def lam(L, t, u):
    return 4 * L * L * t + u * L * L / 4
