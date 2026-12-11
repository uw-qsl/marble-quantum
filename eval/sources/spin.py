"""References for rows 57-62 (textbook spin models), written before reading the .mb bodies.

Textbook definitions used (Pauli matrices sigma, S = sigma/2):
  TFIM (Sachdev, "Quantum Phase Transitions", Ch. 5; Pfeuty 1970 in sigma form):
     H = -J sum_<ij> sigma^z_i sigma^z_j - h sum_i sigma^x_i
     1D ring: bonds (i, i+1 mod n); critical point h = J.
     2D L x L torus: bonds (r, r + x^) and (r, r + y^) mod L; critical point h/J = 3.04438 (Bloete & Deng 2002),
     a value quoted in the sigma (Pauli) convention -> the (1, 3.04438) setting identifies the Pauli convention.
  J1-J2 Heisenberg on the square lattice (e.g. Schulz, Ziman & Poilblanc 1996; Jiang, Yao & Balents 2012):
     H = J1 sum_<ij> S_i . S_j + J2 sum_<<ij>> S_i . S_j, S = sigma/2,
     nearest bonds r -> r + x^, r + y^; diagonal bonds r -> r + x^ + y^, r + x^ - y^ (all mod L).
  Bond multiplicity: the bond lists are generated per site and direction ("sum over r and delta"), the usual
  convention in numerics; on L = 2 (and for a ring of n = 2) the forward and backward bonds coincide, so a pair of
  neighbours appears twice. `dedupe=True` instead counts each unordered pair once (simple-graph convention).
Reference layout: kron(site_0, ..., site_{n-1}), site_0 most significant, |0> = sigma^z +1; on the torus site
index s = x + L*y (x fastest) -- relabelled onto ours later.
"""
import numpy as np

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.diag([1, -1]).astype(complex)


def op_on(n, ops):
    out = np.array([[1.0 + 0j]])
    for s in range(n):
        out = np.kron(out, ops.get(s, I2))
    return out


def two_site(n, a, b, A, B):
    if a == b:
        raise ValueError('self bond')
    return op_on(n, {a: A, b: B})


def ring_bonds(n, dedupe=False):
    bonds = [(i, (i + 1) % n) for i in range(n)]
    return _dedupe(bonds) if dedupe else bonds


def torus_bonds(L, deltas, dedupe=False):
    bonds = []
    for y in range(L):
        for x in range(L):
            for dx, dy in deltas:
                bonds.append((x + L * y, (x + dx) % L + L * ((y + dy) % L)))
    return _dedupe(bonds) if dedupe else bonds


def _dedupe(bonds):
    seen, out = set(), []
    for a, b in bonds:
        key = (min(a, b), max(a, b))
        if key not in seen:
            seen.add(key)
            out.append((a, b))
    return out


NN = [(1, 0), (0, 1)]
DIAG = [(1, 1), (1, -1)]


def tfim(n, bonds, J, h):
    H = 0
    for a, b in bonds:
        H = H - J * two_site(n, a, b, SZ, SZ)
    for i in range(n):
        H = H - h * op_on(n, {i: SX})
    return H


def heis(n, bonds, J, spin_half=True):
    s = 0.5 if spin_half else 1.0
    H = 0
    for a, b in bonds:
        for P in (SX, SY, SZ):
            H = H + J * s * s * two_site(n, a, b, P, P)
    return H


def j1j2_torus(L, J1, J2, dedupe=False, spin_half=True):
    n = L * L
    return heis(n, torus_bonds(L, NN, dedupe), J1, spin_half) + heis(n, torus_bonds(L, DIAG, dedupe), J2, spin_half)


def childs_heisenberg(n, hs):
    """Row 63 reference: Childs, Maslov, Nam, Ross, Su (PNAS 2018) Eq. (1), PDF p. 2:
    H = sum_{j=1}^n (sigma_j . sigma_{j+1} + h_j sigma^z_j), Pauli matrices, sigma_{n+1} = sigma_1,
    h_j uniform in [-h, h] (h = 1 in their benchmarks)."""
    H = heis(n, ring_bonds(n), 1.0, spin_half=False)
    for j in range(n):
        H = H + hs[j] * op_on(n, {j: SZ})
    return H
