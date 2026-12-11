"""Reference matrices for Suresh, arXiv:2609.17796v2, written from the paper's equations only.

Index convention (paper p.5, below Eq. 11): in "A (x) B" the LEFT factor acts on the x register,
which is the LEAST significant.  So the paper's A (x) B is numpy kron(B, A) with flat index
i = ix + N*iy.  For elasticity the dof qubit d is the MOST significant (p.6): index = ix + N*iy + N^2*d.
"""
from fractions import Fraction as F
import numpy as np


def S(N):
    """Eq. 8: S_c |j> = |j+1 mod N>."""
    M = np.zeros((N, N))
    for j in range(N):
        M[(j + 1) % N, j] = 1
    return M


def circ(a, b, c, N):
    """p.4: circ(a,b,c): a on sub-diagonal, b on diagonal, c on super-diagonal, wrapping."""
    Sc = S(N)
    return a * Sc + b * np.eye(N) + c * Sc.T


def K1D(N):
    return circ(-1, 2, -1, N)          # Eq. 6/7


def M1D(N):
    return circ(1, 4, 1, N) / 6        # p.5 below Table 2


def G1D(N):
    return circ(-1, 0, 1, N) / 2       # p.5 below Eq. 17


def pk(A, B):
    """Paper's A (x) B: A on x (least significant), B on y."""
    return np.kron(B, A)


def poisson_homog(N):
    """Eq. 10."""
    return pk(K1D(N), M1D(N)) + pk(M1D(N), K1D(N))


def elasticity_homog(N, E, nu):
    """Eqs. 14-17, C = E/(1-nu^2)."""
    C = E / (1 - nu ** 2)
    K, M, G = K1D(N), M1D(N), G1D(N)
    Kxx = C * (pk(K, M) + (1 - nu) / 2 * pk(M, K))
    Kyy = C * ((1 - nu) / 2 * pk(K, M) + pk(M, K))
    Kxy = -C * (1 + nu) / 2 * pk(G, G)
    return np.block([[Kxx, Kxy], [Kxy.T, Kyy]])


# Eq. 35: Q4 Poisson element, corners counterclockwise from lower-left
KE_POISSON = np.array([[4, -1, -2, -1], [-1, 4, -1, -2], [-2, -1, 4, -1], [-1, -2, -1, 4]]) / 6
CORNERS = [(0, 0), (1, 0), (1, 1), (0, 1)]  # counterclockwise from lower-left (p.10)
CIDX = {c: k for k, c in enumerate(CORNERS)}
OFFSETS = [(0, 0), (-1, 0), (0, -1), (-1, -1)]  # Eq. 25


def chi_interval(N):
    """p.8: element e=(ex,ey) (index of its lower-left node, Fig. 2) is inside iff
    ex in [N/4, 3N/4) and ey in [N/4, 3N/4)  (real-valued bounds)."""
    ch = np.zeros((N, N), dtype=int)
    for ex in range(N):
        for ey in range(N):
            if N / 4 <= ex < 3 * N / 4 and N / 4 <= ey < 3 * N / 4:
                ch[ex, ey] = 1
    return ch


def chi_eq30(m):
    """Eq. 30 (stated for m >= 2): chi = (e_x,m-1 xor e_x,m-2) and (e_y,m-1 xor e_y,m-2)."""
    N = 2 ** m
    ch = np.zeros((N, N), dtype=int)
    for ex in range(N):
        for ey in range(N):
            bx = ((ex >> (m - 1)) & 1) ^ ((ex >> (m - 2)) & 1)
            by = ((ey >> (m - 1)) & 1) ^ ((ey >> (m - 2)) & 1)
            ch[ex, ey] = bx & by
    return ch


def moduli(chi, E1, E2):
    """Eq. 24: E_e = E2 + (E1-E2) chi_e."""
    return E2 + (E1 - E2) * chi


def poisson_two_phase_eqs(N, Ee):
    """Eqs. 33-37 literally: K = sum_{(a,b)} D_(a,b) T_(a,b),
    T_(a,b) = sum_{c'} k[c,c'] S^{-dx} (x) S^{-dy}, c = -(a,b), delta = (a,b)+c',
    D_(a,b) = diag(E_{i+(a,b)})_i."""
    Sc = S(N)
    def Sp(k):  # S_c^k for any integer k (S_c^N = I)
        return np.linalg.matrix_power(Sc, k % N)
    K = np.zeros((N * N, N * N))
    for (a, b) in OFFSETS:
        c = (-a, -b)
        T = np.zeros((N * N, N * N))
        for cp in CORNERS:
            dx, dy = a + cp[0], b + cp[1]
            T += KE_POISSON[CIDX[c], CIDX[cp]] * pk(Sp(-dx), Sp(-dy))
        D = np.zeros(N * N)
        for ix in range(N):
            for iy in range(N):
                D[ix + N * iy] = Ee[(ix + a) % N, (iy + b) % N]
        K += np.diag(D) @ T
    return K


def assemble(N, Ee, ke, ndof):
    """Standard FE assembly: element e=(ex,ey) has lower-left node (ex,ey); corner c of it is node
    (ex+cx, ey+cy) mod N.  Global index: node + N^2 * dof (dof most significant)."""
    K = np.zeros((ndof * N * N, ndof * N * N))
    for ex in range(N):
        for ey in range(N):
            for ci, c in enumerate(CORNERS):
                for cj, cp in enumerate(CORNERS):
                    ni = ((ex + c[0]) % N) + N * ((ey + c[1]) % N)
                    nj = ((ex + cp[0]) % N) + N * ((ey + cp[1]) % N)
                    for di in range(ndof):
                        for dj in range(ndof):
                            K[ni + N * N * di, nj + N * N * dj] += Ee[ex, ey] * ke[ndof * ci + di, ndof * cj + dj]
    return K


def q4_plane_stress(E, nu, t=1.0):
    """Bilinear Q4 on the unit square, 2x2 Gauss, plane-stress D.  Local dof order: corner-major,
    (ux, uy) per corner, corners counterclockwise from lower-left."""
    D = E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    g = 1 / np.sqrt(3)
    ke = np.zeros((8, 8))
    for xi in (-g, g):
        for eta in (-g, g):
            # map [-1,1]^2 -> [0,1]^2, x = (1+xi)/2
            x, y = (1 + xi) / 2, (1 + eta) / 2
            # N_c = phi_cx(x) phi_cy(y), phi_0 = 1-s, phi_1 = s
            dNdx, dNdy = [], []
            for (cx, cy) in CORNERS:
                px = x if cx else 1 - x
                py = y if cy else 1 - y
                dpx = 1 if cx else -1
                dpy = 1 if cy else -1
                dNdx.append(dpx * py)
                dNdy.append(px * dpy)
            B = np.zeros((3, 8))
            for k in range(4):
                B[0, 2 * k] = dNdx[k]
                B[1, 2 * k + 1] = dNdy[k]
                B[2, 2 * k] = dNdy[k]
                B[2, 2 * k + 1] = dNdx[k]
            ke += B.T @ D @ B * t * 0.25  # weight 1*1, Jacobian det = 1/4
    return ke


def q4_poisson_element():
    """Same quadrature route for the scalar element, to cross-check Eq. 35."""
    g = 1 / np.sqrt(3)
    ke = np.zeros((4, 4))
    for xi in (-g, g):
        for eta in (-g, g):
            x, y = (1 + xi) / 2, (1 + eta) / 2
            gr = []
            for (cx, cy) in CORNERS:
                px = x if cx else 1 - x
                py = y if cy else 1 - y
                gr.append(np.array([(1 if cx else -1) * py, px * (1 if cy else -1)]))
            for i in range(4):
                for j in range(4):
                    ke[i, j] += gr[i] @ gr[j] * 0.25
    return ke


def elasticity_two_phase(N, Ee, nu):
    ke = q4_plane_stress(1.0, nu)
    return assemble(N, Ee, ke, 2)
