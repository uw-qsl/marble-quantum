"""Reference for row 56, written from Liu, Du, Lin, Vary, Yang before reading the .mb body.

Paper (read from rendered page images):
  Eq. (2) p. 2: H_pair = sum_{alpha,beta} sum_{m_a>0, m_b>0} G c^dag_{a,m} c^dag_{a,-m} c_{b,-m} c_{b,m}
  p. 3: Q(n,l,j,m) = 2p, Q(n,l,j,-m) = 2p+1.  Eq. (3): canonical anticommutation relations.
  Eq. (39) p. 16 / Eq. (40) p. 17: H_pair = sum_{l1,l2 in {0,1,2}} c^dag_{2 l1} c^dag_{2 l1 + 1} c_{2 l2 + 1} c_{2 l2}
     (all 9 coefficients 1; Table 1: 6 single-particle states 0..5, pairs (0,1), (2,3), (4,5)).
  p. 18: "(0, 1, 3) is equivalent to |110100>"  => qubit j_k = occupation of mode k, j_0 leftmost.
  Eq. (41) p. 18: the M_J = +1/2 block, used below as a cross-check.
Generalised here to P pair levels (P = 3 is the paper's instance).
Fermions realised by Jordan-Wigner on modes 0..2P-1 (any JW order gives the same matrix for this H, since every
term is a product of two even pair operators; we use the explicit operators anyway).
Reference layout: kron(mode_0, ..., mode_{2P-1}), mode_0 most significant (the paper's |j_0 j_1 ...>).
"""
import numpy as np

A1 = np.array([[0, 1], [0, 0]], dtype=complex)   # |0><1| annihilate
Zm = np.diag([1, -1]).astype(complex)
I2 = np.eye(2, dtype=complex)


def annihilators(M):
    ops = []
    for k in range(M):
        mats = [Zm] * k + [A1] + [I2] * (M - k - 1)
        out = np.array([[1.0 + 0j]])
        for m in mats:
            out = np.kron(out, m)
        ops.append(out)
    return ops


def H_pair(P):
    M = 2 * P
    c = annihilators(M)
    cd = [o.conj().T for o in c]
    H = 0
    for l1 in range(P):
        for l2 in range(P):
            H = H + cd[2 * l1] @ cd[2 * l1 + 1] @ c[2 * l2 + 1] @ c[2 * l2]
    return H


def eq41_check():
    H = H_pair(3)
    states = [(0, 1, 3), (0, 1, 5), (0, 3, 5), (1, 2, 3), (1, 2, 5), (1, 3, 4), (1, 4, 5), (2, 3, 5), (3, 4, 5)]
    idx = [sum(1 << (5 - k) for k in s) for s in states]
    B = H[np.ix_(idx, idx)].real
    eq41 = np.array([
        [1, 0, 0, 0, 0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 1]])
    return np.abs(B - eq41).max()


if __name__ == '__main__':
    print('Eq. (41) block reproduced, max|diff| =', eq41_check())
