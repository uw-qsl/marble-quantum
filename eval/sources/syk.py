"""Reference for row 66: Babbush, Berry and Neven, Phys. Rev. A 99, 040301(R) (2019), from page images: Eq. 1 (p. 1),
H = 1/(4 x 4!) sum over p, q, r, s = 0 .. N - 1 of J_pqrs gamma_p gamma_q gamma_r gamma_s, with the Majoranas of Eq. 18
(p. 3), gamma_l = X_l Z_(l-1) ... Z_0 on N qubits. Summed literally, for any couplings J (the program's table J is
data the language refuses, so the check gives both the same couplings)."""
import itertools

import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)


def kron_lsb(ops, nq):
    """kron with qubit nq - 1 most significant, so qubit q is bit q of the index (the programs' layout)."""
    out = np.array([[1.0 + 0j]])
    for q in reversed(range(nq)):
        out = np.kron(out, ops.get(q, I2))
    return out


def majoranas_eq18(N, top=X):
    """Eq. 18: gamma_l = X_l Z_(l-1) ... Z_0 on N qubits (`top` = Y gives the other family, a control)."""
    out = []
    for l in range(N):
        ops = {q: Z for q in range(l)}
        ops[l] = top
        out.append(kron_lsb(ops, N))
    return out


def eq1(N, J, gamma):
    """Eq. 1 summed over all p, q, r, s with the couplings J(p, q, r, s)."""
    H = np.zeros((2 ** N, 2 ** N), dtype=complex)
    for p, q, r, s in itertools.product(range(N), repeat=4):
        c = J(p, q, r, s)
        if c:
            H += c * gamma[p] @ gamma[q] @ gamma[r] @ gamma[s]
    return H / (4 * 24)
