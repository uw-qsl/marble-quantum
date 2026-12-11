"""Reference for row 55, written from Kan, Lemieux, Okrut, Sahinoglu before reading the .mb body.

Paper (all read from rendered page images):
  Eq. (3)/(8)/(55): H_I = x sum_r (U_r psi_r^dag psi_{r+1} - U_r^dag psi_r psi_{r+1}^dag)   [= x sum (psi^dag U psi + h.c.)]
  Eq. (10): U_r = sum_{eps=-Lam}^{Lam-1} |eps+1 mod [-Lam, Lam-1]><eps|_r   (link qudit, dimension 2 Lam)
  Eq. (60): psi_r^dag = (X_r - i Y_r)/2 prod_{j<r} Z_j   ((X - iY)/2 = |1><0|)
  Eq. (61)/(62)/(63): psi_r^dag psi_{r+1} = |1><0|_r |0><1|_{r+1},  psi_r psi_{r+1}^dag = -|0><1|_r |1><0|_{r+1}
     H_I = x/4 sum_{r=1}^N {(U+U^dag)(X X + Y Y) + i (U - U^dag)(X Y - Y X)}
  p. 9: alpha = 2 N x is the coefficient 1-norm of Eq. (63) (8 unitaries of weight x/4 per link => 2x per link,
        N links); "number of links (N - 1 for open boundary condition, N for periodic)".
So per link r between sites (r, r+1):  x * (U_r (x) |1><0|_r (x) |0><1|_{r+1} + h.c.).

Reference layout (chosen here; permuted onto ours later): kron(site_1, ..., site_N, link_1, ..., link_L),
site qubit basis |0>,|1>, link basis index k = eps + Lam (k = 0 .. 2 Lam - 1), big-endian.
"""
import numpy as np

I2 = np.eye(2)
RAISE10 = np.array([[0, 0], [1, 0]], dtype=complex)  # |1><0| = (X - iY)/2
LOWER01 = RAISE10.T.copy()                           # |0><1| = (X + iY)/2
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)


def U_link(Lam):
    d = 2 * Lam
    U = np.zeros((d, d), dtype=complex)
    for k in range(d):                    # k = eps + Lam
        U[(k + 1) % d, k] = 1             # |eps+1 mod> <eps|
    return U


def kron_all(ops):
    out = np.array([[1.0 + 0j]])
    for o in ops:
        out = np.kron(out, o)
    return out


def H_I(N, x, Lam, periodic):
    links = [(r, (r + 1) % N) for r in range(N)] if periodic else [(r, r + 1) for r in range(N - 1)]
    L = len(links)
    d = 2 * Lam
    U = U_link(Lam)
    H = 0
    for li, (a, b) in enumerate(links):
        def term(site_ops, link_op):
            ops = [site_ops.get(s, I2) for s in range(N)] + [link_op if l == li else np.eye(d) for l in range(L)]
            return kron_all(ops)
        if a == b:
            raise ValueError('self link')
        T = term({a: RAISE10, b: LOWER01}, U)   # U_r psi_r^dag psi_{r+1}  (JW strings cancel for neighbours)
        H = H + x * (T + T.conj().T)
    return H


def H_I_pauli(N, x, Lam, periodic):
    """Eq. (63) literally, as a cross-check of the |1><0| form."""
    links = [(r, (r + 1) % N) for r in range(N)] if periodic else [(r, r + 1) for r in range(N - 1)]
    L = len(links)
    d = 2 * Lam
    U = U_link(Lam)
    H = 0
    for li, (a, b) in enumerate(links):
        def term(site_ops, link_op):
            ops = [site_ops.get(s, I2) for s in range(N)] + [link_op if l == li else np.eye(d) for l in range(L)]
            return kron_all(ops)
        H = H + x / 4 * (term({a: X, b: X}, U + U.conj().T) + term({a: Y, b: Y}, U + U.conj().T)
                         + 1j * term({a: X, b: Y}, U - U.conj().T) - 1j * term({a: Y, b: X}, U - U.conj().T))
    return H


def coefficient_norm(N, x, periodic):
    return 2 * x * (N if periodic else N - 1)


if __name__ == '__main__':
    for per in (False, True):
        for N in (2, 3):
            if per and N == 2:
                continue
            A, B = H_I(N, 2.5, 1, per), H_I_pauli(N, 2.5, 1, per)
            print(N, per, A.shape, np.abs(A - B).max(), np.allclose(A, A.conj().T))
