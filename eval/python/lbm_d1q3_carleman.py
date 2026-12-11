"""The Python form of eval/programs/lbm_d1q3_carleman.mb (its header gives the source)."""
import itertools

import marble_quantum as marble


@marble.program
def lbm_d1q3_carleman(n: marble.Size, tau: marble.Number):
    c = [1, -1, 0]
    w = [1/6, 1/6, 2/3]
    W = [(site, v) for site in range(2 ** n) for v in range(3)]

    def same(a, b):
        return a[0] == b[0]

    S = marble.Matrix([[(a[1] == b[1] and a[0] == (b[0] + c[b[1]]) % 2 ** n) - (a == b) for b in W] for a in W])
    f1 = marble.Matrix([[(same(a, b) * w[a[1]] * (1 + 3 * c[a[1]] * c[b[1]]) - (a == b)) / tau for b in W] for a in W])
    f2 = marble.Matrix([[same(a, b[0]) * same(a, b[1]) * 3 * w[a[1]]
                         * (3 * c[a[1]] * c[b[0][1]] * c[a[1]] * c[b[1][1]] - c[b[0][1]] * c[b[1][1]]) / tau
                         for b in itertools.product(W, W)] for a in W])
    f3 = marble.Matrix([[same(a, b[0]) * same(a, b[1]) * same(a, b[2]) * 3 * w[a[1]]
                         * (3 * c[a[1]] * c[b[1][1]] * c[a[1]] * c[b[2][1]] - c[b[1][1]] * c[b[2][1]]) * (-1/2) / tau
                         for b in itertools.product(W, W, W)] for a in W])
    L = S + f1
    I = marble.Matrix([[(a == b) for b in W] for a in W])
    z = marble.Matrix([[(a[0] == 0 and a[1] == 0)] for a in W])
    P = z @ marble.conjugate_transpose(z)

    def E(r, s):
        return marble.Matrix([[(p == r and q == s) for q in range(3)] for p in range(3)])

    return (marble.kron(E(0, 0), P, P, L)
            + marble.kron(E(1, 1), P, marble.kron(L, I) + marble.kron(I, L))
            + marble.kron(E(2, 2), marble.kron(L, I, I) + marble.kron(I, L, I) + marble.kron(I, I, L))
            + marble.kron(E(0, 1), P, z, f2)
            + marble.kron(E(0, 2), z, z, f3)
            + marble.kron(E(1, 2), z, marble.kron(I, f2) + marble.kron(f2, I)))
