"""The Python form of eval/programs/lbm_d3q27_carleman.mb (its header gives the source)."""
import itertools

import marble_quantum as marble


@marble.program
def lbm_d3q27_carleman(n: marble.Size, tau: marble.Number):
    c = [1, -1, 0]
    w = [1/6, 1/6, 2/3]
    W = [(s0, s1, s2, d0, d1, d2) for s0 in range(2 ** n) for s1 in range(2 ** n) for s2 in range(2 ** n)
         for d0 in range(3) for d1 in range(3) for d2 in range(3)]

    def wt(a):
        return w[a[3]] * w[a[4]] * w[a[5]]

    def dot(a, b):
        return c[a[3]] * c[b[3]] + c[a[4]] * c[b[4]] + c[a[5]] * c[b[5]]

    def same(a, b):
        return a[0] == b[0] and a[1] == b[1] and a[2] == b[2]

    S = marble.Matrix([[(a[3] == b[3] and a[4] == b[4] and a[5] == b[5] and a[0] == (b[0] + c[b[3]]) % 2 ** n
                         and a[1] == (b[1] + c[b[4]]) % 2 ** n and a[2] == (b[2] + c[b[5]]) % 2 ** n)
                        - (a == b) for b in W] for a in W])
    f1 = marble.Matrix([[(same(a, b) * wt(a) * (1 + 3 * dot(a, b)) - (a == b)) / tau for b in W] for a in W])
    f2 = marble.Matrix([[same(a, b[0]) * same(a, b[1]) * 3 * wt(a) * (3 * dot(a, b[0]) * dot(a, b[1]) - dot(b[0], b[1]))
                         / tau for b in itertools.product(W, W)] for a in W])
    f3 = marble.Matrix([[same(a, b[0]) * same(a, b[1]) * same(a, b[2]) * 3 * wt(a)
                         * (3 * dot(a, b[1]) * dot(a, b[2]) - dot(b[1], b[2])) * (-1/2) / tau
                         for b in itertools.product(W, W, W)] for a in W])
    L = S + f1
    I = marble.Matrix([[(a == b) for b in W] for a in W])
    z = marble.Matrix([[(a[0] == 0 and a[1] == 0 and a[2] == 0 and a[3] == 0 and a[4] == 0 and a[5] == 0)] for a in W])
    P = z @ marble.conjugate_transpose(z)

    def E(r, s):
        return marble.Matrix([[(p == r and q == s) for q in range(3)] for p in range(3)])

    return (marble.kron(E(0, 0), P, P, L)
            + marble.kron(E(1, 1), P, marble.kron(L, I) + marble.kron(I, L))
            + marble.kron(E(2, 2), marble.kron(L, I, I) + marble.kron(I, L, I) + marble.kron(I, I, L))
            + marble.kron(E(0, 1), P, z, f2)
            + marble.kron(E(0, 2), z, z, f3)
            + marble.kron(E(1, 2), z, marble.kron(I, f2) + marble.kron(f2, I)))
