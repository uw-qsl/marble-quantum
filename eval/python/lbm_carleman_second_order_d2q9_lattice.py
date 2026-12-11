"""The Python form of eval/programs/lbm_carleman_second_order_d2q9_lattice.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def lbm_carleman_second_order_d2q9_lattice(n: marble.Size, omega: marble.Number):
    cx = [0, 1, 0, -1, 0, 1, -1, -1, 1]
    cy = [0, 0, 1, 0, -1, 1, 1, -1, -1]
    w = [4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36]
    X = [(x1, x2) for x1 in range(10) for x2 in range(9)]

    def dot(a, b):
        return cx[a] * cx[b] + cy[a] * cy[b]

    def A(a, b):
        return (1 - omega) * (a == b) + omega * w[a] * (1 + 3 * dot(a, b))

    def B(a, b, c):
        return omega * w[a] * (9 * dot(a, b) * dot(a, c) - 3 * dot(b, c))

    block = marble.Matrix([[(x[0] == 9 and y[0] == 9) * A(x[1], y[1])
                            + (x[0] == 9 and y[0] < 9) * B(x[1], y[0], y[1])
                            + (x[0] < 9 and y[0] < 9) * A(x[0], y[0]) * A(x[1], y[1])
                            for y in X] for x in X])
    sites = marble.Matrix([[(i == j) for j in range(2 ** n)] for i in range(2 ** n)])
    return marble.kron(sites, block)
