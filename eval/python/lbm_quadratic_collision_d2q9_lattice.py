"""The Python form of eval/programs/lbm_quadratic_collision_d2q9_lattice.mb (its header gives the source)."""
import itertools

import marble_quantum as marble


@marble.program
def lbm_quadratic_collision_d2q9_lattice(n: marble.Size):
    cx = [0, 1, 0, -1, 0, 1, -1, -1, 1]
    cy = [0, 0, 1, 0, -1, 1, 1, -1, -1]
    w = [4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36]

    def dot(a, b):
        return cx[a] * cx[b] + cy[a] * cy[b]

    block = marble.Matrix([[w[a] * (9/2 * dot(a, b[0]) * dot(a, b[1]) - 3/2 * dot(b[0], b[1]))
                            for b in itertools.product(range(9), range(9))] for a in range(9)])
    return marble.kron(marble.Matrix([[(i == j) for j in range(2 ** n)] for i in range(2 ** n)]), block)
