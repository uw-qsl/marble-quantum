"""The Python form of eval/programs/lbm_d3q27_quadratic_tiled_lattice.mb (its header gives the source)."""
import itertools

import marble_quantum as marble


@marble.program
def lbm_d3q27_quadratic_tiled_lattice(n: marble.Size):
    vel = [1, -1, 0]
    w = [1/4, 1/4, 1]

    def dot(a, b):
        return vel[a[0]] * vel[b[0]] + vel[a[1]] * vel[b[1]] + vel[a[2]] * vel[b[2]]

    def wt(a):
        return w[a[0]] * w[a[1]] * w[a[2]]

    block = marble.Matrix([[wt(a) * (-3 * dot(a, b[0]) * dot(a, b[1]) + dot(b[0], b[1]))
                            for b in itertools.product(itertools.product(range(3), range(3), range(3)), itertools.product(range(3), range(3), range(3)), itertools.product(range(3), range(3), range(3)))]
                           for a in itertools.product(range(3), range(3), range(3))])
    return marble.kron(marble.Matrix([[(i == j) for j in range(2 ** n)] for i in range(2 ** n)]), block)
