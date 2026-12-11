"""The Python form of eval/programs/lbm_d3q27_moment_collision_lattice.mb (its header gives the source)."""
from fractions import Fraction

import marble_quantum as marble


@marble.program
def lbm_d3q27_moment_collision_lattice(n: marble.Size):
    vel = [1, -1, 0]
    w = [1/4, 1/4, Fraction(1)]
    V = [(d0, d1, d2) for d0 in range(3) for d1 in range(3) for d2 in range(3)]
    block = marble.Matrix([[w[a[0]] * w[a[1]] * w[a[2]]
                            * (1 + 3 * (vel[a[0]] * vel[b[0]] + vel[a[1]] * vel[b[1]] + vel[a[2]] * vel[b[2]]))
                            - (a == b) for b in V] for a in V])
    sites = marble.Matrix([[(i == j) for j in range(2 ** n)] for i in range(2 ** n)])
    return marble.kron(sites, block)
