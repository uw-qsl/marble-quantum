"""The Python form of eval/programs/laplacian_periodic_3d.mb (its header gives the source)."""
import itertools

import marble_quantum as marble


@marble.program
def laplacian_periodic_3d(n: marble.Size):
    return marble.Matrix([[-6 * (i == j)
                           + (i[1] == j[1] and i[2] == j[2])
                           * ((i[0] == (j[0] + 1) % 2 ** n) + (i[0] == (j[0] - 1) % 2 ** n))
                           + (i[0] == j[0] and i[2] == j[2])
                           * ((i[1] == (j[1] + 1) % 2 ** n) + (i[1] == (j[1] - 1) % 2 ** n))
                           + (i[0] == j[0] and i[1] == j[1])
                           * ((i[2] == (j[2] + 1) % 2 ** n) + (i[2] == (j[2] - 1) % 2 ** n))
                           for j in itertools.product(range(2 ** n), range(2 ** n), range(2 ** n))]
                          for i in itertools.product(range(2 ** n), range(2 ** n), range(2 ** n))])
