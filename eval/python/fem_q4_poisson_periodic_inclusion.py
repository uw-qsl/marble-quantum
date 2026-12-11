"""The Python form of eval/programs/fem_q4_poisson_periodic_inclusion.mb (its header gives the source)."""
import itertools
from fractions import Fraction

import marble_quantum as marble

KEL = (
    (Fraction(2, 3), Fraction(-1, 6), Fraction(-1, 6), Fraction(-1, 3)),
    (Fraction(-1, 6), Fraction(2, 3), Fraction(-1, 3), Fraction(-1, 6)),
    (Fraction(-1, 6), Fraction(-1, 3), Fraction(2, 3), Fraction(-1, 6)),
    (Fraction(-1, 3), Fraction(-1, 6), Fraction(-1, 6), Fraction(2, 3)),
)
OX = (0, 1, 0, 1)
OY = (0, 0, 1, 1)


@marble.program
def fem_q4_poisson_periodic_inclusion(n: marble.Size):
    marble.require(n >= 1)
    N = 2 ** n
    G = marble.Matrix([[(x[0] == (e[0] + OX[e[2]]) % N) and (x[1] == (e[1] + OY[e[2]]) % N)
                        for e in itertools.product(range(N), range(N), range(4))]
                       for x in itertools.product(range(N), range(N))])
    D = marble.Matrix([[(e[0] == f[0] and e[1] == f[1]) * (3 if e[0] < 2 ** (n - 1) and e[1] < 2 ** (n - 1) else 1)
                        * KEL[e[2]][f[2]]
                        for f in itertools.product(range(N), range(N), range(4))]
                       for e in itertools.product(range(N), range(N), range(4))])
    return G @ D @ G.T
