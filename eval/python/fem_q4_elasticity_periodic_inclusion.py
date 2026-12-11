"""The Python form of eval/programs/fem_q4_elasticity_periodic_inclusion.mb (its header gives the source)."""
import itertools
from fractions import Fraction

import marble_quantum as marble

KE = (
    (Fraction(45, 91), Fraction(5, 28), Fraction(-55, 182), Fraction(-5, 364), Fraction(-45, 182), Fraction(-5, 28), Fraction(5, 91), Fraction(5, 364)),
    (Fraction(5, 28), Fraction(45, 91), Fraction(5, 364), Fraction(5, 91), Fraction(-5, 28), Fraction(-45, 182), Fraction(-5, 364), Fraction(-55, 182)),
    (Fraction(-55, 182), Fraction(5, 364), Fraction(45, 91), Fraction(-5, 28), Fraction(5, 91), Fraction(-5, 364), Fraction(-45, 182), Fraction(5, 28)),
    (Fraction(-5, 364), Fraction(5, 91), Fraction(-5, 28), Fraction(45, 91), Fraction(5, 364), Fraction(-55, 182), Fraction(5, 28), Fraction(-45, 182)),
    (Fraction(-45, 182), Fraction(-5, 28), Fraction(5, 91), Fraction(5, 364), Fraction(45, 91), Fraction(5, 28), Fraction(-55, 182), Fraction(-5, 364)),
    (Fraction(-5, 28), Fraction(-45, 182), Fraction(-5, 364), Fraction(-55, 182), Fraction(5, 28), Fraction(45, 91), Fraction(5, 364), Fraction(5, 91)),
    (Fraction(5, 91), Fraction(-5, 364), Fraction(-45, 182), Fraction(5, 28), Fraction(-55, 182), Fraction(5, 364), Fraction(45, 91), Fraction(-5, 28)),
    (Fraction(5, 364), Fraction(-55, 182), Fraction(5, 28), Fraction(-45, 182), Fraction(-5, 364), Fraction(5, 91), Fraction(-5, 28), Fraction(45, 91)),
)

OX = (0, 1, 1, 0)
OY = (0, 0, 1, 1)


@marble.program
def fem_q4_elasticity_periodic_inclusion(n: marble.Size):
    marble.require(n >= 1)
    N = 2 ** n
    G = marble.Matrix([[(x[0] == (e[0] + OX[e[2]]) % N) and (x[1] == (e[1] + OY[e[2]]) % N) and (x[2] == e[3])
                        for e in itertools.product(range(N), range(N), range(4), range(2))]
                       for x in itertools.product(range(N), range(N), range(2))])
    D = marble.Matrix([[(e[0] == f[0] and e[1] == f[1]) * (3 if e[0] < 2 ** (n - 1) and e[1] < 2 ** (n - 1) else 1)
                        * KE[2 * e[2] + e[3]][2 * f[2] + f[3]]
                        for f in itertools.product(range(N), range(N), range(4), range(2))]
                       for e in itertools.product(range(N), range(N), range(4), range(2))])
    return G @ D @ G.T
