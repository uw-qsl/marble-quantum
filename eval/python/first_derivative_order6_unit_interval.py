"""The Python form of eval/programs/first_derivative_order6_unit_interval.mb (its header gives the source)."""
from fractions import Fraction

import marble_quantum as marble


@marble.program
def first_derivative_order6_unit_interval(n: marble.Size):
    N = 2 ** n
    return [[N * (Fraction(3, 4) * ((j == (i + 1) % N) - (j == (i - 1) % N))
                  - Fraction(3, 20) * ((j == (i + 2) % N) - (j == (i - 2) % N))
                  + Fraction(1, 60) * ((j == (i + 3) % N) - (j == (i - 3) % N)))
             for j in range(N)] for i in range(N)]
