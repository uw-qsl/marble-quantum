"""The Python form of eval/programs/first_derivative_order4_unit_interval.mb (its header gives the source)."""
from fractions import Fraction

import marble_quantum as marble


@marble.program
def first_derivative_order4_unit_interval(n: marble.Size):
    N = 2 ** n
    return [[N * (Fraction(2, 3) * ((j == (i + 1) % N) - (j == (i - 1) % N))
                  - Fraction(1, 12) * ((j == (i + 2) % N) - (j == (i - 2) % N)))
             for j in range(N)] for i in range(N)]
