"""The Python form of eval/programs/second_derivative_order4_periodic.mb (its header gives the source)."""
from fractions import Fraction

import marble_quantum as marble


@marble.program
def second_derivative_order4_periodic(n: marble.Size):
    N = 2 ** n
    return [[-Fraction(5, 2) * (i == j)
             + Fraction(4, 3) * ((j == (i + 1) % N) + (j == (i - 1) % N))
             - Fraction(1, 12) * ((j == (i + 2) % N) + (j == (i - 2) % N))
             for j in range(N)] for i in range(N)]
