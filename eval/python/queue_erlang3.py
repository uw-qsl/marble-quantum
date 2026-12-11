"""The Python form of eval/programs/queue_erlang3.mb (its header gives the source)."""
from fractions import Fraction

import marble_quantum as marble


@marble.program
def queue_erlang3(b: marble.Size, lam: marble.Number):
    rate = [Fraction(3), Fraction(3), Fraction(3)]
    cont = [Fraction(1), Fraction(1), Fraction(0)]
    W = [(x, y) for x in range(2 ** b) for y in range(3)]
    return [[lam * (i[0] == j[0] + 1 and i[1] == j[1])
             + (j[0] > 0) * rate[j[1]] * cont[j[1]] * (i[0] == j[0] and i[1] == j[1] + 1)
             + (j[0] > 0) * rate[j[1]] * (1 - cont[j[1]]) * (i[0] == j[0] - 1 and i[1] == 0)
             - (i == j) * (lam * (j[0] < 2 ** b - 1) + (j[0] > 0) * rate[j[1]])
             for j in W] for i in W]
