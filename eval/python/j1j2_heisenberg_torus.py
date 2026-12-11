"""The Python form of eval/programs/j1j2_heisenberg_torus.mb (its header gives the source)."""
import marble_quantum as marble


class pauli(marble.Library):
    def __init__(self, R):
        self.R = R

    def Z(self, p):
        return marble.Matrix([[(-1) ** ((j >> p) & 1) * (i == j) for j in self.R] for i in self.R])

    def X(self, p):
        return marble.Matrix([[(i == j ^ 1 << p) for j in self.R] for i in self.R])

    def Y(self, p):
        return marble.Matrix([[1j * (-1) ** ((j >> p) & 1) * (i == j ^ 1 << p) for j in self.R] for i in self.R])

    def Zbelow(self, p):
        return marble.Matrix([[(-1) ** ((j & (1 << p) - 1).bit_count() % 2) * (i == j) for j in self.R] for i in self.R])

    def gamma0(self, p):
        return self.Zbelow(p) @ self.X(p)

    def gamma1(self, p):
        return self.Zbelow(p) @ self.Y(p)


@marble.program
def j1j2_heisenberg_torus(L: marble.Size, J1: marble.Number, J2: marble.Number):
    marble.require(L >= 2)
    pauli_1 = pauli(range(2 ** (L * L)))
    def s(x, y):
        return x * L + y
    def SS(p, q):
        return 1 / 4 * (pauli_1.X(p) @ pauli_1.X(q) + pauli_1.Y(p) @ pauli_1.Y(q) + pauli_1.Z(p) @ pauli_1.Z(q))
    return sum(J1 * (SS(s(x, y), s((x + 1) % L, y)) + SS(s(x, y), s(x, (y + 1) % L))) for x in range(L) for y in range(L)) + sum(J2 * (SS(s(x, y), s((x + 1) % L, (y + 1) % L)) + SS(s((x + 1) % L, y), s(x, (y + 1) % L))) for x in range(L) for y in range(L))
