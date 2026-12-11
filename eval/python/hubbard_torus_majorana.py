"""The Python form of eval/programs/hubbard_torus_majorana.mb (its header gives the source)."""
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
def hubbard_torus_majorana(L: marble.Size, t: marble.Number, u: marble.Number):
    Fock = range(2 ** (2 * L * L))
    dx = [1, -1, 0, 0]
    dy = [0, 0, 1, -1]
    pauli_1 = pauli(Fock)
    def mode(s, x, y):
        return s * L * L + x * L + y
    return sum(t / 2 * 1j * pauli_1.gamma0(mode(s, x, y)) @ pauli_1.gamma1(mode(s, (x + dx[d]) % L, (y + dy[d]) % L)) for s in range(2) for x in range(L) for y in range(L) for d in range(4)) + sum(u / 4 * pauli_1.Z(mode(0, x, y)) @ pauli_1.Z(mode(1, x, y)) for x in range(L) for y in range(L))
