"""The Python form of eval/programs/tfim_ring.mb (its header gives the source)."""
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
def tfim_ring(n: marble.Size, J: marble.Number, h: marble.Number):
    marble.require(n >= 3)
    pauli_1 = pauli(range(2 ** n))
    return sum(-J * pauli_1.Z(k) @ pauli_1.Z((k + 1) % n) - h * pauli_1.X(k) for k in range(n))
