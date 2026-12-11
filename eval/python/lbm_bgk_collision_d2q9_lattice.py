"""The Python form of eval/programs/lbm_bgk_collision_d2q9_lattice.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def lbm_bgk_collision_d2q9_lattice(n: marble.Size, omega: marble.Number):
    Q = range(9)
    cx = [0, 1, 0, -1, 0, 1, -1, -1, 1]
    cy = [0, 0, 1, 0, -1, 1, 1, -1, -1]
    w = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36]
    def dot(a, b):
        return cx[a] * cx[b] + cy[a] * cy[b]
    block = marble.Matrix([[(1 - omega) * (a == b) + omega * w[a] * (1 + 3 * dot(a, b)) for b in Q] for a in Q])
    return marble.kron(marble.Matrix([[(i == j) for j in range(2 ** n)] for i in range(2 ** n)]), block)
