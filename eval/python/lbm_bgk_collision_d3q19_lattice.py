"""The Python form of eval/programs/lbm_bgk_collision_d3q19_lattice.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def lbm_bgk_collision_d3q19_lattice(n: marble.Size, omega: marble.Number):
    Q = range(19)
    cx = [-1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    cy = [-1, 0, 0, 0, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, 0, 0, 0, 1]
    cz = [0, -1, 0, 1, 0, -1, 0, 1, -1, 0, 1, -1, 0, 1, 0, -1, 0, 1, 0]
    w = [1 / 36, 1 / 36, 1 / 18, 1 / 36, 1 / 36, 1 / 36, 1 / 18, 1 / 36, 1 / 18, 1 / 3, 1 / 18, 1 / 36, 1 / 18, 1 / 36, 1 / 36, 1 / 36, 1 / 18, 1 / 36, 1 / 36]
    def dot(a, b):
        return cx[a] * cx[b] + cy[a] * cy[b] + cz[a] * cz[b]
    block = marble.Matrix([[(1 - omega) * (a == b) + omega * w[a] * (1 + 3 * dot(a, b)) for b in Q] for a in Q])
    return marble.kron(marble.Matrix([[(i == j) for j in range(2 ** n)] for i in range(2 ** n)]), block)
