"""The Python form of eval/programs/lbm_bgk_collision_d2q9.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def lbm_bgk_collision_d2q9(omega: marble.Number):
    Q = range(9)
    cx = [0, 1, 0, -1, 0, 1, -1, -1, 1]
    cy = [0, 0, 1, 0, -1, 1, 1, -1, -1]
    w = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36]
    def dot(a, b):
        return cx[a] * cx[b] + cy[a] * cy[b]
    return marble.Matrix([[(1 - omega) * (a == b) + omega * w[a] * (1 + 3 * dot(a, b)) for b in Q] for a in Q])
