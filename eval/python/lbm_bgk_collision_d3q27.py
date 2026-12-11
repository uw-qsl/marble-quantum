"""The Python form of eval/programs/lbm_bgk_collision_d3q27.mb (its header gives the source)."""
import itertools
import marble_quantum as marble


@marble.program
def lbm_bgk_collision_d3q27(omega: marble.Number):
    V = range(3)
    vel = [1, -1, 0]
    w1 = [1 / 6, 1 / 6, 2 / 3]
    return marble.Matrix([[(1 - omega) * (a == b) + omega * w1[a[0]] * w1[a[1]] * w1[a[2]] * (1 + 3 * (vel[a[0]] * vel[b[0]] + vel[a[1]] * vel[b[1]] + vel[a[2]] * vel[b[2]])) for b in itertools.product(V, V, V)] for a in itertools.product(V, V, V)])
