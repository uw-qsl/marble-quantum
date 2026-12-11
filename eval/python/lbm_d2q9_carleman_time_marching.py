"""The Python form of eval/programs/lbm_d2q9_carleman_time_marching.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def lbm_d2q9_carleman_time_marching(n: marble.Size, nt: marble.Size, omega: marble.Number, h: marble.Number):
    cx = [0, 1, 0, -1, 0, 1, -1, -1, 1]
    cy = [0, 0, 1, 0, -1, 1, 1, -1, -1]
    w = [4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36]
    X = [(x1, x2, q) for x1 in range(2 ** n) for x2 in range(2 ** n) for q in range(9)]

    def dot(a, b):
        return cx[a] * cx[b] + cy[a] * cy[b]

    C = marble.Matrix([[(x[0] == y[0] and x[1] == y[1]) * ((1 - omega) * (x[2] == y[2])
                        + omega * w[x[2]] * (1 + 3 * dot(x[2], y[2]))) for y in X] for x in X])
    S = marble.Matrix([[(x[0] == (y[0] + cx[y[2]]) % 2 ** n and x[1] == (y[1] + cy[y[2]]) % 2 ** n
                         and x[2] == y[2]) for y in X] for x in X])
    Id = marble.Matrix([[(x == y) for y in X] for x in X])
    At = (1 - h) * Id + h * (S @ C)
    T = marble.Matrix([[(t == s) for s in range(nt)] for t in range(nt)])
    Tshift = marble.Matrix([[(t == s + 1) for s in range(nt)] for t in range(nt)])
    return marble.kron(T, Id) - marble.kron(Tshift, At)
