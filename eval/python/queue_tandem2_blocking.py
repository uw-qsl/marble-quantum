"""The Python form of eval/programs/queue_tandem2_blocking.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def queue_tandem2_blocking(b: marble.Size, lam: marble.Number, mu1: marble.Number, mu2: marble.Number):
    full = 2 ** b - 1
    W = [(x, y) for x in range(2 ** b) for y in range(2 ** b)]
    return [[lam * (i[0] == j[0] + 1 and i[1] == j[1])
             + mu1 * (i[0] == j[0] - 1 and i[1] == j[1] + 1)
             + mu2 * (i[0] == j[0] and i[1] == j[1] - 1)
             - (i == j) * (lam * (j[0] < full) + mu1 * (j[0] > 0 and j[1] < full) + mu2 * (j[1] > 0))
             for j in W] for i in W]
