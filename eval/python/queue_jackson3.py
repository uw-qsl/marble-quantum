"""The Python form of eval/programs/queue_jackson3.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def queue_jackson3(b: marble.Size, lam: marble.Number, r12: marble.Number, r13: marble.Number,
                   r23: marble.Number, r3: marble.Number, r31: marble.Number):
    full = 2 ** b - 1
    W = [(x, y, z) for x in range(2 ** b) for y in range(2 ** b) for z in range(2 ** b)]
    return [[lam * (i[0] == j[0] + 1 and i[1] == j[1] and i[2] == j[2])
             + r12 * (i[0] == j[0] - 1 and i[1] == j[1] + 1 and i[2] == j[2])
             + r13 * (i[0] == j[0] - 1 and i[1] == j[1] and i[2] == j[2] + 1)
             + r23 * (i[0] == j[0] and i[1] == j[1] - 1 and i[2] == j[2] + 1)
             + r3 * (i[0] == j[0] and i[1] == j[1] and i[2] == j[2] - 1)
             + r31 * (i[0] == j[0] + 1 and i[1] == j[1] and i[2] == j[2] - 1)
             - (i == j) * (lam * (j[0] < full) + r12 * (j[0] > 0 and j[1] < full) + r13 * (j[0] > 0 and j[2] < full)
                           + r23 * (j[1] > 0 and j[2] < full) + r3 * (j[2] > 0) + r31 * (j[2] > 0 and j[0] < full))
             for j in W] for i in W]
