"""The Python form of eval/programs/pairing_levels.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def pairing_levels(m: marble.Size):
    marble.require(m >= 1)
    N = 2 ** (2 * m)

    def c(p):
        return marble.Matrix([[(-1) ** ((j & ((1 << p) - 1)).bit_count() % 2) * ((j >> p) & 1) * (i == (j ^ (1 << p)))
                               for j in range(N)] for i in range(N)])

    def pair(l):
        return c(2 * l + 1) @ c(2 * l)

    return sum(marble.conjugate_transpose(pair(k)) @ pair(l) for k in range(m) for l in range(m))
