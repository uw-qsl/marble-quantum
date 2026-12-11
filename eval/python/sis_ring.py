"""The Python form of eval/programs/sis_ring.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def sis_ring(L: marble.Size, delta: marble.Number, lam: marble.Number):
    marble.require(L >= 3)
    N = 2 ** L
    return [[sum(((i == j ^ (1 << k)) - (i == j))
                 * (delta * ((j >> k) & 1) + lam * (1 - ((j >> k) & 1))
                    * (((j >> ((k - 1) % L)) & 1) + ((j >> ((k + 1) % L)) & 1)))
                 for k in range(L))
             for j in range(N)] for i in range(N)]
