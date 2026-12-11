"""The Python form of eval/programs/tasep_ring.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def tasep_ring(L: marble.Size, p: marble.Number):
    marble.require(L >= 3)
    N = 2 ** L
    return [[sum(p * ((j >> k) & 1 == 1 and (j >> ((k + 1) % L)) & 1 == 0)
                 * ((i == j ^ (1 << k) ^ (1 << ((k + 1) % L))) - (i == j))
                 for k in range(L))
             for j in range(N)] for i in range(N)]
