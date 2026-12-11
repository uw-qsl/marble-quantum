"""The Python form of eval/programs/laplacian_periodic_unit_interval.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def laplacian_periodic_unit_interval(n: marble.Size):
    N = 2 ** n
    return [[4 ** n * ((j == (i + 1) % N) - 2 * (i == j) + (j == (i - 1) % N))
             for j in range(N)] for i in range(N)]
