"""The Python form of eval/programs/advection_diffusion_periodic_unit_interval.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def advection_diffusion_periodic_unit_interval(n: marble.Size, a: marble.Number, b: marble.Number):
    N = 2 ** n
    return [[(a * N / 2 + b * N ** 2) * (j == (i - 1) % N) - 2 * b * N ** 2 * (i == j)
             + (b * N ** 2 - a * N / 2) * (j == (i + 1) % N) for j in range(N)] for i in range(N)]
