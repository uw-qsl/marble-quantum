"""The Python form of eval/programs/advection_diffusion_periodic.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def advection_diffusion_periodic(n: marble.Size, a: marble.Number, b: marble.Number):
    N = 2 ** n
    return [[(a / 2 + b) * (j == (i - 1) % N) - 2 * b * (i == j) + (b - a / 2) * (j == (i + 1) % N)
             for j in range(N)] for i in range(N)]
