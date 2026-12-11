"""The Python form of eval/programs/queue_mm1.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def queue_mm1(b: marble.Size, lam: marble.Number, mu: marble.Number):
    N = 2 ** b
    return [[lam * (i == j + 1) + mu * (i == j - 1) - (i == j) * (lam * (j < N - 1) + mu * (j > 0)) for j in range(N)]
            for i in range(N)]
