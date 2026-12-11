"""The Python form of eval/programs/kinetic_first_quantized.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def kinetic_first_quantized(np: marble.Size):
    marble.require(np >= 2)
    N = 2 ** (6 * np)
    return [[(i == j) * 0.5 * sum(((j // 2 ** (np * k)) % 2 ** (np - 1)) ** 2 for k in range(6))
             for j in range(N)] for i in range(N)]
