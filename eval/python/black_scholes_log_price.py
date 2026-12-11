"""The Python form of eval/programs/black_scholes_log_price.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def black_scholes_log_price(N: marble.Size, sigma: marble.Number, r: marble.Number):
    marble.require(N >= 3)
    return [[(sigma ** 2 * N ** 2 / 2 + (r - sigma ** 2 / 2) * N / 2) * (j == i + 1)
             - (sigma ** 2 * N ** 2 + r) * (i == j)
             + (sigma ** 2 * N ** 2 / 2 - (r - sigma ** 2 / 2) * N / 2) * (j == i - 1)
             for j in range(N)] for i in range(N)]
