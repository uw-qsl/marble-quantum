"""The Python form of eval/programs/ssh_chain_periodic.mb (its header gives the source)."""
import marble_quantum as marble


@marble.program
def ssh_chain_periodic(n: marble.Size, v: marble.Number, w: marble.Number):
    marble.require(n >= 1)
    N = 2 ** n
    return [[v * (i == (j ^ 1)) + w * ((j % 2 == 1) * (i == (j + 1) % N) + (j % 2 == 0) * (i == (j - 1) % N))
             for j in range(N)] for i in range(N)]
