"""The Python form of eval/programs/schwinger_hopping_links.mb (its header gives the source)."""
import itertools

import marble_quantum as marble


@marble.program
def schwinger_hopping_links(N: marble.Size, x: marble.Number):
    marble.require(N >= 2)
    M = 4 ** N

    def bit(e, r):
        return (e >> r) & 1

    def link(e, r):
        return (e // 4 ** r) % 4

    def up(e, r):
        return e - link(e, r) * 4 ** r + ((link(e, r) + 1) % 4) * 4 ** r

    def down(e, r):
        return e - link(e, r) * 4 ** r + ((link(e, r) + 3) % 4) * 4 ** r

    first = marble.Matrix([[sum(x * (i[0] == (j[0] ^ (3 << r)))
                                * ((bit(j[0], r) == 0 and bit(j[0], r + 1) == 1) * (i[1] == up(j[1], r))
                                   + (bit(j[0], r) == 1 and bit(j[0], r + 1) == 0) * (i[1] == down(j[1], r)))
                                for r in range(N - 1))
                            for j in itertools.product(range(2 ** N), range(M))]
                           for i in itertools.product(range(2 ** N), range(M))])
    closing = marble.Matrix([[x * (i[0] == (j[0] ^ (1 + (1 << (N - 1)))))
                              * ((bit(j[0], N - 1) == 0 and bit(j[0], 0) == 1) * (i[1] == (j[1] + 4 ** (N - 1)) % M)
                                 + (bit(j[0], N - 1) == 1 and bit(j[0], 0) == 0) * (i[1] == (j[1] + 3 * 4 ** (N - 1)) % M))
                             for j in itertools.product(range(2 ** N), range(M))]
                            for i in itertools.product(range(2 ** N), range(M))])
    return first + closing
