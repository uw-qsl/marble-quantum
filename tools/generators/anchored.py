"""Random anchored-family programs: a Σ over a family index of sums of products of the Pauli
library's operators (Z, X, Y, Zbelow, gamma0, gamma1) at positions that are index maps (k, (k ± c) mod n, k + c,
k + (n − m)), with closed summands inside the family (c·I beside the words, as Σ_k (Z_k + c·I)) and products with
repeated or cancelling operators (Z·X·X, X·X, a position that meets another one at one size: k and k + (n − 3) at
n = 3), and pins that read the column twice ([i == j xor j xor 1<<p], rank one), each compiled at n = 3, 4, 5 and its
least-α circuit simulated against the front end's denotation, judged as simulated.py says ([i == j xor j xor 1<<p]
reaches the per-value loader, past the work budget by design, nothing folding j xor j).

    python -m generators.anchored --seed 1 --count 300 [--seconds S] [--dump FILE]   (from tools/)
    .venv/bin/python tools/run_generators.py --only anchored
"""
from __future__ import annotations

import argparse
import random
import sys

from generators import simulated

POINTS = (3, 4, 5)       # the register's widths n each program is compiled and simulated at (2^5 columns at most)
OPERATORS = ('Z', 'X', 'Y', 'Zbelow', 'gamma0', 'gamma1')
COEFFICIENTS = ('1', '-1', '1/2', '-2/3', '3', 'im', '-im / 2', '(1 + im) / 2')
IDENTITY = '[| [i == j] | i, j : Qubits n |]'


class Programs:
    """The sources, in an order that depends on the seed alone."""

    def __init__(self, seed: int):
        self.rng = random.Random(f'anchored/{seed}')

    def position(self, extent: str) -> str:
        if extent == 'n':  # every position a residue mod n
            return self.rng.choice(['k', '(k + 1) mod n', '(k + n - 1) mod n', '(k - 1) mod n', '(k + 2) mod n'])
        # k < 2 and n >= 3: inside the register, and k + (n - 3) meets k + 1 or k at n = 3, 4
        return self.rng.choice(['k', 'k + 1', 'k + (n - 3)', 'k + (n - 2)'])

    def meeting(self) -> str:
        """F(p) @ G(q) @ H(p) with p, q positions that coincide at one size (k and k + (n − 3) at n = 3; k + 1 and
        k + (n − 2) at n = 3), so that the operators multiply at one position only at the size where they meet."""
        p, q = self.rng.choice([('k', 'k + (n - 3)'), ('k + 1', 'k + (n - 2)'), ('k + (n - 3)', 'k')])
        f, g, h = (self.rng.choice(OPERATORS[:3]) for _ in range(3))
        return f'({self.rng.choice(COEFFICIENTS)}) * {f}({p}) @ {g}({q}) @ {h}({p})'

    def term(self, extent: str) -> str:
        if extent == '2' and self.rng.random() < 0.35:
            return self.meeting()
        factors: list[str] = []
        positions: list[str] = []  # the positions read so far, for a factor that reuses one
        for _ in range(self.rng.randint(1, 4)):
            r = self.rng.random()
            if r < 0.05:  # a pin that reads the column twice: j xor j is 0, so a rank-one term
                factors.append(f'[| [i == j xor j xor (1 << ({self.position(extent)}))] | i, j : Qubits n |]')
            elif factors and r < 0.15:
                factors.append(self.rng.choice(factors))  # the same factor again: X·X, a cancelling pair
            elif positions and r < 0.3:  # another operator at a position already read: Z·X·X
                factors.append(f'{self.rng.choice(OPERATORS)}({self.rng.choice(positions)})')
            else:
                positions.append(self.position(extent))
                factors.append(f'{self.rng.choice(OPERATORS)}({positions[-1]})')
        return f'({self.rng.choice(COEFFICIENTS)}) * ' + ' @ '.join(factors)

    def body(self, extent: str) -> str:
        terms = [self.term(extent) for _ in range(self.rng.randint(1, 3))]
        if self.rng.random() < 0.4:  # a closed summand inside the family
            terms.insert(self.rng.randrange(len(terms) + 1), f'({self.rng.choice(COEFFICIENTS)}) * {IDENTITY}')
        return ' + '.join(terms)

    def program(self) -> str:
        families = []
        for _ in range(1 if self.rng.random() < 0.7 else 2):
            extent = self.rng.choice(['n', '2'])
            families.append(f'(sum k : Range {extent}. {self.body(extent)})')
        return 'param n >= 3\nuse pauli(Qubits n)\n' + ' + '.join(families) + '\n'

    def sources(self, count: int):
        for _ in range(count):
            yield self.program()


def judge(src: str) -> tuple[str, str]:
    """(the outcome, its detail) of one program at every point (simulated.py's judge)."""
    return simulated.judge(src, [{'n': n} for n in POINTS])


add_arguments = simulated.add_arguments


def programs(args: argparse.Namespace) -> list[str]:
    return list(Programs(args.seed).sources(args.count))


def main(argv=None) -> int:
    return simulated.main('anchored', __doc__, argv, programs, judge)


if __name__ == '__main__':
    sys.exit(main())
