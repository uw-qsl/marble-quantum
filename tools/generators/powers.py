"""Exps and powers for the exponential split: exponents of one-sided, closed and mixed summands grouped every way the
split groups them (a closed group, a one-sided group under a base of the other side, mixed groups each with a
one-sided summand, tuple axes), parts that index-map extraction writes as k + lo (2 * (j + 1), N * j + N), a split
factor inside another factor, scalar bases whose canonical forms are index-sorted (2.0 * N, closed brackets), and
negative exponents. Reports refusals by rule; with --sound the normal form's denotation at N = 1..3 and verify-normal
and the pieces.

    python -m generators.powers --seed 1 --count 600 [--builds dev,release] [--sound]
"""
from __future__ import annotations

import random
import sys
from collections.abc import Iterator

from generators import harness

SETTINGS = {
    'flat': ('i, j : Range N', ['i'], ['j']),
    'tuple': ('i : Range N * Range 2, j : Range N * Range 2', ['i.1', 'i.2'], ['j.1', 'j.2']),
    'asym': ('i : Range N * Range 2, j : Range N', ['i.1', 'i.2'], ['j']),
}
RUN_SECONDS = 30.0  # these programs are the slowest of the suite


class Programs:
    def __init__(self, seed: int):
        self.rng = random.Random(f'powfuzz/{seed}')

    def side(self, vs):
        v = self.rng.choice(vs)
        return self.rng.choice([v, v, f'2 * ({v} + 1)', f'N * {v} + N', f'({v} + 1)', f'{v} * {v}', f'2 * {v}'])

    def summand(self, rows, cols):
        rng = self.rng
        r = rng.random()
        if r < 0.3:
            return self.side(rows)
        if r < 0.5:
            return self.side(cols)
        if r < 0.75:
            return f'{rng.choice(rows)} * {rng.choice(cols)}'
        return rng.choice(['1', '2', 'N', '(N - 1)', '[i == i]'])

    def exponent(self, rows, cols):
        return ' + '.join(self.summand(rows, cols) for _ in range(self.rng.randint(1, 4)))

    def base(self, rows, cols):
        rng = self.rng
        return rng.choice(['(-1)', '2', '2.0', '0.5', f'({rng.choice(cols)} + 1)', f'({rng.choice(rows)} + 1)',
                           f'({rng.choice(cols)} - {rng.choice(cols)} + 2.0 * N)',
                           f'({rng.choice(rows)} + [{rng.choice(cols)} < N])',
                           f'({rng.choice(rows)} + {rng.choice(cols)} + 1)'])

    def factor(self, rows, cols):
        rng = self.rng
        r = rng.random()
        e = self.exponent(rows, cols)
        if r < 0.3:
            return f'exp(({e}) / N)'
        if r < 0.4:
            return f'phase({e}, N)'
        b = self.base(rows, cols)
        negative = rng.random() < 0.3 and b not in ('(-1)',)
        return f'{b}^({e}{" - N" if negative else ""})'

    def program(self) -> str:
        rng = self.rng
        declaration, rows, cols = SETTINGS[rng.choice(list(SETTINGS))]
        factors = [self.factor(rows, cols) for _ in range(rng.randint(1, 2))]
        if rng.random() < 0.15:  # a split factor inside a bracket too
            written = factors[0]
            inside = '^' in written and 'phase' not in written and '.0' not in written and '0.5' not in written
            factors.append(f'[{written} < N]' if inside else '1')
        if rng.random() < 0.25:
            factors.append(rng.choice(['(1.5 + 0.5)', '[i == j]', f'[{rng.choice(rows)} <= {rng.choice(cols)}]']))
        return f'param N >= 1\n[| {" * ".join(factors)} | {declaration} |]\n'


def add_arguments(parser) -> None:
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)


def programs(args) -> Iterator[str]:
    generator = Programs(args.seed)
    return (generator.program() for _ in range(args.count))


def main(argv=None) -> int:
    return harness.main('powers', __doc__, argv, add_arguments, programs, seconds=RUN_SECONDS,
                        text_limit=harness.TEXT_LIMIT)


if __name__ == '__main__':
    sys.exit(main())
