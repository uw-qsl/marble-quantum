"""Random bodies, wider than mixed_shapes: families over the comprehension (sum or dsum a), dead
subterms, quotients, powers, negations, closed factors that multiply to 1 or 0, rows and columns of different sizes.
Reports refusals by rule, the cycle guard and invalid IR; with --sound, the normal form's denotation at N = 1..3.

    python -m generators.wide_bodies --seed 31 --count 1600 [--builds dev,release] [--sound]
"""
from __future__ import annotations

import random
import sys
from collections.abc import Iterator

from generators import harness


class Bodies:
    def __init__(self, seed: int):
        self.rng = random.Random(f'bodyfuzz2/{seed}')
        self.fam = False

    def var(self):
        return self.rng.choice(['i', 'j', 'i', 'j'] + (['a', 'a'] if self.fam else []))

    def idx(self, d):
        rng = self.rng
        r = rng.random()
        if d <= 0 or r < 0.3:
            return rng.choice([self.var(), self.var(), '1', '2', 'N'])
        if r < 0.4:
            v = self.var()
            return f'({self.idx(d - 1)} + {v} - {v})'
        op = rng.choice(['+', '-', '*', '+', '-'])
        return f'({self.idx(d - 1)} {op} {self.idx(d - 1)})'

    def closed(self):
        return self.rng.choice(['(-1) * (-1)', '[i < N]', '(N - N)', '0', '[1 < 2]', '(2 * N) / N', '(-1)',
                                '[N == N + i - i]'])

    def scalar(self, d):
        rng = self.rng
        r = rng.random()
        if d <= 0 or r < 0.12:
            return self.idx(1)
        if r < 0.22:
            return f'-({self.scalar(d - 1)})'
        if r < 0.4:
            return f'({self.scalar(d - 1)}) * ({self.scalar(d - 1)})'
        if r < 0.52:
            return f'({self.scalar(d - 1)}) + ({self.scalar(d - 1)})'
        if r < 0.58:
            return f'({self.scalar(d - 1)}) - ({self.scalar(d - 1)})'
        if r < 0.66:
            return f'[{self.idx(1)} {rng.choice(["<", "<=", "=="])} {self.idx(1)}]'
        if r < 0.71:
            return f'exp(({self.idx(1)}) / N)'
        if r < 0.75:
            return f'(-1)^({self.idx(1)})'
        if r < 0.8:
            return f'({self.scalar(d - 1)})^{rng.choice([2, 3])}'
        if r < 0.85:
            return f'({self.scalar(d - 1)}) / {rng.choice(["N", "2", "(N + 1)"])}'
        if r < 0.9:
            return f'({self.closed()}) * ({self.scalar(d - 1)})'
        comparison = rng.choice(['<', '=='])  # drawn in the order the text reads
        bound = self.var()
        inner = self.scalar(d - 1).replace('i', 'k') if rng.random() < 0.5 else self.scalar(d - 1)
        return f'(sum k : Range N. [k {comparison} {bound}] * ({inner}))'

    def program(self) -> str:
        rng = self.rng
        self.fam = rng.random() < 0.4
        body = self.scalar(rng.randint(1, 3))
        rows, cols = rng.choice([('Range N', 'Range N'), ('Range N', 'Range N'), ('Range (N + 1)', 'Range N')])
        comp = f'[| {body} | i : {rows}, j : {cols} |]'
        if self.fam:
            return f'param N\n{rng.choice(["sum", "dsum", "sum"])} a : Range 2. {comp}\n'
        return f'param N\n{comp}\n'


def add_arguments(parser) -> None:
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)


def programs(args) -> Iterator[str]:
    bodies = Bodies(args.seed)
    return (bodies.program() for _ in range(args.count))


def main(argv=None) -> int:
    return harness.main('wide_bodies', __doc__, argv, add_arguments, programs, verify=False)


if __name__ == '__main__':
    sys.exit(main())
