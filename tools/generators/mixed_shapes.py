"""Random bodies over products of types: tuples, nested tuples, mixed shapes, quotients, `and`, powers,
families, cancellations, factors written 1, closed factors that name an axis. Each program is a comprehension (or a sum
or dsum of one) over a setting drawn from flat, tuple, nested and asymmetric axes.

    python -m generators.mixed_shapes --seed 1 --count 1500 [--builds dev,release] [--sound]
"""
from __future__ import annotations

import random
import sys
from collections.abc import Iterator

from generators import harness

SETTINGS = {
    'flat': ('i, j : Range N', ['i', 'j'], ['[i == j]', '[i < j]', '[i <= j]']),
    'tuple': ('i, j : Range 2 * Range N', ['i.1', 'i.2', 'j.1', 'j.2'],
              ['[i == j]', '[i.2 < j.2]', '[i.1 == j.1]', '[(i.1, j.2) == j]', '[i == (j.1, i.2)]']),
    'nested': ('i, j : (Range 2 * Range 2) * Range N', ['i.1.1', 'i.1.2', 'i.2', 'j.1.1', 'j.2'],
               ['[i == j]', '[i.1 == j.1]', '[i.2 < j.2]', '[i.1.2 == j.1.2]']),
    'asym': ('i : Range 2 * Range N, j : Range N', ['i.1', 'i.2', 'j'], ['[i.2 == j]', '[i.1 < j]', '[i == (1, j)]']),
}


class Bodies:
    def __init__(self, seed: int):
        self.rng = random.Random(f'gen31/{seed}')

    def leaf(self, xs, fam):
        return self.rng.choice(xs + ['2', 'N', '1'] + (['a'] if fam else []))

    def idx(self, xs, fam, d):
        draw = self.rng.random()  # drawn at every depth, so the sequence is fixed
        if d <= 0 or draw < 0.35:
            return self.leaf(xs, fam)
        a, b = self.idx(xs, fam, d - 1), self.idx(xs, fam, d - 1)
        return self.rng.choice([f'({a} + {b})', f'({a} - {b})', f'{a} * {b}', f'({a} - {a})', f'({a} + 1 - 1)'])

    def body(self, xs, brackets, fam, d):
        rng = self.rng
        draw = rng.random()
        if d <= 0 or draw < 0.2:
            return rng.choice([self.idx(xs, fam, 1), rng.choice(brackets), '1', '2', '(-1)', 'N',
                               f'[{self.idx(xs, fam, 1)} < N]'])
        a, b = self.body(xs, brackets, fam, d - 1), self.body(xs, brackets, fam, d - 1)
        c = rng.choice(brackets)
        i1 = lambda: self.idx(xs, fam, 1)  # noqa: E731
        forms = [f'{a} * {b}', f'({a} + {b})', f'({a} - {b})', f'-({a})', f'{a} / ({i1()} + 1)',
                 f'({a}) / 2', f'1 / ({i1()} + 1)', f'{a} * 1', f'1 * {a}', f'(-1) * {a}',
                 f'[{c[1:-1]} and {rng.choice(brackets)[1:-1]}]', f'({a})^2', f'{c} * {a}', f'-({a} * {b})',
                 f'({a} - {a})', f'({a} + {b} - {b})', f'{a} * ({b} / ({b} + 1))', f'(1 - 1 + {a})',
                 f'exp({i1()} / N) * {a}', f'(-1)^({i1()}) * {a}', f'({i1()} - {i1()} + N) * {a}']
        return rng.choice(forms)

    def program(self) -> str:
        rng = self.rng
        declaration, xs, brackets = SETTINGS[rng.choice(list(SETTINGS))]
        fam = rng.random() < 0.25
        body = self.body(xs, brackets, fam, 3)
        if fam:
            if 'a' not in body:
                body = f'[a < 2] * {body}'
            return f'param N\n{rng.choice(["sum", "dsum"])} a : Range 2. [| {body} | {declaration} |]\n'
        return f'param N\n[| {body} | {declaration} |]\n'


def add_arguments(parser) -> None:
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)


def programs(args) -> Iterator[str]:
    bodies = Bodies(args.seed)
    return (bodies.program() for _ in range(args.count))


def main(argv=None) -> int:
    return harness.main('mixed_shapes', __doc__, argv, add_arguments, programs, text_limit=harness.TEXT_LIMIT)


if __name__ == '__main__':
    sys.exit(main())
