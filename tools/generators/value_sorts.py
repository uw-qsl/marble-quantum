"""Bodies with Value-sorted subformulas (literals 0.5 and 2.0, scalar tables) inside powers whose exponent may be
negative, and cancellations naming unread axes and family indices. The normal form's denotation
at N = 1..3 is compared with the program's (--sound is always on); a refusal is a finding.

    python -m generators.value_sorts --seed 2 --count 400 [--builds release]
"""
from __future__ import annotations

import random
import sys
from collections.abc import Iterator

from generators import harness

RUN_SECONDS = 30.0  # as in powers.py


class Programs:
    def __init__(self, seed: int):
        self.rng = random.Random(f'sortfuzz/{seed}')

    def idx(self, vs, d=2):
        rng = self.rng
        if d == 0 or rng.random() < 0.4:
            return rng.choice(vs + ['1', '2', 'N'])
        a, b = self.idx(vs, d - 1), self.idx(vs, d - 1)
        return rng.choice([f'({a} + {b})', f'({a} - {b})', f'({a} * {b})', f'({a} - {a} + {b})'])

    def val(self, vs, d=2):
        rng = self.rng
        if d == 0 or rng.random() < 0.3:
            return rng.choice(['0.5', '2.0', 'w[0]', 'w[1]', '1.5', self.idx(vs, 1)])
        a, b = self.val(vs, d - 1), self.val(vs, d - 1)
        x = rng.choice(vs)
        return rng.choice([f'({a} + {b})', f'({a} * {b})', f'({a} - {b})', f'({a} * ({x} - {x}) + {b})',
                           f'({b} + {x} - {x})', f'({a} * 0 + {b})', f'({a} / {b})'])

    def factor(self, vs):
        rng = self.rng
        r = rng.random()
        if r < 0.45:
            return f'{self.val(vs)}^({self.idx(vs, 1)} - {rng.choice(["1", "2", "N"])})'
        if r < 0.6:
            return f'[{self.idx(vs, 1)} <= {self.idx(vs, 1)}]'
        if r < 0.7:
            return '[i == j]'
        if r < 0.85:
            return self.val(vs)
        return f'exp({self.val(vs, 1)} * ({self.idx(vs, 1)}) / N)'

    def program(self) -> str:
        rng = self.rng
        fam = rng.random() < 0.5
        vs = ['i', 'j'] + (['a'] if fam else [])
        body = ' * '.join(self.factor(vs) for _ in range(rng.randint(1, 3)))
        comp = f'[| {body} | i, j : Range N |]'
        family = f'{rng.choice(["sum", "dsum"])} a : Range 2. {comp}' if fam else comp
        return f'param N >= 1\ntable w : Range 2 -> Value = (0.5, 3)\n{family}\n'


def add_arguments(parser) -> None:
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)


def programs(args) -> Iterator[str]:
    generator = Programs(args.seed)
    return (generator.program() for _ in range(args.count))


def main(argv=None) -> int:
    return harness.main('value_sorts', __doc__, argv, add_arguments, programs, forced_sound=True, verify=False,
                        seconds=RUN_SECONDS)


if __name__ == '__main__':
    sys.exit(main())
