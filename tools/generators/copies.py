"""Random programs for pinned-sum collapse with pins on both sides: factors reading i, j, t (its components over two
axes), a family's index, inner binders (prod) and brackets. Every normal form is compared with its program at N = 1..3
and checked by verify-normal and the pieces, per build (--sound is always on); with two builds, also whether the
first's normal form has more operations than the second's.

    python -m generators.copies --seed 2 --count 500 [--builds dev,release]
"""
from __future__ import annotations

import random
import sys
from collections.abc import Iterator

from generators import harness


class Programs:
    def __init__(self, seed: int):
        self.rng = random.Random(f'copyfuzz/{seed}')

    def idx(self, vs, d):
        rng = self.rng
        if d <= 0 or rng.random() < 0.3:
            return rng.choice(vs)
        a, b = self.idx(vs, d - 1), self.idx(vs, d - 1)
        return rng.choice([f'({a} + {b})', f'({a} - {b} + N)', f'(({a} + {b}) mod N)', f'({a} * {b})',
                           f'(prod k : Range 2. ({a} + k))', f'({a} + 1)'])

    def factor(self, vs):
        a, b = self.idx(vs, 2), self.idx(vs, 2)
        return self.rng.choice([f'[{a} < {b}]', f'[{a} == {b} mod N]', f'({a} + 1)', f'[{a} <= {b}] * ({b} + 2)',
                                f'exp({a} / N)', f'(sum k : Range N. [k < {a}] * ({b} + k))', f'[{a} != {b}]'])

    def program(self) -> str:
        rng = self.rng
        two = rng.random() < 0.35
        fam = rng.random() < 0.3
        if two:
            vs = ['i.1', 'i.2', 'j.1', 'j.2', 't.1', 't.2', '1'] + (['a'] if fam else [])
            typ, tshape = 'Range 2 * Range N', 'Range 2 * Range N'
            pins = rng.choice([['[i == t]', '[t == j]'], ['[t == j]', '[i == t]'],
                               ['[i.1 == t.1]', '[i.2 == t.2]', '[t == j]'],
                               ['[i == t]', '[t.1 == j.1]', '[t.2 == j.2]'], ['[i == t]', '[j == t]', '[t.1 == j.1]']])
        else:
            vs = ['i', 'j', 't', '1'] + (['a'] if fam else [])
            typ, tshape = 'Range N', 'Range N'
            pins = rng.choice([['[i == t]', '[t == j]'], ['[t == j]', '[i == t]'], ['[j == t]', '[t == i]'],
                               ['[i == t]', '[t == j]', '[i == t]']])
        factors = [self.factor(vs) for _ in range(rng.randint(1, 3))]
        parts = pins + factors
        rng.shuffle(parts)
        comp = f"[| sum t : {tshape}. {' * '.join(parts)} | i, j : {typ} |]"
        if fam:
            return f'param N >= 1\n{rng.choice(["dsum", "sum"])} a : Range 2. {comp}\n'
        return f'param N >= 1\n{comp}\n'


def add_arguments(parser) -> None:
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)


def programs(args) -> Iterator[str]:
    generator = Programs(args.seed)
    return (generator.program() for _ in range(args.count))


def compare_sizes(session: harness.Session, outputs: dict, src: str) -> None:
    """The first build's normal form against the second's, in operations (the dev build's order is the strategy's)."""
    if len(session.builds) != 2 or len(outputs) != 2:
        return
    first, second = (outputs[build.label].count(' = marble.') for build in session.builds)
    key = 'larger' if first > second else 'smaller' if first < second else 'same'
    session.note(None, key, f'{second}->{first} {src.splitlines()[-1]}' if first > second else '')


def main(argv=None) -> int:
    return harness.main('copies', __doc__, argv, add_arguments, programs, forced_sound=True, after=compare_sizes)


if __name__ == '__main__':
    sys.exit(main())
