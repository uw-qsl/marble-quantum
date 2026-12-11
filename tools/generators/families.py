"""Random family programs for the normalizer: ⊕ and Σ over one or two axes around ⊗s and @s of comprehensions on
Range 2 * Range 2 * Range N, identities in every form (one comprehension over several axes, a ⊗ of one-axis ones, nested
⊗s), pins on several axes, weights reading the family's index. Reports refusals by rule; with --sound the denotation at
N = 1, 2, 3, verify-normal and the pieces, and idempotence (the normal form normalized again is itself).

    python -m generators.families --seed 3 --count 400 [--builds dev,release] [--sound]
"""
from __future__ import annotations

import random
import sys
from collections.abc import Iterator

from generators import harness


def comp(body: str, typ: str) -> str:
    return f'[| {body} | i, j : {typ} |]'


def neighbor_program(extents, boundary, distance, form):
    """Shifts on one to three axes, including coincident neighbours and shifts back to the same site.

    The table form keeps the direction register wider than a degenerate destination; expanded shifts alone
    cannot exercise the lookup's scratch lifetime. Extents may share N for the random normalizer generator,
    or have distinct parameters for the compiler's Cartesian size sweep.
    """
    dimensions = len(extents)
    shape = ' * '.join(f'Range {extent}' for extent in extents)
    header = 'param ' + ', '.join(dict.fromkeys(extents)) + '\n'

    def component(name, axis):
        return name if dimensions == 1 else f'{name}.{axis + 1}'

    def tuple_text(parts):
        return parts[0] if len(parts) == 1 else '(' + ', '.join(parts) + ')'

    def shifted(base, offset, extent):
        image = f'({base} + {offset})'
        return f'({image} mod {extent})' if boundary == 'periodic' else image

    images = []
    for axis, extent in enumerate(extents):
        for sign in (1, -1):
            parts = [component('j', other) for other in range(dimensions)]
            parts[axis] = shifted(parts[axis], sign * distance, extent)
            images.append(tuple_text(parts))
    if form in ('plus', 'minus'):
        body = f'[i == {images[form == "minus"]}]'
    elif form == 'expanded':
        body = f'{2 * dimensions} * [i == j] - (' + ' + '.join(f'[i == {image}]' for image in images) + ')'
    else:
        for axis in range(dimensions):
            values = [str(sign * distance if other == axis else 0)
                      for other in range(dimensions) for sign in (1, -1)]
            header += f'table d{axis} : Range {2 * dimensions} -> Index = (' + ', '.join(values) + ')\n'
        parts = []
        for axis, extent in enumerate(extents):
            base = component('j', axis) if form == 'lookup' else f'j.{axis + 1}'
            index = 'direction' if form == 'lookup' else f'j.{dimensions + 1}'
            parts.append(shifted(base, f'd{axis}[{index}]', extent))
        body = f'[i == {tuple_text(parts)}]'
        if form == 'lookup':
            body = f'{2 * dimensions} * [i == j] - (sum direction : Range {2 * dimensions}. {body})'
        else:
            return header + f'[| {body} | i : {shape}, j : {shape} * Range {2 * dimensions} |]\n'
    return header + f'[| {body} | i, j : {shape} |]\n'


class Programs:
    def __init__(self, seed: int):
        self.rng = random.Random(f'gen32/{seed}')

    def terms(self, two):
        return ['a.1', 'a.2'] if two else ['a']

    def r2(self, two):
        a = self.rng.choice(self.terms(two))
        return comp(self.rng.choice(['[i == j]', '[i == j]', '[i != j]', f'(i + {a})', f'[{a} == i]',
                                     f'[i == j] * ({a} + 1)', f'[j == {a}]', '1']), 'Range 2')

    def rn(self, two):
        a = self.rng.choice(self.terms(two))
        return comp(self.rng.choice(['[i == j]', '[i == j]', f'(j + {a})', '[i <= j]', f'[i == j] * (i + {a})', '1',
                                     f'[i + {a} < j + 1]']), 'Range N')

    def r22(self, two):
        a = self.rng.choice(self.terms(two))
        return comp(self.rng.choice(['[(i.1, i.2) == (j.1, j.2)]', '[i == j]', '[i.1 == j.1] * [i.2 != j.2]',
                                     f'[i == j] * ({a} + i.1)', f'[i.1 == {a}]', '[(i.1, i.2) != (j.1, j.2)]',
                                     '[i.2 == j.1] * [i.1 == j.2]']), 'Range 2 * Range 2')

    def r2n(self, two):
        a = self.rng.choice(self.terms(two))
        return comp(self.rng.choice(['[i == j]', '[(i.1, i.2) == (j.1, j.2)]', f'(j.2 + {a}) * [i.1 != j.1]',
                                     f'[i.1 == j.1] * (i.2 + {a})', '[i.2 <= j.2] * [i.1 == j.1]',
                                     f'[i == j] * ({a} + 1)', f'[i.1 == {a}] * [i.2 == j.2]']), 'Range 2 * Range N')

    def three(self, two, d):
        rng = self.rng
        a = rng.choice(self.terms(two))
        draw = rng.random()
        if d <= 0 or draw < 0.3:
            k = rng.random()
            if k < 0.3:
                return comp(rng.choice(['[(i.1, i.2) != (j.1, j.2)]', '[i.1 == j.1]', '[i == j]',
                                        '[(i.1, i.2) == (j.1, j.2)]', f'(j.3 + {a}) * [(i.1, i.2) != (j.1, j.2)]',
                                        f'[i == j] * (i.3 + {a})', f'[(i.1, i.2, i.3) == (j.1, j.2, j.3)] * ({a} + 1)',
                                        f'[i.1 == {a}] * [i.2 == j.2] * [i.3 <= j.3]', '(i.1 + j.3) * [i.2 == j.2]']),
                            'Range 2 * Range 2 * Range N')
            if k < 0.55:
                return f'({self.r2(two)} kron {self.r2n(two)})'
            if k < 0.8:
                return f'({self.r22(two)} kron {self.rn(two)})'
            return f'({self.r2(two)} kron ({self.r2(two)} kron {self.rn(two)}))'
        op = rng.choice(['@', '@', '+', 'kron2'])
        if op == 'kron2':
            return f'({self.r2(two)} kron ({self.r2(two)} kron {self.rn(two)}))'
        return f'({self.three(two, d - 1)} {op} {self.three(two, d - 1)})'

    def program(self) -> str:
        rng = self.rng
        if rng.randrange(5) == 0:
            return neighbor_program(('N',) * rng.choice((1, 2, 3)), rng.choice(('periodic', 'open')),
                                    rng.choice((1, 2, 3)), rng.choice(('plus', 'minus', 'expanded', 'lookup', 'gather')))
        two = rng.random() < 0.4
        family = rng.choice(['dsum', 'dsum', 'sum'])
        shape = 'Range 2 * Range 2' if two else 'Range 2'
        return f'param N\n{family} a : {shape}. {self.three(two, 2)}\n'


def add_arguments(parser) -> None:
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)


def programs(args) -> Iterator[str]:
    generator = Programs(args.seed)
    return (generator.program() for _ in range(args.count))


def main(argv=None) -> int:
    return harness.main('families', __doc__, argv, add_arguments, programs, points=(1, 2, 3), idempotent=True)


if __name__ == '__main__':
    sys.exit(main())
