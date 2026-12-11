"""Enumerated bodies, so that every pair of a kind's pieces meets under each operation: quotients, nested quotients,
negated products, products led by -1, powers, `and`, brackets on tuples, nested tuples, families. `a op b` runs over
all pairs of a kind's pieces, and `a op (b op c)` and `(a op b) * (c - d)` are sampled, on a comprehension whose axes
the kind names:

    flat   i, j : Range N                       tuple  i, j : Range 2 * Range N       fam   sum or dsum a : Range 2
    nest   i, j : (Range 2 * Range 2) * Range N asym   i : Range 2 * Range N, j : Range N

    python -m generators.enumerated --kind flat --count 600 [--builds dev,release] [--sound]
"""
from __future__ import annotations

import itertools
import random
import sys

from generators import harness

FLAT = ['i', 'j', '2', 'N', 'i * j', '(i - j)', '[i < j]', '[i == j]', 'i / 2', 'i / (j + 1)', '1 / (i + j + 1)',
        '(i / 2) / (j + 1)', '(i / (j + 1)) / (i + 1)', '-(i * j)', '-(2 * i * j)', '-(-(i * j))', '(i - j)^2',
        '(1 - 2 * i)^2', '[i <= j and j < N]', '[i < N and j < N]', '(-1) * 2 * i', '(-1) * i * j',
        '(-1) * (i + j)', 'exp(i / N)', '[i < N]', '(-1) * (-1) * j', '-(i / (j + 1))', '(i * j) / N', '(1 - i) / 2',
        '2 * (1 / (j + 1))', '(-1)^i', '0 * i']
TUPLE = ['i.1', 'j.2', '[i == j]', '[j == (i.1, j.2)]', '[i == (j.1, i.2)]', 'i.1 * j.2', '[i.1 == j.1]',
         '(i.1 + j.2)', '[(i.1, i.2) == (j.1, j.2)]', '[i.2 < j.2]', '-[i == j]', '2 * [i == (j.1, j.2)]',
         '[i == j and i.1 == 0]', '(-1) * [i == j]', '[i.2 == j.2] / 2', '-(i.1 * j.2)', '(i.2 - j.2)']
NEST = ['i.1.1', 'j.2', '[i == j]', '[i.1 == j.1]', '[i.1 == j.1 and i.2 < j.2]', '-[i.1 == j.1]',
        '[i.1 == j.1] / (i.2 + 1)', '(i.1.2 - j.1.1)', '1 / ([i.1 == j.1] + 1)', '[i == j] * 1', '-(i.2 / (j.2 + 1))',
        '(i.2 - i.2 + 1)', '2^(i.1.1)']
ASYM = ['i.1', 'i.2', 'j', '[i.2 == j]', '[i == (1, j)]', '[i.2 == j and i.1 < 1]', '-(i.2 * j)', 'i.2 / (j + 1)',
        '(i.2 - j)', '[i.2 == j] * 1', '(-1) * [i.2 == j]', '(i.1 - i.1 + N)', '1 / (i.2 + j + 1)']
FAM = ['a', 'i', 'j', 'a * i', '[a == i]', '[i == j]', '(a - j)', '-(a * j)', '(-1) * 2 * a', 'i / (a + 1)',
       '[a < j and i < N]', '(a + i) * (a + j)', '(-1)^a', '[a <= i]']
PIECES = {'flat': FLAT, 'tuple': TUPLE, 'fam': FAM, 'nest': NEST, 'asym': ASYM}
OPS = ['+', '-', '*']
DECLARATIONS = {'flat': 'i, j : Range N', 'tuple': 'i, j : Range 2 * Range N',
                'nest': 'i, j : (Range 2 * Range 2) * Range N', 'asym': 'i : Range 2 * Range N, j : Range N',
                'fam': 'i, j : Range N'}


def add_arguments(parser) -> None:
    parser.add_argument('--kind', choices=sorted(PIECES), required=True)
    parser.add_argument('--count', type=int, required=True, help='the sample of three-piece bodies')


def programs(args) -> list[str]:
    pieces = PIECES[args.kind]
    rng = random.Random(f'enum30/{args.kind}')
    bodies = [f'{a} {o} {b}' for a, b in itertools.product(pieces, pieces) for o in OPS]
    bodies += [f'{rng.choice(pieces)} {rng.choice(OPS)} ({rng.choice(pieces)} {rng.choice(OPS)} {rng.choice(pieces)})'
               for _ in range(args.count)]
    bodies += [f'({rng.choice(pieces)} {rng.choice(OPS)} {rng.choice(pieces)}) * '
               f'({rng.choice(pieces)} - {rng.choice(pieces)})' for _ in range(args.count // 2)]
    declaration = DECLARATIONS[args.kind]
    if args.kind == 'fam':
        return [f"param N\n{rng.choice(['sum', 'dsum'])} a : Range 2. [| {body} | {declaration} |]\n" for body in bodies]
    return [f'param N\n[| {body} | {declaration} |]\n' for body in bodies]


def main(argv=None) -> int:
    return harness.main('enumerated', __doc__, argv, add_arguments, programs)


if __name__ == '__main__':
    sys.exit(main())
