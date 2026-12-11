"""Random compositions of rectangular comprehensions, which test that a circuit keeps no more qubits than its lemma
counts: sums, products, scales, scales by a family's index under a sum or a direct sum, and a ⊗ of small dense pieces
over Range extents and over sides with no axes (Unit, alone or beside an axis),
the products' middles narrower than both ends, between them, or wider than both (a middle register drawn from the
clean qubits, the narrow rows, a factor's own registers past what it is given), each compiled with lowering and
every frontier circuit simulated against the front end's denotation (frontier_soundness.py). Lowering checks each
part's kept qubits against its lemma (Lower.cpp), so a miscount is an ERROR naming the part.

    python -m generators.compositions --seed 1 --count 300 [--seconds S] [--dump FILE]   (from tools/)
    .venv/bin/python tools/run_generators.py --only compositions
"""
from __future__ import annotations

import argparse
import itertools
import random
import re
import sys

from generators import simulated

EXTENTS = (2, 3, 4, 6, 8, 16)  # the pieces' Range sides: widths 1 to 4, powers of 2 and not
# The pieces' sides: the Range extents, Unit (no axes: a row or a column vector, a single number, a product through a
# middle of one value) and Unit beside an axis (one axis inside a product). A value built over a side's axes meets
# zero axes, and a tuple with Unit, there.
SIDES = tuple(f'Range {m}' for m in EXTENTS) + ('Unit', 'Unit * Range 2')
# How an entry reads a side's variable {v}, where not as itself: Unit has no axis to read, so the entry reads 0 in
# its place; Unit beside an axis reads that axis.
READS = {'Unit': '0', 'Unit * Range 2': '{v}.2'}
ENTRIES = ('[i == j]', '[i <= j]', '((i + 2 * j) mod 3) - 1', '(i + j + 1) mod 4', '1', '[j == 0] * (i + 1)',
           '((i * j + 1) mod 5) - 2', '[i == j] * (i + 1)', '[i + j == 3]')
COEFFICIENTS = ('2', '-1', '1/2', '-3/4', 'im')
WEIGHTS = ('{k}', '({k} + 1)', '(-1)^{k}')  # scales that read a family's index {k}, over Range 2
DEPTH = 3  # the nesting of sums, products and scales


# Shared blocks need repeated factors and distinct residuals; independent random expressions almost never make
# that shape. These cases also include whole-register pieces, which have no residual, and phase-only blocks,
# which have no positive-cost piece. One slot cannot have a piece beside a nonempty residual.
SHARED_KINDS = ('no_piece', 'no_residual', 'unique_piece', 'positive_residual', 'whole_pieces')


def coordinate_of(slots: int) -> str:
    """The first coordinate of an index over `slots` factors."""
    return 'a' if slots == 1 else 'a.1'


def shared_blocks(levels: int, slots: int, dimension: int | str, kind: str, scale: str, reverse: bool = False,
                  bounded: bool = False) -> str:
    """Three blocks with a repeated piece, varying which actual factors contribute their alpha. `dimension` is a
    number, or a formula of sizes the caller declares before this text; `bounded` keeps every factor's norm a number
    whatever the dimension (A and W read their coordinate mod 2)."""
    weight = '(a mod 2)' if bounded else 'a'
    first_weight = f'({coordinate_of(slots)} mod 2)' if bounded else coordinate_of(slots)
    shape = ' * '.join(['D'] * slots)
    equal = 'a == 0' if slots == 1 else f'a.1 == a.{slots}'
    source = f'''type D = Range ({dimension})
def E(r, s) = [| [p == r and q == s] | p, q : Range {levels} |]
def A = [| [a == b] * (1 + {weight}) | a, b : D |]
def P = [| [a == b] | a, b : D |]
def Z = [| [a == b] * (-1)^a | a, b : D |]
def H = [| [a == b] * ({scale}) * (-1)^a | a, b : D |]
def Q = [| [a == b] * (1 + [a == 0]) | a, b : D |]
def C = [| [a == b] * (1 + [{equal}]) | a, b : {shape} |]
def W = [| [a == b] * (1 + {first_weight}) | a, b : {shape} |]
'''
    first = ['A'] + ['P'] * (slots - 1)
    second = ['A', 'Z' if kind in ('no_piece', 'positive_residual') else 'H'] + ['P'] * (slots - 2)
    second = second[:slots]
    third = ['H'] + ['Z'] * (slots - 1)
    if kind == 'no_residual':
        third = ['C']
    elif kind == 'unique_piece':
        third = ['Q'] + ['P'] * (slots - 1)
    elif kind == 'positive_residual' and slots > 1:
        first[1] = 'A'  # the same class serves as a piece and as a positive-cost residual
    elif kind == 'whole_pieces':
        first, second, third = ['W'], ['W'], ['C']
    factors = [first, second, third]
    positions = [(0, 0), (0, 1), (levels - 1, levels - 1)]
    terms = [f'E({r}, {c}) kron ' + ' kron '.join(reversed(fs) if reverse else fs)
             for (r, c), fs in zip(positions, factors)]
    return source + '\n+ '.join(reversed(terms) if reverse else terms) + '\n'


def shared_cases():
    """A small exhaustive shape family, plus the larger slots that expose both missing-part collisions."""
    for levels, slots, kind, scale in itertools.product((2, 3), (1, 2, 3), SHARED_KINDS, ('1/2', '1', '2')):
        if slots == 1 and (kind == 'positive_residual' or scale != '1'):
            continue  # these would repeat the one-slot neighbours
        yield levels, slots, 2, kind, scale, False
    for kind, scale, reverse in itertools.product(SHARED_KINDS, ('1/2', '1', '2'), (False, True)):
        yield 2, 2, 4, kind, scale, reverse


class Programs:
    """The sources, in an order that depends on the seed alone."""

    def __init__(self, seed: int):
        self.rng = random.Random(f'compositions/{seed}')

    def leaf(self, rows: str, cols: str) -> str:
        entry = self.rng.choice(ENTRIES)
        for var, side in (('i', rows), ('j', cols)):
            entry = re.sub(rf'\b{var}\b', READS.get(side, '{v}').format(v=var), entry)
        return f'[| {entry} | i : {rows}, j : {cols} |]'

    def weight(self, depth: int) -> tuple[str, str]:
        """(a family's index, named for its depth so that nested families do not shadow it; a scale that reads it)"""
        index = f'k{depth}'
        return index, self.rng.choice(WEIGHTS).format(k=index)

    def expr(self, rows: str, cols: str, depth: int) -> str:
        r = self.rng.random()
        if depth <= 0 or r < 0.25:
            return self.leaf(rows, cols)
        if r < 0.55:  # a product: its middle any side, narrower than both ends, between them or wider than both
            mid = self.rng.choice(SIDES)
            return f'({self.expr(rows, mid, depth - 1)} @ {self.expr(mid, cols, depth - 1)})'
        if r < 0.8:
            return f'({self.expr(rows, cols, depth - 1)} + {self.expr(rows, cols, depth - 1)})'
        if r < 0.9:  # bracketed: @ binds first
            return f'(({self.rng.choice(COEFFICIENTS)}) * {self.expr(rows, cols, depth - 1)})'
        index, weight = self.weight(depth)
        return f'(sum {index} : Range 2. {weight} * {self.expr(rows, cols, depth - 1)})'

    def program(self) -> str:
        sides = [self.rng.choice(SIDES) for _ in range(2)]
        body = self.expr(sides[0], sides[1], DEPTH)
        r = self.rng.random()
        if r < 0.2:  # a ⊗ of two compositions: its parts' registers side by side
            other = [self.rng.choice(SIDES[:3] + ('Unit',)) for _ in range(2)]
            body = f'{body} kron {self.expr(other[0], other[1], DEPTH - 1)}'
        elif r < 0.3:  # a direct sum, whose index is a register of its own beside the body's
            index, weight = self.weight(DEPTH + 1)
            body = f'dsum {index} : Range 2. {weight} * ({body})'
        return body + '\n'

    def sources(self, count: int):
        cases = list(shared_cases())
        self.rng.shuffle(cases)
        for i in range(count):
            if i % 2 == 0:
                yield shared_blocks(*cases[(i // 2) % len(cases)])
            else:
                yield self.program()


def judge(src: str) -> tuple[str, str]:
    """Every frontier member at the one size, including non-headline shared blocks."""
    import frontier_soundness as F
    try:
        prog = F.marble.check_source(src)
    except F.MarbleError as err:
        return 'front', err.code
    observed = F.check_at(prog, {}, {})
    if observed.findings:
        first = observed.findings[0]
        return ('ERROR' if first.kind == F.INTERNAL_ERROR else 'MISMATCH'), first.detail[:200]
    if observed.status in ('refused', 'declined'):
        return ('budget' if '[out of a resource:' in observed.message else 'REFUSED'), observed.message[:200]
    if observed.unchecked:
        return 'unsimulable', observed.unchecked[0].why[:200]
    return 'ok', f'{observed.compared} frontier members checked'


add_arguments = simulated.add_arguments


def programs(args: argparse.Namespace) -> list[str]:
    return list(Programs(args.seed).sources(args.count))


def main(argv=None) -> int:
    return simulated.main('compositions', __doc__, argv, programs, judge)


if __name__ == '__main__':
    sys.exit(main())
