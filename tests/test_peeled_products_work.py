"""A product of k factors that the rules take apart one factor at a time holds formulas that grow with the e-graph, not
with k times it (what the compiler writes or represents is linear in the k written in the program).

The class: an entry that is one product of k factors of one coordinate, each a part a rule splits off alone, beside a
bracket that keeps the entry a matrix of its own. Diagonal factors peels one weight off a diagonal, scale split one
scaled-bracket sum, bracket complement one bracket, and each writes what stays as a comprehension of its own: the
k - 1 factors left, then k - 2, and so on. Those remainders are real classes (the frontier keeps the caterpillar of
loaders that ends in each one), so the e-graph is linear in k; but each remainder written as a new flat product holds
its k - d factors again, and k of them hold about k^2 / 2 operands where the classes hold k. The partition ladder of
tests/test_review_e_partition_neighbours_work.py (formula size against its bound, order 1.27) is one member.

What is checked, for each shape and kind of factor, in written order and in a shuffled order (the same value spelled
another way), each by the order over the upper half of the ladder (growth_targets.order): the formulas the
comprehensions reach (work.formulaSize: each formula node once with its operands) grow at most linearly in the
classes, and the classes at most linearly in k. Counts only, never time."""
import functools
import random

import pytest

import growth_targets
from simulated import report

BIG = str(2 ** 100)
LINEAR = growth_targets.LINEAR_ORDER
LADDER = (4, 8, 12, 16)

# What keeps the entry a matrix of its own, beside the k factors of the row index i.
SHAPES = {
    'diagonal': '[i == j]',     # diagonal factors peels a weight, scale split a sum, bracket complement a bracket
    'triangle': '[j <= i]',     # no diagonal: scale split and scale extraction take the row's factors
    'few columns': '[j < 3]',   # a bracket on the column alone beside them
}


# Each factor reads the row alone and is distinct from the others, so no two merge.
def weight(m):
    return f'(i + {m + 1})'


def partition(m):
    return f'({2 * m + 1} * [i < N - {m + 1}] + {2 * m + 2} * [N - {m + 1} <= i])'


KINDS = {'weights': weight, 'partitions': partition}


def program(shape, kind, shuffled, k):
    factors = [KINDS[kind](m) for m in range(k)]
    if shuffled:
        random.Random(k).shuffle(factors)
    return f'param N >= 64\n[| {SHAPES[shape]} * ' + ' * '.join(factors) + ' | i, j : Range N |]\n'


@functools.cache
def ladder(shape, kind, shuffled):
    out = []
    for k in LADDER:
        compiled = report(program(shape, kind, shuffled, k), {'N': BIG})
        assert compiled['frontier'] and not compiled.get('refusal'), (k, compiled.get('refusal'))
        out.append((k, compiled['work']))
    return out


CASES = [(shape, kind, False) for shape in SHAPES for kind in KINDS] + [('diagonal', 'partitions', True),
                                                                       ('triangle', 'weights', True)]


# Each a strict expected failure so that a fix shows here:
# - formula size: math stores every product flat, so each peeled leftover is a fresh flat node holding its factors
#   again;
# - classes: scale split picks its sum by written position, so partitions written out of order grow the classes as k^2.
FLAT_PRODUCTS = {('diagonal', 'weights', False), ('diagonal', 'partitions', False), ('triangle', 'weights', False),
                 ('triangle', 'partitions', False), ('few columns', 'weights', False),
                 ('few columns', 'partitions', False), ('triangle', 'weights', True)}
SHUFFLED_PARTITIONS = {('diagonal', 'partitions', True)}


def size_case(case):
    if case in FLAT_PRODUCTS:
        return pytest.param(*case, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
            'math stores every product flat, so each peeled leftover is a fresh flat node holding its factors again')))
    return case


def classes_case(case):
    if case in SHUFFLED_PARTITIONS:
        return pytest.param(*case, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
            'scale split picks its sum by written position, so partitions written out of order grow the classes as '
            'k^2: FIX-LADDER/FINDING-shuffled-partitions.md')))
    return case


@pytest.mark.parametrize('shape, kind, shuffled', [size_case(case) for case in CASES])
def test_peeled_remainders_share_what_they_leave(shape, kind, shuffled):
    sized = sorted((w['classes'], w['formulaSize']) for _, w in ladder(shape, kind, shuffled))
    order = growth_targets.order(sized)
    assert order is not None and order <= LINEAR, ('formula size against classes', sized, order)


# The remainders themselves: one class per peel, whatever order the factors are written in.
@pytest.mark.parametrize('shape, kind, shuffled', [classes_case(case) for case in CASES])
def test_the_classes_are_linear_in_the_factors(shape, kind, shuffled):
    classes = [(k, w['classes']) for k, w in ladder(shape, kind, shuffled)]
    order = growth_targets.order(classes)
    assert order is not None and order <= LINEAR, ('classes', classes, order)
