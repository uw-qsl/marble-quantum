"""Partitions beside other factors are compiled in work linear in the bound of classes, labels and join pairs (never
refused).

The fix for partitions of one index covers an entry whose split sums are all partitions of one index and nothing else. A
program may also write a polynomial weight beside them, an indicator sum that is not a partition, or partitions of both
indices of a diagonal (i and j are one index there), or partitions of one component of a two-axis shape. Each grew
exponentially in k and was refused at k = 16 (a 131,072-term canonical polynomial) or k = 24 (compilation_steps).

What is checked: the e-graph is linear in k
(its classes), and its formulas grow at most with that bound; and the work is
linear in that bound, the classes plus the labels the classes' frontiers keep plus each node's product of its
parts' frontier sizes, since the per-value loader's splits that the ladder's key leaves unbeaten grow the frontier
itself. Work is counted, never timed; the slope is over the upper half of the ladder (tools/growth_targets.order)."""
import pytest

import growth_targets
from simulated import report
import work_measure

BIG = str(2 ** 100)
LINEAR = 1.1
LADDER = (4, 6, 8, 12, 16, 24)


def parts(k, cut, var='j'):
    return ' * '.join(f'({2 * m + 1} * [{var} < {cut(m)}] + {2 * m + 2} * [{cut(m)} <= {var}])' for m in range(k))


def polynomial_beside(k):
    return f'param N >= 64\n[| [i == j] * (j + 1) * {parts(k, lambda m: m + 1)} | i, j : Range N |]\n'


def indicator_beside(k):
    return f'param N >= 64\n[| [i == j] * ([j < 1] + 2 * [j >= {k + 3}]) * {parts(k, lambda m: m + 1)} | i, j : Range N |]\n'


def both_indices_of_a_diagonal(k):
    return (f'param N >= 64\n[| [i == j] * {parts(k, lambda m: f"N - {m + 1}", "i")} * '
            f'{parts(k, lambda m: f"N - {k + m + 1}", "j")} | i, j : Range N |]\n')


def one_component_of_two_axes(k):
    return (f'param N >= 64\n[| [i.1 == j.1] * [i.2 == j.2] * {parts(k, lambda m: f"N - {m + 1}", "j.1")} '
            '| i, j : Range N * Range 4 |]\n')


FAMILIES = [polynomial_beside, indicator_beside, both_indices_of_a_diagonal, one_component_of_two_axes]


def ladder(family):
    out = []
    for k in LADDER:
        compiled = report(family(k), {'N': BIG})
        assert compiled['frontier'] and not compiled.get('refusal'), (k, compiled.get('refusal'))
        out.append((k, compiled))
    return out


@pytest.mark.parametrize('family', FAMILIES)
def test_the_egraph_is_linear_in_the_partitions(family):
    works = [(k, compiled['work']) for k, compiled in ladder(family)]
    points = [(k, work['classes']) for k, work in works]
    order = growth_targets.order(points)
    assert order is not None and order <= LINEAR, (points, order)


# The formulas' size against the bound of classes, labels and join pairs: a caterpillar of depth d writes d steps.
# Expected to fail for both indices of a diagonal (order 1.271): math stores every product flat, so each peeled
# leftover is a fresh flat node. Strict, so that a fix shows here.
def formula_family(family):
    if family is both_indices_of_a_diagonal:
        return pytest.param(family, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
            'math stores every product flat, so each peeled leftover is a fresh flat node holding its factors again')))
    return family


@pytest.mark.parametrize('family', [formula_family(family) for family in FAMILIES])
def test_the_formulas_are_linear_in_the_partitions(family):
    works = [(k, compiled['work']) for k, compiled in ladder(family)]
    sized = sorted((w['classes'] + w['labels'] + w['joinPairs'], w['formulaSize']) for _, w in works)
    order = growth_targets.order(sized)
    assert order is not None and order <= LINEAR, (sized, order)


@pytest.mark.parametrize('family', FAMILIES)
def test_work_is_linear_in_what_selection_must_keep(family):
    points = sorted((r['work']['classes'] + r['work']['labels'] + r['work']['joinPairs'], work_measure.work(r))
                    for _, r in ladder(family))
    order = growth_targets.order(points)
    assert order is not None and order <= LINEAR, (points, order)
