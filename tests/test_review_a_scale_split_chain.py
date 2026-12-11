"""Count compilation work over products of piecewise constant sums."""
from decimal import Decimal
from math import prod, sqrt

import pytest

from simulated import applied, circuits_match, diagonal, report
import growth_targets
import work_measure

LADDER = (2, 3, 4, 6, 8)
LINEAR = 1.1


def ordered(k):
    """k partitions of j at N - 1, ..., N - k (an order range analysis proves): k + 1 pieces."""
    sums = ' * '.join(f'({2 * m + 1} * [j < N - {m + 1}] + {2 * m + 2} * [N - {m + 1} <= j])' for m in range(k))
    return f'param N >= 64\n[| [i == j] * {sums} | i, j : Range N |]\n', {'N': 2 ** 100}


def unordered(k):
    """k partitions of j at parameters A0, ..., A(k-1) whose order is unknown: at most k + 1 pieces at any point."""
    params = ''.join(f'param A{m} >= 1\n' for m in range(k))
    extent = ' + '.join(f'A{m}' for m in range(k)) + ' + 1'
    sums = ' * '.join(f'({2 * m + 1} * [j < A{m}] + {2 * m + 2} * [A{m} <= j])' for m in range(k))
    return f'{params}[| {sums} | i, j : Range ({extent}) |]\n', {f'A{m}': 4 + m for m in range(k)}


def literal(k):
    """k partitions of j at the literals 1, ..., k: k + 1 pieces, the empty pairs folded by ProductBounds. Quadratic
    (16, 50, 92, 142 classes at k = 2, 4, 6, 8): the rule
    splits one sum at a time and every partial product carries the sums not yet split."""
    sums = ' * '.join(f'({2 * m + 1} * [j < {m + 1}] + {2 * m + 2} * [{m + 1} <= j])' for m in range(k))
    return f'param N >= 64\n[| [i == j] * {sums} | i, j : Range N |]\n', {'N': 2 ** 100}


@pytest.mark.parametrize('family', [ordered, unordered, literal])
def test_partitions_of_one_axis_cost_linear_classes(family):
    """The e-graph is linear in k: its classes and its formulas' size (no blow-up of the representation). The ladder
    reaches k = 24 so that the classes' constant does not decide the upper half's slope."""
    works = []
    for k in LADDER + (12, 16, 24):
        source, sizes = family(k)
        works.append((k, report(source, sizes)['work']))
    points = [(k, work['classes']) for k, work in works]
    order = growth_targets.order(points)
    assert order is not None and order <= LINEAR, (points, order)
    # the formulas' size against the bound of classes, labels and join pairs: a caterpillar of depth d writes d steps
    sized = sorted((w['classes'] + w['labels'] + w['joinPairs'], w['formulaSize']) for _, w in works)
    order = growth_targets.order(sized)
    assert order is not None and order <= LINEAR, (sized, order)


def test_twelve_symbolic_partitions_compile_at_the_default_budget():
    source, sizes = ordered(12)
    out = report(source, sizes)
    assert out['frontier'], out


def test_three_ordered_partitions_keep_the_interval_frontier():
    source, _ = ordered(3)
    values = [15, 18, 24, 48]
    circuits_match(source.replace('N >= 64', 'N >= 4'), {'N': 4}, diagonal(values), frontier='⟩')
    source, sizes = ordered(3)
    assert any(point['efficient'] and any(
        name in point['realization'] for name in ('diagonal⟨interval⟩', 'diagonal⟨interval product⟩'))
        for point in report(source, sizes)['frontier'])


@pytest.mark.parametrize('cut', (2, 3, 4))
def test_a_partial_interval_split_keeps_its_efficient_costs(cut):
    sizes = {'N': 2 ** 100}
    product = (
        'param N >= 64\n'
        f'[| [i == j] * ([j < 1] + 2 * [1 <= j]) * (3 * [j < {cut}] + 4 * [{cut} <= j]) '
        '| i, j : Range N |]\n'
    )
    partial = f'''param N >= 64
def d = [| [i == j] * (3 * [j < {cut}] + 4 * [{cut} <= j]) | i, j : Range N |]
def below = [| [i == j] * [j < 1] | i, j : Range N |]
def above = [| [i == j] * [1 <= j] | i, j : Range N |]
3 * below + 2 * (d @ above)
'''
    def efficient_prices(source):
        return [
            (Decimal(row['alpha']['decimal'][0]), int(row['t']['at'][0]) + int(row['r']['at'][0]),
             int(row['qubits']['at'][0]))
            for row in report(source, sizes)['frontier'] if row['efficient']
        ]

    reference = efficient_prices(partial)
    actual = efficient_prices(product)
    assert reference
    for expected in reference:
        assert any(all(have <= need for have, need in zip(point, expected, strict=True)) for point in actual), (
            expected, actual)


@pytest.mark.parametrize('left,right', [(0, 8), (8, 4), (8, 8), (16, 4), (16, 16)])
def test_interval_product_handles_equal_and_unordered_cuts(left, right):
    source = """param A >= 0
param B >= 0
param N >= 3
[| [i == j] * (3 * [j < A] - 2 * [A <= j]) * (5 * [j < B] + 7 * [B <= j]) | i, j : Range N |]
"""
    values = [(3 if j < left else -2) * (5 if j < right else 7) for j in range(16)]
    parsed, checked = circuits_match(source, {'A': left, 'B': right, 'N': 16}, diagonal(values), frontier='⟩')
    assert any('diagonal⟨interval product⟩' in name for name in checked)
    assert any(Decimal(point['alpha']['decimal'][0]) == max(map(abs, values))
               for point in parsed['frontier'] if 'diagonal⟨interval product⟩' in point['realization'])


@pytest.mark.parametrize('cut, is_empty', [('N - 1', True), ('N - 2', True), ('N - 3', False), ('A', False)])
def test_symbolic_interval_products_drop_proved_empty_pairs(cut, is_empty):
    source = f"""param N >= 8
param A >= 1
[| [j < N - 2] * ([{cut} <= j] + 2 * [j < {cut}]) | i, j : Range N |]
"""
    written, applications = applied(source, 'scale split')
    assert applications == 1
    assert (f'[{cut} <= $j]' not in written) == is_empty
    # the piece that holds keeps the tighter of its two upper bounds; the looser, implied, is left out (N - 1 by N - 2)
    tighter = '[$j < N - 2]' if cut in ('N - 1', 'N - 2') else f'[$j < {cut}]'
    assert tighter in written
    assert cut != 'N - 1' or '[$j < N - 1]' not in written


# Pass 1 keeps, at the root and in the classes, results that the ladder's key dominates (it compares T and R apart):
# unordered at k = 24 reports 25 root results of which 2 are unbeaten, and publishing the 23 others (their
# certificates and count formulas, each of size about k) is 65% of the work; ordered and literal fill pass 1's
# candidates_per_class at the root from k = 12 (64 results, a pass-1 cap). Pass 2 judges by that key.
PASS_ONE = pytest.mark.xfail(strict=True, reason='pass 1 keeps results that the headline key dominates (T and R '
                                                 'compared apart); the work is linear in what pass 2 keeps')


@pytest.mark.parametrize('family', [pytest.param(ordered, marks=PASS_ONE), unordered, pytest.param(literal, marks=PASS_ONE)])
def test_interval_partition_compile_work_grows_linearly(family):
    """Work linear in the bound: the classes plus the labels their frontiers keep plus each node's product
    of its parts' frontier sizes (the per-value loader's splits that the ladder's key leaves unbeaten grow the
    frontier itself)."""
    points = []
    for k in (8, 12, 16, 24, 32):
        source, sizes = family(k)
        out = report(source, sizes)
        assert any(point['efficient'] for point in out['frontier']), (k, out)
        assert not out['selectionNotFinished'], (k, out['selectionNotFinished'])
        work = out['work']
        points.append((work['classes'] + work['labels'] + work['joinPairs'], work_measure.work(out)))
    slope = growth_targets.order(sorted(points))
    assert slope is not None and slope <= LINEAR, (points, slope)


@pytest.mark.parametrize('partitions', (2, 3, 4))
def test_the_norm_of_a_one_sided_interval_product_is_certified(partitions):
    source, sizes = unordered(partitions)
    extent = 1 + sum(sizes.values())
    weights = [prod((2 * m + 1 if j < sizes[f'A{m}'] else 2 * m + 2)
                    for m in range(partitions)) for j in range(extent)]
    expected = sqrt(extent * sum(value**2 for value in weights))
    point = report(source, sizes)['frontier'][0]
    assert float(point['lo']['decimal'][0]) == pytest.approx(expected, rel=1e-9)
    assert float(point['hi']['decimal'][0]) == pytest.approx(expected, rel=1e-9)
