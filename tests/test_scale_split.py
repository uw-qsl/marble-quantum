"""The one-sided sum split (the rule `scale split`, compiler/lib/Normalize/Rules/ScaleSplit.h): a comprehension whose body
has a sum reading one side alone is also tried as the sum of its summands' comprehensions, at its first such sum, where
its sums multiply out additively (one always does; complementary brackets do). It fires on the queues' diagonal, makes
it efficient (two interval diagonals, not a per-value table of 2^b values), leaves the matrix unchanged (the circuits
simulated against the denotation), and does not fire where the sum is closed (a scale), mixed (normalization
distributes it) or alone, nor in a product of sums that multiply out multiplicatively, as polynomials do, which the
diagonal factors compose by @, each sum split in its own diagonal: its classes are linear in its factors, where every
partial expansion was 3^m."""
import json
import math
from fractions import Fraction

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
import corpus_compile as C
import expected_failures as E
import growth_targets
from simulated import EXPLORATION_SIDES, side_nodes, circuits_match, diagonal
from work_measure import work

QUEUE = ('param b >= 1\nconst lam, mu\n'
         '[| lam * [i == j + 1] + mu * [i == j - 1] - [i == j] * (lam * [j < 2^b - 1] + mu * [j > 0]) '
         '| i, j : Qubits b |]\n')
DIAGONAL = 'param b >= 1\nconst lam, mu\n[| [i == j] * (lam * [j < 2^b - 1] + mu * [j > 0]) | i, j : Qubits b |]\n'
CONSTS = {'lam': '1/3', 'mu': '1/2'}


def compiled(source, point, consts=None, without=(), lower=False):
    prog = marble.check_source(source)
    report, *_ = compiler.compile(core_mlir.program(prog), {k: [str(v)] for k, v in point.items()}, consts or {},
                                  False, False, lower, without_rules=list(without))
    return json.loads(report)


def fired(source):
    """The terms the rule alone rewrites in the program as written."""
    return compiler.apply_rule(core_mlir.program(marble.check_source(source)), 'scale split')[1]


def simulated(source, point, consts, without=()):
    prog = marble.check_source(source)
    text, blocks, _, _ = compiler.simulate(core_mlir.program(prog), {k: [str(v)] for k, v in point.items()}, consts,
                                              False, False, without_rules=list(without))
    rows, cols, entries, error, _ = blocks[0]
    assert not error, error
    import numpy as np
    alpha = float(json.loads(text)['frontier'][0]['alpha']['decimal'][0])
    return C.compare(prog, point, consts, np.array(entries, dtype=complex).reshape(rows, cols), alpha), text


def test_the_queues_diagonal_is_split_and_efficient():
    on = compiled(QUEUE, {'b': 3}, CONSTS)
    assert side_nodes(on) > 0 and fired(DIAGONAL) > 0
    head = on['frontier'][0]
    assert head['efficient'] and 'diagonal⟨interval⟩' in head['realization'], head['realization']
    off = compiled(QUEUE, {'b': 3}, CONSTS, without=EXPLORATION_SIDES)
    assert not off['frontier'][0]['efficient'] and 'per-value loader' in off['frontier'][0]['realization']
    assert head['alpha']['decimal'] == off['frontier'][0]['alpha']['decimal']  # the same alpha: the split costs none here


def test_the_split_has_the_same_matrix():
    for b in (1, 2, 3):
        detail, _ = simulated(QUEUE, {'b': b}, CONSTS)
        assert detail is None, (b, detail)
        detail, _ = simulated(DIAGONAL, {'b': b}, CONSTS)
        assert detail is None, (b, detail)


def test_at_two_to_the_hundred_the_gates_are_polylog_in_the_size():
    head = compiled(QUEUE, {'b': 100}, CONSTS)['frontier'][0]
    assert head['efficient'] and int(head['t']['at'][0]) < 10 ** 5  # the table's was 5·10^30
    small = int(compiled(QUEUE, {'b': 10}, CONSTS)['frontier'][0]['t']['at'][0])
    assert int(head['t']['at'][0]) < 20 * small


@pytest.mark.parametrize('source', [
    # a closed sum is a scale; constant extraction takes it
    'param b >= 1\nconst lam, mu\n[| (lam + mu) * [i == j] | i, j : Qubits b |]\n',
    # a mixed sum: normalization distributes it
    'param b >= 1\n[| [i == j] * ([i < 2] + [j > 0]) | i, j : Qubits b |]\n',
    # distinct column axes still make both factors mixed
    '[| (i + j.1) * (i + j.2) | i: Range 8, j: Range 8 * Range 8 |]\n',
    # no sum
    'param b >= 1\n[| [i == j] * [j > 0] | i, j : Qubits b |]\n'])
def test_it_does_not_fire_where_the_sum_is_closed_mixed_or_absent(source):
    assert fired(source) == 0


@pytest.mark.parametrize('weight', ['i - 2', 'j - 2', 'i - N + 1'])
def test_a_one_sided_difference_splits_into_its_signed_summands(weight):
    source = f'param N >= 3\n[| [i == j] * ({weight}) | i, j : Range N |]\n'
    assert fired(source) == 1


def test_a_row_weight_that_is_a_sum_on_a_shift():
    source = 'param b >= 2\n[| (i + [i < 2]) * [i == j + 1] | i, j : Qubits b |]\n'
    assert fired(source) > 0
    for b in (2, 3):
        detail, _ = simulated(source, {'b': b}, {})
        assert detail is None, (b, detail)


# ---- a product of sums: split at each sum factor, its closure was every way to keep or split each, 3^m classes; now
# split where the sums multiply out additively, at the first, the pieces at the next


def factor_product(m):
    body = ' * '.join(f'(i + {k})' for k in range(1, m + 1))
    return f'param b >= 1\n[| [i == j] * {body} | i, j : Qubits b |]\n'


@pytest.mark.parametrize('body,count', [
    ('[i == j] * (i + 1)', 1),
    ('[i == j] * [j < 3] * ([j < 2] + 2 * [j > 0])', 1),  # beside a bracket
    ('[i == j] * j * ([j < 2] + 2)', 1),  # beside a weight of no sum
    ('[i == j] * ([j < 4] + 2 * [j >= 4]) * ([j < 4] + 3 * [j >= 4])', 1),  # complementary: two products of four
    ('[i == j] * (i + 1) * (i + 2) * (i + 3)', 0),  # (i + 1)(i + 2): four products of four, not three
    ('[i == j] * (j + 1) * ([j < 2] + 2)', 1),  # the bracket sum, the polynomial kept whole
    ('(i + 1) * (j + [j < 2]) * [i == j + 1]', 0),  # a sum on each side
])
def test_a_product_splits_where_its_sums_multiply_out_additively(body, count):
    assert fired(f'param b >= 1\n[| {body} | i, j : Qubits b |]\n') == count


def test_a_chain_is_linear_in_its_factors():
    """Work counted, never time, per stage: the applications, the comprehension alternatives, the classes and the nodes stay linear
    in m (at most m, 6m, 3m + 1 and 6m)."""
    for m in (2, 4, 8):
        out = compiled(factor_product(m), {'b': 2})
        rules, sides = sum(out['trace']['rules'].values()), side_nodes(out)
        assert rules <= m and sides <= 6 * m, (m, out['trace'])
        assert out['work']['classes'] <= 3 * m + 1 and out['work']['nodes'] <= 6 * m, (m, out['work'])


def bounds_hold(head, sigma):
    """lo <= σ₁ <= α, the report's two bounds on the norm."""
    alpha, lo = float(head['alpha']['decimal'][0]), float(head['lo']['decimal'][0])
    assert lo <= sigma * (1 + 1e-9) and sigma <= alpha * (1 + 1e-9), (head['realization'], lo, sigma, alpha)


@pytest.mark.parametrize('m', [1, 2, 3, 5])
def test_a_chain_has_its_matrix_and_norm(m):
    """Entry i is (i + 1)(i + 2)⋯(i + m). Each factor is largest at i = 3, so σ₁ = 4·5⋯(m + 3) = (m + 3)!/3!, and α
    is it: the factors' diagonals each at their largest entry, so the headline is tight."""
    want = [math.prod(i + k for k in range(1, m + 1)) for i in range(4)]
    parsed, _ = circuits_match(factor_product(m), {'b': 2}, diagonal(want))
    head = parsed['frontier'][0]
    sigma = math.factorial(m + 3) // 6
    assert float(head['alpha']['decimal'][0]) == sigma and head['verdicts']['tight']['verdict'] == ['yes'], head
    bounds_hold(head, sigma)


@pytest.mark.parametrize('weight,want', [
    ('(i + 1) * (i + 1) * (i + 2)', [2, 12, 36, 80]),  # a factor repeated
    ('(i + 1)^2 * (i + 2)', [2, 12, 36, 80]),  # and as a power, its halves
    ('(i - 1) * (i + 2) * (2 - i)', [-4, 0, 0, -10]),  # signs mixed, zeros inside
    ('i * (i + 1) * (i + 2)', [0, 6, 24, 60]),
    ('3 * (i + 1) * (i + 2)', [6, 18, 36, 60]),  # a constant
    ('[i < 3] * (i + 1) * (i + 2)', [2, 6, 12, 0]),  # a bracket
    ('(i + 1) * ([i < 2] + 2) * (i + 2)', [6, 18, 24, 40]),  # a sum of a bracket and a constant
    ('(i + 1) * (j + 2) * (i + 3)', [6, 24, 60, 120]),  # both sides, one diagonal
])
def test_a_product_beside_a_chain_has_its_matrix(weight, want):
    parsed, _ = circuits_match(f'param b >= 1\n[| [i == j] * {weight} | i, j : Qubits b |]\n', {'b': 2},
                               diagonal(want))
    bounds_hold(parsed['frontier'][0], max(abs(v) for v in want))


# ---- sums of complementary brackets multiply out to few pieces : each matrix by hand

TWO = 'param b >= 3\n[| [i == j] * {} * {} | i, j : Qubits b |]\n'


@pytest.mark.parametrize('s,t,want,alpha', [
    # 1 below 4, 2·3 from 4: the interval product is tight at σ₁ = 6.
    ('([j < 4] + 2 * [j >= 4])', '([j < 4] + 3 * [j >= 4])', [1, 1, 1, 1, 6, 6, 6, 6], 6),
    # [j < 2]·3·[j > 1] is 0: three products of four, α 1 + 2 + 6
    ('([j < 2] + 2 * [j > 0])', '([j < 3] + 3 * [j > 1])', [1, 3, 8, 6, 6, 6, 6, 6], 9),
    # 2·[j > 3]·[j < 3] has no value: its bounds leave none, so α 1 + 6
    ('([j < 2] + 2 * [j > 3])', '([j < 3] + 3 * [j > 1])', [1, 1, 0, 0, 6, 6, 6, 6], 7),
])
def test_complementary_sums_are_their_few_products(s, t, want, alpha):
    source = TWO.format(s, t)
    assert float(compiled(source, {'b': 100})['frontier'][0]['alpha']['decimal'][0]) == alpha
    parsed, _ = circuits_match(source, {'b': 3}, diagonal(want), frontier=' + ')
    assert parsed['frontier'][0]['efficient']
    bounds_hold(parsed['frontier'][0], max(want))


@pytest.mark.parametrize('weight,want', [
    # a piece whose brackets exclude each other folds to 0 (2·⟦0⟧ must not stand above its left side)
    ('[j < 1] * ([j < 2] + 2 * [j > 0])', [1, 0, 0, 0, 0, 0, 0, 0]),
    ('(i + [j < 1]) * ([j < 2] + 2 * [j > 0])', [1, 3, 4, 6, 8, 10, 12, 14]),
])
def test_a_piece_of_excluding_brackets_is_zero(weight, want):
    circuits_match(f'param b >= 1\n[| [i == j] * {weight} | i, j : Qubits b |]\n', {'b': 3}, diagonal(want))


def additive(m):
    body = ' * '.join(f'([j < 4] + {q + 2} * [j >= 4])' for q in range(m))
    return f'param b >= 3\n[| [i == j] * {body} | i, j : Qubits b |]\n'


SUM_COUNTS = (4, 8, 16)
LINEAR = 1.1


def assert_linear_split_work(work_by_sum_count):
    """Classes and nodes grow at most linearly in the number of sums: the slope over the upper half of the ladder
    (tools/growth_targets.order), never a fitted or measured constant."""
    for field in ('classes', 'nodes'):
        counts = [(m, work[field]) for m, work in work_by_sum_count.items()]
        slope = growth_targets.order(counts)
        assert slope is not None and slope <= LINEAR, (field, counts, slope)


def assert_constant_cyclic_passes(work_by_sum_count):
    """Cyclic selection takes the same number of passes at every number of sums."""
    passes = {m: work['passes'] for m, work in work_by_sum_count.items()}
    assert len(set(passes.values())) == 1, ('passes', passes)


def test_an_additive_chain_is_linear_in_its_sums():
    """Two intervals share the same cut. The interval product reads the cut once and α is the larger weight.
    Classes and nodes grow linearly in the number of sums, and cyclic selection takes the same passes at each."""
    work_by_sum_count = {}
    for m in SUM_COUNTS:
        out = compiled(additive(m), {'b': 100})
        head = out['frontier'][0]
        assert head['efficient'] and Fraction(head['alpha']['at'][0]) == math.factorial(m + 1), head
        assert side_nodes(out) <= 11 * m, (m, out['trace'])
        assert not out['selectionNotFinished'], out['work']
        work_by_sum_count[m] = out['work']
    assert_linear_split_work(work_by_sum_count)
    assert_constant_cyclic_passes(work_by_sum_count)
    want = [1, 1, 1, 1, 24, 24, 24, 24]
    circuits_match(additive(3), {'b': 3}, diagonal(want), frontier='⟩')


def test_shared_pieces_with_a_gap_complete_cyclic_selection():
    """Repeating a sum across a gap still shares pieces between classes, and selection over any cycle they make
    completes within a pass per class, the same number of passes at every number of sums. Classes and nodes grow
    linearly in the number of sums."""
    work_by_sum_count = {}
    for m in SUM_COUNTS:
        source = additive(m).replace('[j < 4]', '[j < 2]')
        out = compiled(source, {'b': 100})
        head = out['frontier'][0]
        assert head['efficient'] and Fraction(head['alpha']['at'][0]) == 1 + math.factorial(m + 1), head
        assert side_nodes(out) <= 11 * m, (m, out['trace'])
        assert out['work']['passes'] <= out['work']['classes'] and not out['selectionNotFinished'], out['work']
        work_by_sum_count[m] = out['work']
    assert_linear_split_work(work_by_sum_count)
    assert_constant_cyclic_passes(work_by_sum_count)
    want = [1, 1, 0, 0, 24, 24, 24, 24]
    circuits_match(additive(3).replace('[j < 4]', '[j < 2]'), {'b': 3}, diagonal(want), frontier=' + ')


@pytest.mark.parametrize('weight', [
    # three sums with a gap: none covers the axis, so their products are counted as written
    '([j < 2] + 2 * [j >= 4]) * ([j < 2] + 3 * [j >= 4]) * ([j < 2] + 4 * [j >= 4])',
    # a sum with a gap first, between and last among sums that cover the axis
    '([j < 2] + 2 * [j >= 4]) * ([j < 4] + 3 * [j >= 4]) * ([j < 4] + 4 * [j >= 4])',
    '([j < 4] + 2 * [j >= 4]) * ([j < 2] + 3 * [j >= 4]) * ([j < 4] + 4 * [j >= 4])',
    '([j < 4] + 2 * [j >= 4]) * ([j < 4] + 3 * [j >= 4]) * ([j < 2] + 4 * [j >= 4])',
    # different gaps
    '([j < 2] + [j >= 4]) * ([j < 3] + [j >= 5]) * ([j < 1] + [j >= 6])',
    # a bracket written twice in a summand
    '([j < 2] * [j < 2] + 6 * [j >= 4] * [j >= 4]) * ([j < 2] + 4 * [j >= 4])',
])
def test_a_product_not_proved_zero_is_a_term(weight):
    """The written count of a product's terms leaves out the products proved zero. Every other product is a term,
    whether or not it is proved nonzero: the count is decided, and so is the rule's attempt."""
    assert fired(f'param b >= 3\n[| [i == j] * {weight} | i, j : Qubits b |]\n') == 1


@pytest.mark.parametrize('m', [2, 3, 4, 5])
def test_sums_with_a_gap_multiply_out_at_every_count(m):
    """m sums over [j < 2] and [j >= 4] multiply out to two intervals, 1 below 2 and (m + 1)! from 4: α is their
    sum, never the product of the sums' own α, as composing them by @ gives."""
    head = compiled(additive(m).replace('[j < 4]', '[j < 2]'), {'b': 100})['frontier'][0]
    assert head['efficient'] and Fraction(head['alpha']['at'][0]) == 1 + math.factorial(m + 1), head
    assert ' @ ' not in head['realization'], head['realization']


def overlapping(m):
    body = ' * '.join(f'([j < {k + 1}] + {k + 1} * [j > {k - 1}])' for k in range(1, m + 1))
    return f'param b >= 3\n[| [i == j] * {body} | i, j : Qubits b |]\n'


# The overlapping family's ladder stops at 12 sums: its classes and nodes are linear, but its steps still double with
# each sum (a polynomial of 163,838 terms at 16 sums, which value_size refuses). SUM_COUNTS once they are linear too.
OVERLAPPING_SUM_COUNTS = (4, 8, 12)


def test_overlapping_bracket_sums_are_linear():
    """Sum k cuts at k and k + 1, so the products of a first few sums are intervals, counted by their brackets: they
    multiply out additively. A piece keeps the tightest literal bound each way, so its products do not hold every bracket, m of
    them, whose canonical form must not multiply out to 2^m terms: classes and nodes grow linearly in m."""
    work_by_sum_count = {}
    for m in OVERLAPPING_SUM_COUNTS:
        out = compiled(overlapping(m), {'b': 6})
        assert out['frontier'][0]['efficient'], (m, out['work'])
        work_by_sum_count[m] = out['work']
    assert_linear_split_work(work_by_sum_count)
    want = [math.prod((j < k + 1) + (k + 1) * (j > k - 1) for k in range(1, 4)) for j in range(8)]
    circuits_match(overlapping(3), {'b': 3}, diagonal(want), frontier=' + ')


def nested_alpha(m):
    """1 + 2·(1 + 3·(1 + ⋯ m·(1 + (m + 1)))): sum k split into its interval of weight 1 and k + 1 times the rest."""
    alpha = m + 2
    for k in range(m, 1, -1):
        alpha = 1 + k * alpha
    return alpha


@pytest.mark.parametrize('m', [2, 3, 4, 8])
def test_overlapping_sums_are_split_at_every_sum(m):
    """Each sum's first bracket cuts the rest down to one interval, so the least efficient α is at most the nested
    sum of the weights, 9, 33, 153 at two, three and four sums; the sums composed by @ gave 48 and 300 at three and
    four."""
    out = compiled(overlapping(m), {'b': 6})
    least = min(Fraction(member['alpha']['at'][0]) for member in out['frontier'] if member['efficient'])
    assert least <= nested_alpha(m), (m, least, out['frontier'][0]['realization'])


WORK_GROWTH = E.LEDGERS / 'sum_count_work_growth.tsv'
FAULTS = E.LEDGERS / 'faults.tsv'
# The families the ledger records, each with its point and its ladder of sum counts.
GROWING = {'overlapping': (overlapping, {'b': 6}, OVERLAPPING_SUM_COUNTS)}


def work_growth():
    return {row['family']: row for row in E.read_rows(WORK_GROWTH)}


@pytest.mark.parametrize('family', GROWING)
def test_a_familys_work_grows_with_its_sums_as_the_ledger_records(family):
    """The compile's work (tests/work_measure.py) over the family's ladder, by its growth order over the upper half:
    faster than the sums where the ledger records a fault, and linear once the fault is fixed, which fails here so
    that the row and the fault go."""
    make, point, counts = GROWING[family]
    row = work_growth()[family]
    steps = [(m, work(compiled(make(m), point))) for m in counts]
    order = growth_targets.order(steps)
    assert order is not None, steps
    if row['growth'] == 'linear':
        assert order <= LINEAR, f'{family}: the work grows faster than the sums where it was linear: {steps}, {order}'
    else:
        assert order > LINEAR, (f'{family} grows linearly now ({row["fault"]} fixed?): {steps}, order {order}; '
                                f'record it linear in {WORK_GROWTH.name} and measure it on SUM_COUNTS')


def test_the_work_growth_ledger_records_every_family_and_names_a_known_fault():
    faults = {row['fault'] for row in E.read_rows(FAULTS)}
    assert sorted(work_growth()) == sorted(GROWING)
    for row in work_growth().values():
        assert row['growth'] in ('linear', 'faster'), row
        assert (row['fault'] == '-') == (row['growth'] == 'linear'), row
        assert row['fault'] == '-' or row['fault'] in faults, row


@pytest.mark.parametrize('weight,want,main', [
    # the α is each piece's largest entry summed (2.5 + 4.5); composed it would be 9·7 = 63
    ('([j < 3] + [j < 5]) * (j + 1/2)', [1, 3, 5, 3.5, 4.5, 0, 0, 0], 7),
    ('([j < 3] + [j < 5]) * (j + 1/2) * ([j < 1] + 3 * [j >= 1])', [1, 9, 15, 10.5, 13.5, 0, 0, 0], 28),
])
def test_a_bracket_sum_beside_a_polynomial_is_split_whole(weight, want, main):
    """The indicator sums are split, the polynomial kept whole in each piece: the frontier holds α no more than the bound in `main`,
    each circuit the matrix."""
    source = f'param b >= 3\n[| [i == j] * {weight} | i, j : Qubits b |]\n'
    out = compiled(source, {'b': 5})
    assert min(float(m['alpha']['decimal'][0]) for m in out['frontier']) <= main, out['frontier']
    circuits_match(source, {'b': 3}, diagonal(want), frontier=' + ')


def interval_sum(axis, intervals):
    return '(' + ' + '.join(
        f'{weight} * [{lower} <= {axis}] * [{axis} < {upper}]'
        for weight, (lower, upper) in enumerate(intervals, 1)
    ) + ')'


@pytest.mark.parametrize('left,right,independent', [
    ([(0, 4), (4, 8)], [(0, 3), (3, 8)], False),  # refining cuts
    ([(0, 4), (4, 8)], [(0, 4), (4, 8)], False),  # coincident cuts
    ([(0, 8), (0, 4)], [(0, 7), (0, 3)], False),  # nested cover
    ([(0, 9), (4, 16)], [(0, 10), (3, 16)], False),  # crossing cover
    ([(0, 2), (4, 16)], [(0, 3), (2, 16)], False),  # gaps
    ([(0, 2), (4, 6)], [(2, 4), (6, 8)], False),  # all pairs empty
    ([(0, 4), (4, 8)], [(0, 3), (3, 8)], True),
])
def test_interval_products_agree_with_pair_enumeration(left, right, independent):
    def support(lo, hi):
        return frozenset(range(lo, hi))

    if independent:
        products = {(support(*a), support(*b)) for a in left for b in right}
    else:
        products = {support(*a) & support(*b) for a in left for b in right} - {frozenset()}
    weight = interval_sum('i' if independent else 'j', left) + ' * ' + interval_sum('j', right)
    source = f'[| {weight} | i, j : Range 18 |]\n'
    assert bool(fired(source)) == (len(products) + 1 <= len(left) + len(right))


@pytest.mark.parametrize('weight', [
    '([j mod 2 == 0] + 2 * [j mod 2 == 1]) * ([j mod 3 == 0] + 3 * [j mod 3 == 1] + 4 * [j mod 3 == 2])',
    '([bit(j, 0) == 0] + 2 * [bit(j, 0) == 1]) * ([bit(j, 1) == 0] + 3 * [bit(j, 1) == 1])',
    '(j + 1) * (j + 2)',
])
def test_scale_split_keeps_the_written_check_for_other_products(weight):
    assert fired(f'param N >= 16\n[| {weight} | i, j : Range N |]\n') == 0


@pytest.mark.parametrize('source,sizes', [
    ('param N >= 16\n'
     '[| ([j < N - 3] + 2 * [N - 3 <= j]) * ([j < N - 2] + 3 * [N - 2 <= j]) | i, j : Range N |]\n',
     ({'N': 16}, {'N': 2 ** 100})),
    ('param A >= 1\nparam B >= 1\n'
     '[| ([j < A] + 2 * [A <= j]) * ([j < B] + 3 * [B <= j]) | i, j : Range (A + B + 1) |]\n',
     ({'A': 4, 'B': 4}, {'A': 4, 'B': 5}, {'A': 5, 'B': 4})),
])
def test_symbolic_partitions_compile_to_a_finished_frontier(source, sizes):
    assert fired(source) > 0
    for size in sizes:
        out = compiled(source, size)
        assert out['frontier'] and 'explorationStopped' not in out, out
        assert not out.get('explorationNotFinished') and not out['selectionNotFinished'], out


@pytest.mark.parametrize('size', (5, 6, 7, 8))
@pytest.mark.parametrize('reverse', (False, True))
def test_fused_keeps_the_gate_and_qubit_tradeoff_without_a_member_restriction(size, reverse):
    summands = [f"[| [i < 3] * (j + 1) | i,j: Range {size} |]",
                f"[| [i < 2] * [j < 2] | i,j: Range {size} |]"]
    source = " + ".join(reversed(summands) if reverse else summands)
    out = compiled(source, {})
    fused = [row for row in out["frontier"] if row["realization"].startswith("fused sum")]
    assert any(a["alpha"]["at"] == b["alpha"]["at"] and int(a["t"]["at"][0]) < int(b["t"]["at"][0])
               and int(a["qubits"]["at"][0]) > int(b["qubits"]["at"][0]) for a in fused for b in fused), fused
    assert not any(entry["attempt"] == "fused representation" for entry in out["selectionNotFinished"]), out
