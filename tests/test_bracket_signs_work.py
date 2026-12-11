"""The work of the bracket signs rule (compiler/lib/Saturate/Rules/BracketSigns.h) on one entry with k comparisons of bits
or of signs, and the results it must keep.

The sign view reads a comparison of two bits or two signs as (1 ± (−1)^e)/2.
Constructions read each comparison where needed and keep the product factored.
The exploration rule can still expose a matrix sum or separate one-sided factors.

For six families, k = 1, 2, 4, 8, 16, 32 comparisons in one entry at n = 100, the steps the rule adds to the compile
(with it less without it) grow as tests/ledger/exploration_rule_work_growth.tsv records: linear (the growth order over the upper
half of k, tools/growth_targets.order, at most 1 + tools/growth.py's ORDER_SLACK), with the slope over all rungs
within ORDER_SLACK of the ledger. A NOT with 64 controls compiles, and entries of both sides at k = 32 take
at most their previous work.

On three families (every comparison of both sides, controls, and half of each beside a weight of both sides) the work
is linear in the comparisons: through 32, 64 and 128 comparisons, in a register past every rung, by the
order over the upper half of the rungs (at most 1.1), and at the top of the ladder, 32 to 64 to 128, by the order over
those three rungs and the last doubling's own, so that a costly low rung cannot hide growth at the top; no rung through
64 takes more than when each alternative was a copy of the entry; and eight comparisons add work flat in N through
2^100.

Programs with several comparisons in one entry keep their headlines or better: four one-sided ones keep the least-α
results the copies gave them (tests/programs/rules/bracket-signs-several-*.mb), and eight with a comparison of both
sides keep alternatives that match or beat both old headlines. An entry's report does not depend on the order of its
factors. The families' small instances and the entries of each kind (rows, columns, both sides, mixed, a comparison that stays in the entry) at
k = 1 to 4 are simulated against their matrices. The σ₁ certificate's own work on `half` grows no faster than the
formulas the compile holds."""
import functools
from pathlib import Path

import numpy as np
import pytest

from simulated import circuits_match, report

import expected_failures as E
import growth
import growth_targets
from work_measure import stage_work, work

ROOT = Path(__file__).resolve().parent.parent

LEDGER = E.LEDGERS / 'exploration_rule_work_growth.tsv'
FAULTS = E.LEDGERS / 'faults.tsv'
COUNTS = [1, 2, 4, 8, 16, 32]
SIZE = 100  # qubits in the register, past every k here


def bit(x, m):
    return (x >> m) & 1


def parity(x):
    return bin(x).count('1') % 2


def controls(k):
    """A NOT on qubit k controlled by qubits 0 to k − 1 of the column: k comparisons of a bit with 1."""
    condition = ' and '.join(f'bit(j, {m}) == 1' for m in range(k))
    return f'param n >= {k + 1}\n[| [{condition}] * [i == j xor (1 << {k})] | i, j : Qubits n |]'


def controls_matrix(k, n):
    def entry(i, j):
        return all(bit(j, m) for m in range(k)) and i == j ^ (1 << k)
    return np.array([[entry(i, j) for j in range(2 ** n)] for i in range(2 ** n)], dtype=complex)


def row_controls(k):
    """The NOT of `controls` controlled by the row's qubits: k comparisons that read the rows."""
    condition = ' and '.join(f'bit(i, {m}) == 1' for m in range(k))
    return f'param n >= {k + 1}\n[| [{condition}] * [i == j xor (1 << {k})] | i, j : Qubits n |]'


def row_controls_matrix(k, n):
    def entry(i, j):
        return all(bit(i, m) for m in range(k)) and i == j ^ (1 << k)
    return np.array([[entry(i, j) for j in range(2 ** n)] for i in range(2 ** n)], dtype=complex)


def aligned(k):
    """The projector onto the words whose spins 0 to k agree, spin m the sign (−1)^bit m: k comparisons of two
    signs."""
    condition = ' * '.join(f'[(-1)^bit(j, {m}) == (-1)^bit(j, {m + 1})]' for m in range(k))
    return f'param n >= {k + 1}\n[| [i == j] * {condition} | i, j : Qubits n |]'


def aligned_matrix(k, n):
    return np.diag([complex(len({bit(j, m) for m in range(k + 1)}) == 1) for j in range(2 ** n)])


def checks(k):
    """The projector onto the words that pass k parity checks, each on a neighbouring pair of bits: k comparisons of
    a parity with 0."""
    condition = ' * '.join(f'[parity(j & (3 << {m})) == 0]' for m in range(k))
    return f'param n >= {k + 1}\n[| [i == j] * {condition} | i, j : Qubits n |]'


def checks_matrix(k, n):
    return np.diag([complex(all(parity(j & (3 << m)) == 0 for m in range(k))) for j in range(2 ** n)])


def both_sides(k):
    """k comparisons that read both sides, each a sign of the row times a sign of the column: the checkerboard on
    qubit 0, a NOT on qubit 1, equal parities of qubit m past it, and no condition on the other qubits."""
    def comparison(m):
        if m == 0:
            return '[(i + j) mod 2 == 0]'
        if m == 1:
            return '[bit(i, 1) != bit(j, 1)]'
        return f'[parity(i & {1 << m}) == parity(j & {1 << m})]'
    return f'param n >= {k + 1}\n[| ' + ' * '.join(comparison(m) for m in range(k)) + ' | i, j : Qubits n |]'


def both_sides_matrix(k, n):
    def entry(i, j):
        return all((bit(i, m) != bit(j, m)) if m == 1 else (bit(i, m) == bit(j, m)) for m in range(k))
    return np.array([[entry(i, j) for j in range(2 ** n)] for i in range(2 ** n)], dtype=complex)


def mixed(k):
    """Comparisons of the rows, of the columns and of both sides in turn, beside a weight that reads both sides."""
    by_side = ('[bit(i, {m}) == 1]', '[bit(j, {m}) == 0]', '[bit(i, {m}) == bit(j, {m})]')
    condition = ' * '.join(by_side[m % 3].format(m=m) for m in range(k))
    return f'param n >= {k + 1}\n[| {condition} * (-1)^(bit(i, {k}) * bit(j, {k})) | i, j : Qubits n |]'


def mixed_matrix(k, n):
    tests = (lambda i, j, m: bit(i, m) == 1, lambda i, j, m: bit(j, m) == 0, lambda i, j, m: bit(i, m) == bit(j, m))

    def entry(i, j):
        return all(tests[m % 3](i, j, m) for m in range(k)) * (-1) ** (bit(i, k) * bit(j, k))
    return np.array([[entry(i, j) for j in range(2 ** n)] for i in range(2 ** n)], dtype=complex)


def allboth(k):
    """Every comparison reads both sides, of four shapes in turn: equal bits, unequal bits, equal parities of two
    bits, equal signs."""
    shapes = ('[bit(i, {m}) == bit(j, {m})]', '[bit(i, {m}) != bit(j, {m})]',
              '[parity(i & {p}) == parity(j & {p})]', '[(-1)^bit(i, {m}) == (-1)^bit(j, {m})]')
    parts = [shapes[m % 4].format(m=m, p=3 << m) for m in range(k)]
    return f'param n >= {k + 2}\n[| {" * ".join(parts)} | i, j : Qubits n |]'


def half(k):
    """Half the comparisons read the rows (controls), half both sides (equal bits), beside a weight of both sides."""
    parts = [f'[bit(i, {m}) == 1]' if m % 2 == 0 else f'[bit(i, {m}) == bit(j, {m})]' for m in range(k)]
    return f'param n >= {k + 1}\n[| {" * ".join(parts)} * (-1)^(bit(i, {k}) * bit(j, {k})) | i, j : Qubits n |]'


def unsplit(k):
    """k comparisons whose sign reads both sides in one part, parity(i & j & 2^m): no diagonal holds one, so each
    stays in the entry."""
    condition = ' * '.join(f'[parity(i & j & {1 << m}) == 0]' for m in range(k))
    return f'param n >= {k + 1}\n[| {condition} | i, j : Qubits n |]'


def unsplit_matrix(k, n):
    return np.array([[complex(all(parity(i & j & (1 << m)) == 0 for m in range(k))) for j in range(2 ** n)]
                     for i in range(2 ** n)])


def unsplit_beside_controls(k):
    """One comparison that stays in the entry beside k − 1 controls that leave it."""
    condition = ' * '.join([f'[parity(i & j & {1 << k}) == 0]'] + [f'[bit(j, {m}) == 1]' for m in range(k - 1)])
    return f'param n >= {k + 1}\n[| {condition} | i, j : Qubits n |]'


def unsplit_beside_controls_matrix(k, n):
    def entry(i, j):
        return parity(i & j & (1 << k)) == 0 and all(bit(j, m) for m in range(k - 1))
    return np.array([[entry(i, j) for j in range(2 ** n)] for i in range(2 ** n)], dtype=complex)


@pytest.mark.parametrize('extent,position', ((2, 0), (2, 1), (3, 1), (8, 2), (8, 3), (9, 3)))
@pytest.mark.parametrize('spelling,polarity', (
    ('[bit(i, {position}) == 1]', 1),
    ('[0 != bit(j, {position})]', 1),
    ('1 - [bit(i, {position}) == 1]', 0),
))
def test_a_bit_comparison_uses_the_actual_range(extent, position, spelling, polarity):
    guard = spelling.format(position=position)
    source = f'[| [i == j] * ({guard}) | i, j : Range {extent} |]'
    if position >= (extent - 1).bit_length():
        result = report(source, {})
        assert not result['frontier']
        assert any(obligation['code'] == 'position' and obligation['state'] == 'witnessed'
                   for obligation in result['obligations']['obligations'])
    else:
        expected = np.diag([bit(i, position) == polarity for i in range(extent)])
        circuits_match(source, {}, expected)


# The families whose work the ledger records, including comparisons that read both sides.
FAMILIES = {'controls': (controls, controls_matrix), 'aligned': (aligned, aligned_matrix),
            'checks': (checks, checks_matrix), 'unsplit': (unsplit, unsplit_matrix), 'allboth': (allboth, None),
            'half': (half, None)}
# The levels of each kind, simulated.
SIMULATED = {**{name: f for name, f in FAMILIES.items() if f[1] is not None}, 'rows': (row_controls, row_controls_matrix), 'both sides': (both_sides, both_sides_matrix),
             'mixed': (mixed, mixed_matrix),
             'unsplit beside controls': (unsplit_beside_controls, unsplit_beside_controls_matrix)}

# The least-α result of each program with several comparisons in one entry, exact at its size: (sizes, alpha, R),
# each efficient. The copies gave the first three; a narrowing to one comparison lost them. The NOT with four controls
# had R 8 from the copies (three controls one table, the fourth opened, 102 qubits); with each control a level of its
# own, opened or not, it has R 0 (104 qubits).
SEVERAL = {
    'diagonal': ({'n': SIZE}, '1', '0'),
    'parities': ({'n': SIZE}, str(2 ** SIZE), '0'),
    'checkerboards': ({'n': SIZE}, str(2 ** SIZE), '0'),
    'controls': ({'n': SIZE}, '1', '0'),
}

# Entries with a comparison of both sides, with the two baseline headlines at n = 100.
# (headline, efficient, alpha, T, R, qubits) for the least α and the least α·(T + R). With a level of both sides each
# lost a member that opened some comparisons and kept the others as brackets (a table, a map, a Kronecker factor),
# and the nesting of the levels followed the order of the factors (S04 and its swap). Each with its own parameter line.
A = 2 ** SIZE
BOTH_SIDES = {
    'S04': ('param n >= 2\n[| [parity(i) == parity(j)] * [(i + j) mod 2 == 1] | i, j : Qubits n |]',
            [('least α', True, A, 8032, 0, 505), ('least α·(T + R)', True, 2 * A, 3224, 0, 307)]),
    'S04 swapped': ('param n >= 2\n[| [(i + j) mod 2 == 1] * [parity(i) == parity(j)] | i, j : Qubits n |]',
                    [('least α', True, A, 8032, 0, 505), ('least α·(T + R)', True, 2 * A, 3224, 0, 307)]),
    'S06': ('param n >= 2\n[| [parity(i) != parity(j)] * [bit(i, 1) != bit(j, 1)] | i, j : Qubits n |]',
            [('both', True, 4 * A, 2480, 0, 414)]),
    'S08': ('param n >= 2\n[| [(-1)^i == (-1)^j] * [(-1)^bit(i, 1) == (-1)^bit(j, 1)] | i, j : Qubits n |]',
            [('both', True, 3 * A, 2472, 40, 512)]),
    'S28': ('param n >= 3\n[| [parity(i & 5) == parity(j & 3)] * [parity(i & 2) == 1] * [parity(j & 4) != 0] | i, j : Qubits n |]',
            [('least α', True, A, 1600, 0, 306), ('least α·(T + R)', True, 2 * A, 0, 0, 304)]),
    'S31': ('param n >= 3\n[| [bit(i, 0) == bit(j, 0)] * [bit(i, 1) == bit(j, 1)] * [bit(i, 2) != bit(j, 2)] | i, j : Qubits n |]',
            [('least α', True, 4 * A, 2432, 32, 508), ('least α·(T + R)', True, 8 * A, 0, 16, 303)]),
    # The dense factors selected under control save 24 T gates at the same α, R and qubits.
    'S32': ('param n >= 3\n[| [bit(i, 0) == 1] * [bit(j, 0) == 0] * [parity(i) == parity(j)] * [bit(i, 1) != bit(j, 1)] '
            '* [(-1)^bit(i, 2) == (-1)^bit(j, 2)] | i, j : Qubits n |]', [('both', True, 6 * A, 2512, 72, 518)]),
    'S44': ('param n >= 2\n[| [parity(i.1) == parity(j.1)] * [bit(i.2, 0) == bit(j.2, 0)] * [bit(i.1, 0) == 1] '
            '| i, j : Qubits n * Qubits 2 |]', [('both', True, 2 * A, 1624, 0, 308)]),
}

# Entries spelled with their factors in two orders, each the same frontier: one with comparisons of both sides only,
# one beside one-sided ones, and three one-sided (levels): S04, S05, S13, I02, S02.
PERMUTED = {
    'S04': ('[| [parity(i) == parity(j)] * [(i + j) mod 2 == 1] | i, j : Qubits n |]',
            '[| [(i + j) mod 2 == 1] * [parity(i) == parity(j)] | i, j : Qubits n |]'),
    'S05': ('[| [bit(i, 0) == 1] * [bit(j, 1) == 0] * [parity(i & 6) == parity(j & 6)] * [i == j xor 1] '
            '| i, j : Qubits n |]',
            '[| [i == j xor 1] * [parity(i & 6) == parity(j & 6)] * [bit(j, 1) == 0] * [bit(i, 0) == 1] '
            '| i, j : Qubits n |]'),
    'S13': ('[| [i == j] * [bit(i, 0) == 1] * [parity(i) == 0] * [bit(i, 2) == bit(i, 1)] | i, j : Qubits n |]',
            '[| [bit(i, 2) == bit(i, 1)] * [parity(i) == 0] * [i == j] * [bit(i, 0) == 1] | i, j : Qubits n |]'),
    'I02': ('[| [bit(i, 0) == 1] * [bit(i, 1) == 1] * [bit(j, 2) == 1] * [bit(j, 3) == 0] * [i == j xor 16] '
            '| i, j : Qubits n |]',
            '[| [i == j xor 16] * [bit(j, 3) == 0] * [bit(i, 1) == 1] * [bit(j, 2) == 1] * [bit(i, 0) == 1] '
            '| i, j : Qubits n |]'),
    'S02': ('[| [bit(j, 0) == 1] * [bit(j, 1) == 1] * [bit(j, 2) == 0] * [i == j xor 8] | i, j : Qubits n |]',
            '[| [bit(j, 2) == 0] * [i == j xor 8] * [bit(j, 1) == 1] * [bit(j, 0) == 1] | i, j : Qubits n |]'),
}

# Entries with comparisons of both sides at k = 32: the steps of their compile before the levels, and the most qubits
# of a frontier member (the levels of both sides made members of 13,500,545 qubits and a compile that did not finish).
BEFORE_AT_32 = {'allboth': (4091029, 540), 'half': (2749199, 511)}
# A wall bound far above the before's (under 10 seconds): only a runaway trips it.


@functools.cache
def reports_with_and_without(family, k, size=SIZE):
    """The compile of the family's entry with k comparisons at n = size, with the rule and without it."""
    source = FAMILIES[family][0](k)
    return report(source, {'n': size}), report(source, {'n': size}, without=['bracket signs'])


def added_steps(family, k, size=SIZE):
    """The meter's steps the rule adds, as EARLIER_ADDED_STEPS records them."""
    with_move, without = reports_with_and_without(family, k, size)
    return with_move['work']['steps'] - without['work']['steps']


def added_work(family, k, size=SIZE):
    """The work the rule adds (tests/work_measure.py: the compiler's count in the measure build), which the growth
    orders read."""
    with_move, without = reports_with_and_without(family, k, size)
    return work(with_move) - work(without)


def ledger():
    return {row['family']: row for row in E.read_rows(LEDGER)}


@pytest.mark.parametrize('family', FAMILIES)
def test_the_work_the_move_adds_grows_as_the_ledger_records(family):
    row = ledger()[family]
    steps = [(k, added_work(family, k)) for k in COUNTS]
    order = growth_targets.slope(steps)
    shown = (f"steps {' '.join(str(s) for _, s in steps)} at k = {' '.join(map(str, COUNTS))}: order {order}, "
             f"{growth_targets.order(steps)} over the upper half")
    assert steps[0][1] > 0, f'{family}: the rule no longer opens the one comparison: {shown}'
    linear = growth_targets.order(steps) <= 1 + growth.ORDER_SLACK
    if row['growth'] == 'linear':
        assert linear, f'{family}: the work grows faster than the entry where it was linear: {shown}'
    else:
        assert not linear, (f'{family} grows linearly now ({row["fault"]} fixed?): {shown}; record it linear in '
                            f'{LEDGER.name}')
    recorded = float(row['order'])
    assert order <= recorded + growth.ORDER_SLACK, (f'{family} grows worse than {LEDGER.name} records ({recorded}): '
                                                    f'{shown}')
    assert order >= recorded - growth.ORDER_SLACK, (f'{family} grows less than {LEDGER.name} records ({recorded}): '
                                                    f'{shown}; update its row')


def test_the_ledger_records_every_family_and_names_a_known_fault():
    faults = {row['fault'] for row in E.read_rows(FAULTS)}
    assert sorted(ledger()) == sorted(FAMILIES)
    for row in ledger().values():
        assert row['growth'] in ('linear', 'faster'), row
        assert (row['fault'] == '-') == (row['growth'] == 'linear'), row
        assert row['fault'] == '-' or row['fault'] in faults, row


GROWTH_COUNTS = (*COUNTS, 64)
LINEAR_WORK_ORDER = growth_targets.LINEAR_ORDER
# The steps bracket signs added at each rung of GROWTH_COUNTS, n = 100, when each alternative
# was a copy of the entry with its own normal form: no rung may take more.
EARLIER_ADDED_STEPS = {
    'allboth': (4161, 11140, 93151, 88368, 368064, 1510785, 6125527),
    'controls': (1658, 3422, 12051, 24514, 51705, 104134, 208910),
    'half': (3588, 17686, 60805, 273801, 616554, 2197860, 8561465),
}
# The register widths n (N = 2^n) along which an entry of eight comparisons is compiled, through N = 2^100.
WIDTHS = (10, 25, 50, 100)


@pytest.mark.parametrize('family', EARLIER_ADDED_STEPS)
def test_bracket_signs_adds_no_more_work_at_any_rung(family):
    for count, earlier in zip(GROWTH_COUNTS, EARLIER_ADDED_STEPS[family]):
        steps = added_steps(family, count)
        assert steps <= earlier, (family, count, steps, earlier)


# The ladder of the growth orders: GROWTH_COUNTS and 128 comparisons, in a register past every rung (n = 200, flat in N
# by test_bracket_signs_work_is_flat_in_the_size).
LADDER = (*GROWTH_COUNTS, 128)
LADDER_SIZE = 200
# The top of the ladder: its last three rungs, where growth cannot hide behind a costly low rung (half's alternatives
# at eight comparisons cost more than at sixteen, which pulls an order over the upper half down).
TOP = LADDER[-3:]


def ladder_steps(family, last):
    return [(count, added_work(family, count, LADDER_SIZE)) for count in LADDER if count <= last]


@pytest.mark.parametrize('last', (32, 64, 128))
@pytest.mark.parametrize('family', ('allboth', 'controls', 'half'))
def test_bracket_signs_work_grows_at_most_linearly(family, last):
    """At the default budgets, through 32, 64 and 128 comparisons, by the order over the upper half of the rungs."""
    steps = ladder_steps(family, last)
    assert steps[0][1] > 0, steps
    # allboth: by the order of the increments, not of the work: a negative constant beside a small linear
    # term reads as growth on the log-log slope (130 k - 270 scores 1.126).
    measure = growth_targets.order_of_increments if family == 'allboth' else growth_targets.order
    order = measure(steps)
    assert order is not None and order <= LINEAR_WORK_ORDER, (family, steps, order)


@pytest.mark.parametrize('family', ('allboth', 'controls', 'half'))
def test_bracket_signs_work_is_linear_at_the_top_of_the_ladder(family):
    """From 32 to 64 to 128 comparisons: the order over the top three rungs, and the last doubling's own, are linear."""
    steps = [point for point in ladder_steps(family, TOP[-1]) if point[0] in TOP]
    top = growth_targets.slope(steps)
    last = growth_targets.slope(steps[-2:])
    assert top is not None and top <= LINEAR_WORK_ORDER, (family, steps, top)
    assert last is not None and last <= LINEAR_WORK_ORDER, (family, steps, last)


@pytest.mark.parametrize('family', ('allboth', 'controls', 'half'))
def test_bracket_signs_work_is_flat_in_the_size(family):
    """Eight comparisons at N = 2^10 through 2^100: the work the rule adds does not grow with N."""
    steps = [(width, added_work(family, 8, width)) for width in WIDTHS]
    order = growth_targets.order(steps)
    assert order is not None and order <= growth.ORDER_SLACK, (family, steps, order)


def test_the_certificate_works_at_most_linearly_in_the_formulas_it_reads():
    """The σ₁ certificate on `half` through 128 comparisons, n = 200: its work grows no faster than the formulas the
    compile holds (work.formulaSize), by the order over the upper half of the rungs. Its work is its stage's count
    (reporting the frontier) in the measure build, and elsewhere the compile's steps, among them a step for each node
    a push reads, each tuple it tries and each piece of a vector's key (CertifierApply.cpp's charged). Its pushes of a
    witness through each class tried every tuple of values of the small row components, the rows of an index map from
    the register to the bits the comparisons read (2^(k/2) of them), and each tuple wrote out every component's value
    as a text key; every such push failed at the first tuple (a large column left with no large row to pair), and a
    failure was not kept, so each class below was pushed again for every class above it: 7 times the work per
    doubling. The shapes now decline such a push before any tuple, a failure that read no push still being made is
    kept, and the readings are keyed by the values themselves (CertifierApply.cpp, CertifierProduct.cpp)."""
    stage, size = [], []
    for count in (16, 32, 64, 128):
        compiled = reports_with_and_without('half', count, LADDER_SIZE)[0]
        stage.append((count, stage_work(compiled, 'reporting the frontier')))
        size.append((count, compiled['work']['formulaSize']))
    order = growth_targets.order(stage)
    assert order is not None and order <= growth_targets.order(size) + growth.ORDER_SLACK, (stage, size, order)


def test_index_map_extraction_memory_grows_at_most_linearly():
    held = [(count, report(allboth(count), {"n": SIZE}, without=["bracket signs"])["work"]["held"])
            for count in GROWTH_COUNTS]
    order = growth_targets.order(held)
    assert order is not None and order <= LINEAR_WORK_ORDER, (held, order)


def test_a_not_with_64_controls_compiles():
    """64 comparisons in one entry: the copies passed the default work budget (10^7 steps); the levels do not."""
    least = report(controls(64), {'n': SIZE})['frontier'][0]
    assert (least['efficient'], least['alpha']['at'][0]) == (True, '1'), least['realization']


@pytest.mark.parametrize('name', SEVERAL)
def test_an_entry_with_several_comparisons_keeps_its_result(name):
    sizes, alpha, rotations = SEVERAL[name]
    source = (ROOT / 'tests' / 'programs' / 'rules' / f'bracket-signs-several-{name}.mb').read_text()
    least = report(source, sizes)['frontier'][0]
    assert least['headline'] in ('both', 'least α'), least['headline']
    assert (least['efficient'], least['alpha']['at'][0], least['r']['at'][0]) == (True, alpha, rotations), \
        least['realization']


def frontier_numbers(source):
    """Each frontier member's headline, efficiency, alpha, T, R and qubits at n = SIZE."""
    def at(field):
        return int(field['at'][0])
    return [(m.get('headline') or '-', m['efficient'], at(m['alpha']), at(m['t']), at(m['r']), at(m['qubits']))
            for m in report(source, {'n': SIZE})['frontier']]


@pytest.mark.parametrize('name', BOTH_SIDES)
def test_an_entry_with_a_comparison_of_both_sides_keeps_its_headlines(name):
    source, heads = BOTH_SIDES[name]
    got = frontier_numbers(source)
    for label, efficient, *costs in heads:
        assert any((candidate_efficient or not efficient) and
                   all(new <= old for new, old in zip(candidate_costs, costs, strict=True))
                   for _, candidate_efficient, *candidate_costs in got), (label, costs, got)


@pytest.mark.parametrize('name', PERMUTED)
def test_the_order_of_an_entrys_factors_does_not_change_its_frontier(name):
    first, second = PERMUTED[name]
    assert frontier_numbers(f'param n >= 5\n{first}') == frontier_numbers(f'param n >= 5\n{second}')


@pytest.mark.parametrize('family', BEFORE_AT_32)
def test_entries_of_both_sides_compile_in_the_work_they_took_before(family):
    steps, qubits = BEFORE_AT_32[family]
    rep = report(FAMILIES[family][0](32), {'n': SIZE})
    most = max(int(m['qubits']['at'][0]) for m in rep['frontier'])
    assert rep['work']['steps'] <= steps * (1 + growth.ORDER_SLACK / 10), rep['work']['steps']
    assert most <= 2 * qubits, most


@pytest.mark.parametrize('count', [1, 2, 3, 4])
@pytest.mark.parametrize('family', SIMULATED)
def test_bracket_signs_entries_simulate_as_their_matrices(family, count):
    make, matrix = SIMULATED[family]
    circuits_match(make(count), {'n': count + 1}, matrix(count, count + 1), frontier='')
