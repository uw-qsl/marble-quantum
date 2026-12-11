"""A program with k operands in one list compiles with work that grows with k, never with what the operands' values
multiply out to (at most linear in the program's own size where nothing but the program grows): a sum, a
product and a Kronecker product of k written operands and k copies of one block multiplied, through 4,096 operands, and
(i + 1)^k for k = 64 to 4,096 written as log2(k) levels of squares.

Selection joins the operands of a ⊗ or a @ left to right, so a ⊗ of k factors is priced through k prefixes, each a
realization of its own. Making each prefix's inventory by copying its prefix's gate groups and keying them all
again (Inventory.cpp's sequence), and reading every axis of its shape again for each prefix's width (Combinators.cpp's
widthOf), would be k prefixes of up to k groups and axes each, quadratic (a ⊗ of 4,096 phase gates: 4.0G of the measure
build's count, 3.3 times the work of 2,048). Instead a realization's registers are composed from its parts' once per
node, its gate groups are gathered in one pass where a whole inventory is asked (a headline's price check), and a ⊗'s
width is its parts' summed when it is made. And a rule that reads one of k equal operands without its position recorded
would record the read at all k of them, again at each read (OperandReads.cpp): k copies of one block would take k^2; a
read records them once.

Each family compiles at k = 512, 1,024, 2,048 and 4,096 (nested squares at k = 64, 256, 1,024 and 4,096). The work is
work_measure's (the measure build's count of MARBLE's own code that ran, else the meter's steps); its growth order over
the upper half of the ladder (growth_targets.order) is at most LINEAR, and for nested squares, whose source grows with
log k only, at most POLYLOG (polylog in k); both bounds are read from the tests that own them (test_bracket_signs_work's
LINEAR_WORK_ORDER, test_growth_orders' FLAT). Each rung keeps a result, with the matrix's alpha where it is known in
closed form. Counts only, never time.

Where each family bites: the meter charges neither an operand read nor a copied gate group, so in a build without the
measure preset (work = the meter's steps) `copies` takes the same steps with or without the change above (1,261 to
6,360, order 0.88) and only `kron` would fail without it (order 1.15). The measure build's count sees both (without it:
kron 1.71, copies 1.15): run this file with MARBLE_NATIVE set to the measure build's extension to guard the operand
reads.

What is not linear, each a strict expected failure naming its cause:
- a ⊗ past 4,096 factors in the measure build's count: each of its k prefixes is a realization with a type of its own,
  made by one concat of all the prefix's axes and keyed whole when the type is uniqued (SelectionNodes.cpp's
  kronShape), k^2/2 axis visits in all (about 5.7 k^2 of the count beside 220K k: order 1.07 to 4,096, 1.13 to 8,192);
  the meter's steps charge none of it, so in other builds the longer ladder is linear and passes;
- k distinct blocks diag(1, 1) / (n + m) under ⊗, + and @: the exact layer multiplies the k distinct factors
  1 / (n + m) of the alpha one at a time, each product reduced (math/lib/Canonical.cpp's Canonicalizer::product_of),
  order 2 and more in every build."""
import functools
import math

import pytest

import growth_targets
from simulated import report
import work_measure

from test_bracket_signs_work import LINEAR_WORK_ORDER as LINEAR
from test_growth_orders import FLAT as POLYLOG

LADDER = (512, 1024, 2048, 4096)
POWERS = (64, 256, 1024, 4096)  # nested squares: (i + 1)^k written as log2(k) levels
LONG_KRON = (1024, 2048, 4096, 8192)  # a ⊗ past the ladder's top, where its prefixes' types show in the count
QUOTIENTS = (64, 128, 256, 512)


def phase_gate(m):
    """A written operand of its own: the phase gate diag(1, e^(2 pi i / (m + 3))), alpha 1."""
    return f'[| [i == j] * phase(i, {m + 3}) | i, j : Qubits 1 |]'


def quotient(m):
    """A written operand of its own whose entries are a value of the parameter: diag(1, 1) / (n + m + 1)."""
    return f'[| [i == j] / (n + {m + 1}) | i, j : Qubits 1 |]'


def written(operator, k, operand=phase_gate):
    return 'param n >= 1\n' + f' {operator} '.join(operand(m) for m in range(k)) + '\n'


def nested_squares(k):
    base = '(i + 1)'
    for _ in range(k.bit_length() - 1):
        base = f'({base})^2'
    return f'param n\n[| [i == j] * {base} | i, j : Qubits n |]\n'


SHIFT = 'def S = [| [i == (j + 1) mod 2^n] | i, j : Qubits n |]\n'
FAMILIES = {  # each family's sizes and the most growth order its work may have
    'sum': (LADDER, LINEAR, lambda k: written('+', k)),
    'product': (LADDER, LINEAR, lambda k: written('@', k)),
    'kron': (LADDER, LINEAR, lambda k: written('kron', k)),
    'copies': (LADDER, LINEAR, lambda k: 'param n >= 1\n' + SHIFT + ' @ '.join(['S'] * k) + '\n'),
    'nested squares': (POWERS, POLYLOG, nested_squares),
}
QUOTIENT_LISTS = {'kron': 'kron', 'sum': '+', 'product': '@'}
POINT = {'n': 3}


@functools.cache
def compiled(family, size):
    return report(FAMILIES[family][2](size), POINT)


def growth(family, sizes):
    work = []
    for size in sizes:
        result = compiled(family, size)
        assert result['frontier'], (family, size)
        work.append((size, work_measure.work(result)))
    return work, growth_targets.order(work)


def least_alpha(result):
    return min(float(member['alpha']['decimal'][0]) for member in result['frontier'])


@pytest.mark.parametrize('family', FAMILIES)
def test_a_long_operand_list_compiles_in_work_linear_in_its_length(family):
    sizes, most, _ = FAMILIES[family]
    work, order = growth(family, sizes)
    assert order is not None and order <= most, (family, work, order)


@pytest.mark.xfail(work_measure.COMPILER_COUNTS, strict=True, raises=AssertionError,
                   reason="each of a ⊗'s k prefixes has a type of its own, made by a concat of all its axes and keyed "
                          'whole (SelectionNodes.cpp kronShape): k^2/2 axis visits, which the meter does not charge')
def test_a_kronecker_product_past_the_ladder_stays_linear():
    work, order = growth('kron', LONG_KRON)
    assert order is not None and order <= LINEAR, (work, order)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="the exact layer multiplies the alpha's k distinct factors 1 / (n + m) one at a time, each "
                          "product reduced (math/lib/Canonical.cpp's Canonicalizer::product_of)")
@pytest.mark.parametrize('operation', QUOTIENT_LISTS)
def test_a_list_of_distinct_quotients_compiles_in_work_linear_in_its_length(operation):
    work = [(k, work_measure.work(report(written(QUOTIENT_LISTS[operation], k, quotient), POINT))) for k in QUOTIENTS]
    order = growth_targets.order(work)
    assert order is not None and order <= LINEAR, (operation, work, order)


@pytest.mark.parametrize('family', ['product', 'kron', 'copies'])
def test_a_product_of_unitaries_keeps_alpha_one(family):
    """The phase gates' product and ⊗, and a shift's powers, are unitary: the least alpha is 1 at every rung."""
    for size in FAMILIES[family][0]:
        assert least_alpha(compiled(family, size)) == pytest.approx(1), (family, size)


def test_a_sum_of_phase_gates_keeps_its_largest_entry():
    """The sum of k phase gates is diag(k, a sum of phases): its alpha is at least k, its largest entry."""
    for k in LADDER:
        assert least_alpha(compiled('sum', k)) >= k * (1 - 1e-9), k


def test_nested_squares_keep_the_powers_value():
    """((i + 1)^2)^... log2(k) levels deep is (i + 1)^k: on Qubits 3 its alpha is 8^k, read by its exponent."""
    for k in POWERS:
        decimal = compiled('nested squares', k)['frontier'][0]['alpha']['decimal'][0]
        mantissa, _, exponent = decimal.partition('e')
        log10 = math.log10(float(mantissa)) + int(exponent or 0)
        assert log10 == pytest.approx(k * math.log10(8), rel=1e-9), (k, decimal)
