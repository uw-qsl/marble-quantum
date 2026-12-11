"""Selection's work grows with what a program asks of it, not with how close its values are. Each α priced at a size is
looked up among the earlier ones in their order by value, decided exactly (two numbers by their digits, other values by
math's enclosures and past them exactly), so values no fixed precision tells apart (past 2^53 apart by a few units, or
2^-60 apart relatively) cost a lookup each, never a comparison with each earlier value or a difference built.

Generator: the nested products U @ (U + U @ (U + ...)) at N = 2^30, whose candidates' α at that size are huge numbers
close to one another, for a rational U and for U scaled by √2 (its α no number), at three depths. The exact
expressions built grow at most about as the selection's joins of two frontiers grow (work.joinPairs, the same with or
without the lookup): over the upper half of the depths their order against the joins is at most LOOKUP_ORDER. Red
where each α is compared with every earlier one its double enclosure overlaps, building their differences (an order of
3.4 and 3.2 at depths 6 to 8)."""
import math

import pytest

import native_override  # noqa: F401
from simulated import report

BODIES = {'rational': '[i <= j]', 'scaled by sqrt(2)': 'sqrt(2) * [i <= j]'}
DEPTHS = (4, 6, 8)
SIZE = {'N': 2 ** 30}
# Linear in the joins with room for the numbers' growing length: an expression a lookup, a join a few lookups.
LOOKUP_ORDER = 1.5


def source(body, depth):
    nested = 'U @ (U + ' * depth + 'U' + ')' * depth
    return f'param N >= 2\ndef U = [| {body} | i, j : Range N |]\n{nested}\n'


@pytest.mark.parametrize('body', BODIES.values(), ids=BODIES.keys())
def test_expressions_grow_with_the_joins_not_with_how_close_the_values_are(body):
    work = [report(source(body, depth), SIZE)['work'] for depth in DEPTHS]
    (lower, upper) = work[-2:]
    order = math.log(upper['expressions'] / lower['expressions']) / math.log(upper['joinPairs'] / lower['joinPairs'])
    assert order <= LOOKUP_ORDER, (body, [(w['expressions'], w['joinPairs'], w['steps']) for w in work], order)
