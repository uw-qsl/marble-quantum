"""Among results equal in α, α·cost and qubits, exact counts come before upper bounds.

The ladder: certified efficiency, the headline's own measure, α, α·cost, qubits, exact counts, fewest gates, content. A
general rung: it reads only what each result's counts claim (countsAre), never which construction made it. The tables
below tie a table construction (exact counts) with the per-value loader (counts bounded) in every judged cost; the class
is every such tie, so the property is checked over the whole frontier of each program."""
import json
from decimal import Decimal

import pytest

from marble_quantum._native import compiler

PROGRAM = '''marble.program "" {
    marble.table @vel : index ["3"] = ["1", "-1", "0"]
    marble.table @w : scalar ["3"] = ["1 / 4", "1 / 4", "1"]
    marble.table @u : scalar ["5"] = ["1 / 2", "-1", "3 / 4", "2", "1"]
    %0 = marble.comp "a", "b" (#marble.scalar<"WEIGHT">) : !marble.matrix<[SHAPE], [SHAPE]>
    marble.return %0 : !marble.matrix<[SHAPE], [SHAPE]>
  }'''
TABLES = [
    ('[$a == $b] * @w{$a}', '"3"'),
    ('[$a == $b] * @w{$a} * @vel[$a]', '"3"'),
    ('[$a == $b] * @vel[$b] * -3', '"3"'),
    ('[$a == $b] * @u{$a}', '"5"'),
    ('[($a.1, $a.2) == ($b.1, $b.2)] * @w{$a.1} * @w{$a.2}', '"3", "3"'),
    ('[($a.1, $a.2, $a.3) == ($b.1, $b.2, $b.3)] * @w{$a.1} * @w{$a.2} * @w{$a.3}', '"3", "3", "3"'),
]


def judged(member):
    alpha = Decimal(member['alpha']['decimal'][0])
    return alpha, alpha * (int(member['t']['at'][0]) + int(member['r']['at'][0])), int(member['qubits']['at'][0])


@pytest.mark.parametrize('weight, shape', TABLES)
def test_a_headline_tied_with_an_exact_count_has_an_exact_count(weight, shape):
    text, *_ = compiler.compile(PROGRAM.replace('WEIGHT', weight).replace('SHAPE', shape), {}, {}, False, False, False)
    frontier = json.loads(text)['frontier']
    heads = [member for member in frontier if member['headline']]
    assert heads
    for head in heads:
        tied = [m for m in frontier if judged(m) == judged(head) and m['efficient'] == head['efficient']]
        if any(m['countsAre'][0] == 'exact' for m in tied):
            assert head['countsAre'][0] == 'exact', (head['realization'], [m['realization'] for m in tied])
