"""A quotient of open powers, (2^n + 1) / (2^n - 1) times the identity, read through its series in 1/2 past the
enclosures' bits costs what reading 2^n's digits costs within them: the work at n = 4000, 2^40 and 2^100 is within twice
the work at n = 1000, whose 1,001 bits the enclosures read. The frontier is the same everywhere past them: alpha 1,
tight. (Were put() to move every rational coefficient's powers of 2 into the series' power, each order of the expansion
would hold more terms, 2,604 steps past the bits against 521 within them; only the long division's copies, whose terms
of one value must meet, move them. A value whose terms then stay apart and cancel only in their clusters is read as 0 by
every reader of its lead: tests/test_a_hidden_zero_entry.py.)"""
from decimal import Decimal

import pytest

from simulated import report

PROGRAM = 'param n >= 2\n[| ((2^n + 1) / (2^n - 1)) * [i == j] | i, j : Qubits n |]'
WITHIN_THE_BITS = 1000
PAST_THE_BITS = [4000, 2 ** 40, 2 ** 100]


@pytest.mark.parametrize('n', PAST_THE_BITS)
def test_an_open_powers_quotient_costs_what_its_digits_cost(n):
    within = report(PROGRAM, {'n': WITHIN_THE_BITS})['work']['steps']
    past = report(PROGRAM, {'n': n})
    assert past['work']['steps'] <= 2 * within, (past['work']['steps'], within)
    head = past['frontier'][0]
    assert Decimal(head['alpha']['decimal'][0]) == 1 and head['verdicts']['tight']['verdict'] == ['yes'], head
