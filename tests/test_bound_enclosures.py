"""A report's bound enclosure ("ball": "[lo, hi]"), read as two decimals, holds the bound's exact value: each end is an
end of a certified binary64 enclosure, rounded outward (the lower end down, the upper end up) to the digits written.
Rounding each end to nearest wrote [0.49999904632568359, 0.49999904632568359] for 524287/1048576, which is
0.49999904632568359375, and [9.9999999999999988e+29, 1e+30] for 10^30 + 1.
The lower bound's ball is the certificate's (Certify/Facts.cpp), the upper bound's a result's α (Compile/Frontier.cpp)."""
from fractions import Fraction

import pytest

from selection_coverage import compiled

# A dyadic with more digits than a double's text shows, a number past 2^53, values no double holds, exact ones.
CONSTANTS = ('524287/1048576', '1000000000000000000000000000001', '1/3', '0.1', '1/1000000000000000000000000000000',
             '1/2', '3')


@pytest.mark.parametrize('constant', CONSTANTS)
def test_a_bounds_printed_enclosure_holds_its_exact_value(constant):
    report = compiled(f'[| {constant} * (if i == j then 1 else 0) | i, j : Qubits 1 |]')
    checked = 0
    for member in report['frontier']:
        for side in ('lo', 'hi'):
            ball, at = member[side]['ball'][0], member[side]['at'][0]
            assert ball != 'unknown' and at == str(Fraction(constant)), (side, member[side])
            low, high = map(Fraction, ball.removeprefix('[').removesuffix(']').split(', '))
            assert low <= Fraction(at) <= high, (side, ball, at)
            checked += 1
    assert checked >= 2
