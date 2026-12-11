"""A scalar times the identity whose divisor is 0 by its value, not by its form: y = sqrt(2^(2n + 1)) - sqrt(2) * 2^n is
0 at every n (sqrt(2^(2n + 1)) = 2^n sqrt(2)), and a division by 0 is 0 (the language's a / 0 = 0). So y / y, (y * (2^n
+ 1)) / y and z * (5 / z) with z = y / y are 0, and the matrix's sigma one is 0, derived here without the compiler: no
member's lower bound is above it, and no member is tight against a nonzero bound. An exact series divided by y's first
term would give y / y = 1, and at n = 2^40 the certificate would say lo = 5, tight, for the zero matrix."""
from decimal import Decimal

import pytest

from simulated import report

Y = '(sqrt(2^(2 * n + 1)) - sqrt(2) * 2^n)'
ENTRIES = {'y / y': f'({Y} / {Y})', 'y w / y': f'(({Y} * (2^n + 1)) / {Y})',
           'z (5 / z)': f'(({Y} / {Y}) * (5 / ({Y} / {Y})))'}
SIGMA_ONE = Decimal(0)  # each entry is 0


@pytest.mark.parametrize('n', [3, 2 ** 40, 2 ** 64, 2 ** 100])
@pytest.mark.parametrize('name', ENTRIES)
def test_no_lower_bound_is_above_the_zero_matrixs_norm(name, n):
    result = report(f'param n >= 2\n[| {ENTRIES[name]} * [i == j] | i, j : Qubits n |]', {'n': n})
    for member in result['frontier']:
        lo = member['lo']['decimal'][0]
        assert lo == 'unknown' or Decimal(lo) <= SIGMA_ONE, (member['realization'][:40], member['lo'])
