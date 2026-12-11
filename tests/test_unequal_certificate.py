"""The Ritz certificate for a constant diagonal and constant off-diagonal."""
from decimal import Decimal

import pytest

import growth_targets
import work_measure
from test_meter_guard import certificate_at, compiled, core_of


@pytest.mark.parametrize('entry', ['[i != j]', '1 - [j == i]', '[i < j or j < i]'])
def test_a_constant_off_diagonal_certificate_finishes_as_index_bits_grow(entry):
    core, parameter = core_of(f'param N >= 2\n[| {entry} | i, j : Range N |]')
    work = []
    for bits in (4, 8, 16, 24, 29, 32, 48, 64, 80, 100):
        size = 2**bits
        report = compiled(core, parameter, [size])[0]
        certificate_warnings = [w for w in report['warnings'] if w['code'] == 'certificate']
        assert not certificate_warnings, (bits, entry, certificate_warnings)
        proof = certificate_at(report['frontier'][0], 0)
        norm = Decimal(size - 1)
        lower = Decimal(proof['lo']['decimal'])
        upper = Decimal(proof['hi']['decimal'])
        # The eigenvalues of J-I are N-1 on the vector of ones and -1 on its orthogonal complement.
        assert norm * Decimal('0.999999999') <= lower <= norm <= upper, (bits, proof)
        work.append((bits, work_measure.work(report)))
    assert growth_targets.slope(work[len(work) // 2:]) <= 2.22, work

