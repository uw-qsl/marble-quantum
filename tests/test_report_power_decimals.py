"""Count work and verify the digits of powers in each field of a scalar matrix's report."""
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from decimal_cases import check_decimal, power_cases, scalar_program
from qasm_sim import block
import work_measure


@pytest.mark.parametrize('family', ['square', 'halves', 'positive', 'fractional', 'near-one', 'product',
                                    'exp', 'large-rational', 'tiny-rational'])
def test_power_report_digits_and_work(family):
    work = []
    for k, expression, enclosure in power_cases(family):
        if k == 300 and family in ('square', 'halves'):
            source = Path(__file__).parent / 'programs' / 'exactness' / f'report-power-{family}.mb'
            program = marble.check_file(source)
        else:
            program = marble.check_source(scalar_program(expression))
        raw, files, diagnostics, failed = compiler.compile(core_mlir.program(program), {}, {}, False, False, True)
        assert not failed, diagnostics
        report = json.loads(raw)
        work.append(work_measure.work(report))
        assert report['frontier'] and files
        for member in report['frontier']:
            for field, direction in [('alpha', 'nearest'), ('lo', 'down'), ('hi', 'up')]:
                check_decimal(member[field]['decimal'][0], enclosure, direction)
            for field, direction in [('low', 'down'), ('high', 'up')]:
                check_decimal(member['ratio'][field][0], (Fraction(1), Fraction(1)), direction)
        # The denotation divided by its norm is I. Check every column even at scales where
        # multiplying two binary64 values in an SVD of the unnormalized matrix would overflow.
        for _, qasm in files:
            observed = block(qasm)
            np.testing.assert_allclose(observed, np.eye(2), rtol=0, atol=1e-14)
            assert abs(np.linalg.svd(observed, compute_uv=False)[0] - 1) < 1e-14
    assert max(work) <= 2 * min(work), work
