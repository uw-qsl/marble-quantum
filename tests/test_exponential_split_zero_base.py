"""A power whose base is 0 by value is never split across a group that can be negative, however the 0 is written.

base^(a + b) = base^a * base^b needs base != 0 when a group can be negative (0^(-j) is a division by zero). The rule
must read the base's value, not its spelling: (1 - 1), (1/2 - 1/2) and ((2 - 2) * 7) are 0 as surely as 0 is. Each
matrix below is derived by hand (0^0 = 1, 0^m = 0 for m >= 1); none reads the compiler's denotation as its oracle."""
import json

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
import numpy as np
import pytest
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir, core_mlir_read
from qasm_exact import settled, value
from qasm_sim import block

ZERO_SPELLINGS = ['(1 - 1)', '(1/2 - 1/2)', '((2 - 2) * 7)']


def _alpha(report, circuit):
    mark = circuit['headline']
    member = report['frontier'][int(mark.split()[1])] if mark.startswith('frontier ') else \
        next(m for m in report['frontier'] if m['headline'] in (mark, 'both'))
    instead = circuit.get('writtenInstead')
    return float(complex(settled(lambda: value(instead['alphaExact'] if instead else
                                              member['alpha']['at'][circuit['target']]))).real)


@pytest.mark.parametrize('zero', ZERO_SPELLINGS)
def test_a_zero_base_not_spelled_zero_is_never_split_across_a_negative_group(zero):
    # 0^(i - j) * [i >= j] is the identity: 1 on the diagonal (0^0), 0 below it (0^m, m >= 1)
    program = f'[| {zero}^(i - j) * [i >= j] | i, j : Range 3 |]'
    text, _ = compiler.apply_rule(core_mlir.program(marble.check_source(program)), 'exponential split')
    got = np.array(marble.evaluate_with_doubles(core_mlir_read.read(text, '<rule>'), {}, {}).matrix, dtype=complex)
    assert np.allclose(got, np.eye(3)), (zero, got.real.tolist())


@pytest.mark.parametrize('zero', ZERO_SPELLINGS)
def test_every_circuit_of_a_zero_base_power_is_its_matrix(zero):
    n = 4
    program = f'param N >= 2\n[| {zero}^(i - j) * [i >= j] + [i == j + 1] | i, j : Range N |]'
    want = np.array([[int(i == j) + int(i == j + 1) for j in range(n)] for i in range(n)], dtype=complex)
    raw, files, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_source(program)),
                                                       {'N': [str(n)]}, {}, frontier='⟨')
    assert not failed, diagnostics
    report, texts = json.loads(raw), dict(files)
    for circuit in (c for c in report['circuits'] if c['file']):
        got = _alpha(report, circuit) * block(texts[circuit['file']])
        assert np.abs(got - want).max() < 1e-7, (zero, circuit['headline'])
