"""Loader angles agree with the independently read OpenQASM and the diagonal they encode."""
import json
import math
import re

import numpy as np
import pytest

import frontier_soundness as F
import qasm_count
import qasm_sparse


def check_diagonal(literals, wanted):
    source = (f'table values : Range 4 -> Value = ({", ".join(literals)})\n'
              '[| [i == j] * values[i] | i, j : Range 4 |]')
    core = F.core_mlir.program(F.marble.check_source(source))
    text, files, diagnostics, failed = F.compiler.compile(core)
    report = json.loads(text)
    assert not failed, diagnostics
    assert len(report['circuits']) == 1
    entry = report['circuits'][0]
    assert not entry.get('refusal'), entry.get('refusal')
    assert len(files) == 2
    member = report['frontier'][F.member_place(entry['headline'], report['frontier'])]
    priced, _, diagnostics, failed = F.compiler.compile(core, lower=False)
    assert not failed, diagnostics
    priced_frontier = json.loads(priced)['frontier']
    lemma = priced_frontier[F.member_place(entry['headline'], priced_frontier)]
    assert member['realization'] == lemma['realization'] == 'diagonal⟨table⟩'
    for key in ('t', 'r', 'gates', 'qubits'):
        assert int(member[key]['at'][0]) == entry['afterPasses'][key]
    alpha, slack = F.alpha_for_circuit(member, 0)
    assert slack == 0
    written = dict(files)
    for key, t in [('file', entry['afterPasses']['t']), ('unitaryFile', entry['unitaryT'])]:
        qasm = written[entry[key]]
        assert qasm_count.count(qasm) == (t, entry['afterPasses']['r'])
        tolerance = 128 * F.EPS * (entry['gates'] + 1) * alpha
        np.testing.assert_allclose(alpha * qasm_sparse.block(qasm), np.diag(wanted), rtol=0, atol=tolerance)
    return lemma, entry, written.values()


@pytest.mark.parametrize('scale, sign, permute', [(1, 1, False), (3, -1, False), (7, 1, True), (2, -1, True)])
def test_diagonal_quarter_angles_are_counted_where_they_cancel(scale, sign, permute):
    entries = [(2, sign), (3, sign), (1, sign), (1, 0)]
    if permute:
        entries = entries[1:] + entries[:1]
    member, entry, files = check_diagonal([f'{scale}*({r}+({i})*im)' for r, i in entries],
                                          [scale * complex(r, i) for r, i in entries])
    # The four amplitude rotations contain π/2 and ±π/4; the four phase rotations contain 0 and ±π/4.
    # Conjugation, positive scaling and affine permutations of the labels preserve these classes.
    assert member['countsAre'] == ['exact']
    assert (int(member['t']['at'][0]), int(member['r']['at'][0])) == (2, 4)
    assert (entry['t'], entry['r']) == (2, 4)
    assert all(qasm_count.count(qasm) == (2, 4) for qasm in files)


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('exponent', [40, 1060])
def test_diagonal_tiny_walsh_residual_survives_writing(sign, exponent):
    epsilon = math.ldexp(1., -exponent)
    _, _, files = check_diagonal([f'2+im+({sign})*im*(1/2)^{exponent}', '3+im', '1+im', '1'],
                                  [complex(2, 1 + sign * epsilon), 3 + 1j, 1 + 1j, 1])
    for qasm in files:
        rotations = re.findall(r'\brz\(([^()]+)\)', qasm)
        assert len(rotations) == 4
        assert float(rotations[-1]) == math.atan(2 * epsilon / (5 + sign * epsilon)) / 2

@pytest.mark.parametrize('exponent, claim', [(40, 'exact'), (1060, 'upper bounds')])
def test_a_diagonal_claim_requires_each_rotation_class(exponent, claim):
    # The sum of the four phases is π/2 + exp(2^-exponent) − 1. Near π/2 the all-plus Walsh
    # rotation writes a finite decimal even when the exact equality test cannot decide its class.
    fractions = ('1/5', '1/6', '1/15', '1/15')
    angles = [f'pi*({fraction})' for fraction in fractions]
    angles[0] += f'+ exp((1/2)^{exponent}) - 1'
    wanted = [math.pi / 5 + math.expm1(math.ldexp(1., -exponent)), math.pi / 6, math.pi / 15, math.pi / 15]
    member, _, _ = check_diagonal([f'exp(im*({angle}))' for angle in angles],
                                  [complex(math.cos(angle), math.sin(angle)) for angle in wanted])
    assert member['countsAre'] == [claim]
