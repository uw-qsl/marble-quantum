"""An exactly real value's arg is 0 or π by its decided sign (ExactExprs::arg): its file is written and its circuit,
simulated as the file writes its angle (SimulateProgram.cpp; CircuitTest.TheSimulatorRefusesAnAngleTheFileCannotWrite),
is the matrix. Each expected value derived by hand."""
import cmath
import json
import math
import re

import mpmath as mp
import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.cli import main
from marble_quantum.syntax import core_mlir


def z(*turns):
    """1 + Σ e^(2πi·p/q) for each (p, q)."""
    return 1 + sum(cmath.exp(2j * math.pi * p / q) for p, q in turns)


# by hand: z = 1 + ω₃ + ω₅³ has arg 138°, so z^k is real exactly where 138·k is a multiple of 180, k = 30m: z^(-30)
# has angle -4140° = π (mod 2π), z^30 too, z^60 angle 0; (ω₈ + ω₈⁷) = √2, (ω₈³ + ω₈⁵) = -√2
CASES = [
    ('(phase(1, 3) + phase(3, 5) + 1)^(-30)', z((1, 3), (3, 5)) ** -30),
    ('(phase(1, 3) + phase(3, 5) + 1)^30', z((1, 3), (3, 5)) ** 30),
    ('(phase(1, 3) + phase(3, 5) + 1)^(-60)', z((1, 3), (3, 5)) ** -60),
    ('(phase(1, 3) + phase(3, 5) + 1)^(-29)', z((1, 3), (3, 5)) ** -29),  # not real: its angle by its enclosure
    ('(phase(1, 3) + phase(3, 5) + 1)^(-15)', z((1, 3), (3, 5)) ** -15),
    ('(phase(1, 8) + phase(7, 8))^3', (2 ** 0.5) ** 3),
    ('(phase(3, 8) + phase(5, 8))^3', -(2 ** 0.5) ** 3),
    ('(phase(3, 8) + phase(5, 8))^2', 2.0),
    ('(phase(1, 6) + phase(5, 6) - 2)^5', (1 - 2) ** 5),  # 2 cos 60° - 2 = -1
]


@pytest.mark.parametrize('value, want', CASES, ids=[c[0] for c in CASES])
def test_a_real_power_of_roots_of_unity_has_its_sign(value, want, tmp_path, capsys):
    source = f'[| [i == j] * {value} | i, j : Range 2 |]'
    prog = marble.check_source(source)
    dense = np.asarray(marble.evaluate_with_doubles(prog, {}, {}).matrix, dtype=complex)
    assert np.allclose(np.diag(dense), [want, want], rtol=1e-9)
    report, runs, _ = compiler.simulate_columns(core_mlir.program(prog), {}, {}, [0, 1], frontier='')
    report = json.loads(report)
    for entry, run in zip(report['circuits'], runs):
        assert not entry.get('refusal'), entry['refusal']
        assert not run[3], run[3]
        alpha = float(report['frontier'][0]['alpha']['decimal'][0])
        for col, nonzeros in enumerate(run[2]):
            got = sum(amplitude for row, amplitude in nonzeros if row == col) * alpha
            assert abs(got - want) <= 1e-8 * abs(want), (got, want)
    path = tmp_path / 'p.mb'
    path.write_text(source + '\n')
    assert main(['compile', str(path), '-o', str(tmp_path / 'out')]) == 0
    err = capsys.readouterr().err
    assert 'no file written' not in err, err


@pytest.mark.parametrize('k, written', [(-30, ['pi']), (-60, []), (-4294967280, []), (-4294967250, ['pi'])])
def test_a_real_powers_angle_costs_what_its_bases_does(k, written, tmp_path, capsys):
    """arg(z^k) = k·23π/30 mod 2π, z^k real at k = 30m, negative for m odd: read from z/z̄ a root of unity, never from
    z^k, so the steps do not move with k (the literal's own limit, 2^32 − 1, bounds it here, normalization's). The
    phases the file writes: π where z^k < 0; none where z^k > 0, whose angle decided 0 is no gate."""
    steps = {}
    for exponent in (-30, k):
        path = tmp_path / f'p{abs(exponent)}.mb'
        path.write_text(f'[| [i == j] * (phase(1, 3) + phase(3, 5) + 1)^({exponent}) | i, j : Range 2 |]\n')
        out = tmp_path / f'out{abs(exponent)}'
        assert main(['compile', str(path), '-o', str(out)]) == 0, capsys.readouterr().err
        steps[exponent] = json.loads((out / 'report.json').read_text())['work']['steps']
        if exponent == k:
            assert re.findall(r'gphase\(([^)]*)\)', (out / 'program.qasm').read_text()) == written
    assert steps[k] <= 2 * steps[-30], steps


Z = '(phase(1, 3) + phase(3, 5) + 1)'


# by hand, z at 23π/30: (−1)·z^k turns 1 + 23k/30 (mod 2), √2·z^k as z^k, ω₈·z^k a quarter more, z^k·z^k as z^(2k):
# real at k = −30m for −z^k and √2·z^k, at −15m for z^k·z^k; the phases written by the turn's parity: π for an odd
# turn, none for an even one (an angle decided 0 is no gate)
@pytest.mark.parametrize('form, written', [
    (lambda k: f'-{Z}^({k})', {-30: [], -300: ['pi'], -3000: ['pi']}),
    (lambda k: f'sqrt(2) * {Z}^({k})', {-30: ['pi'], -300: [], -3000: []}),
    (lambda k: f'{Z}^({k}) * {Z}^({k})', {-30: [], -300: [], -3000: []}),
    (lambda k: f'{Z}^({k} / 2) * {Z}^({k} / 2)', {-30: ['pi'], -300: [], -3000: []}),
], ids=['neg', 'sqrt2', 'square', 'halves'])
def test_a_products_angle_is_its_factors_sum_at_the_work_of_one(form, written, tmp_path, capsys):
    """arg Π fᵢ^kᵢ = Σ kᵢ·arg fᵢ (mod 2π), each factor's angle exactly (ExactExprs::arg): the work does not move with k,
    where a product's turn would be z^k's, linear in k."""
    steps = {}
    for k, text in written.items():
        path = tmp_path / f'p{abs(k)}.mb'
        path.write_text(f'[| [i == j] * ({form(k)}) | i, j : Range 2 |]\n')
        out = tmp_path / f'out{abs(k)}'
        assert main(['compile', str(path), '-o', str(out)]) == 0, capsys.readouterr().err
        report = json.loads((out / 'report.json').read_text())
        assert not [c for c in report['circuits'] if c.get('refusal')], report['circuits']
        steps[k] = report['work']['steps']
        assert re.findall(r'gphase\(([^)]*)\)', (out / 'program.qasm').read_text()) == text, (k, text)
    # the work does not move with k among the k whose files write the same phases: a phase decided 0 is no gate, and
    # the gate π is work of its own
    for phases in {tuple(v) for v in written.values()}:
        same = [steps[k] for k, v in written.items() if tuple(v) == phases]
        assert max(same) <= 1.1 * min(same), steps


def mp_matrix(f, n):
    return [[f(i, j) for j in range(n)] for i in range(n)]


# small circuits, each checked against its value in mpmath, exactly where the front end's doubles are too
# coarse for a branch (z^(−30)'s imaginary part is 0, its doubles' ±1e-5)
W8 = mp.exp(2j * mp.pi * 3 / 8) + mp.exp(2j * mp.pi * 5 / 8)
REFUSED = [
    # 2^(ik) and (±1/2)^(ik): angles k·log 2 by their form, so the loader's sum of half angles is 0 by its form (refused:
    # "an angle whose sign is not decided")
    ('[| [i == j] * 2^(im * i) | i, j : Range 8 |]', lambda i, j: mp.exp(1j * i * mp.log(2)) if i == j else 0, 8),
    ('[| [i == j] * (1/2)^(im * i) | i, j : Range 8 |]', lambda i, j: mp.exp(-1j * i * mp.log(2)) if i == j else 0, 8),
    ('[| [i == j] * (0 - 1/2)^(im * i) | i, j : Range 8 |]',
     lambda i, j: mp.exp(1j * i * (mp.log(mp.mpf(1) / 2) + 1j * mp.pi)) if i == j else 0, 8),
    (f'[| [i == j] * (-{Z}^(-30)) | i, j : Range 2 |]', lambda i, j: -Z_MP ** -30 if i == j else 0, 2),
    # log((i + 1)/(j + 1)): its angles arccos(−L) + arccos(L) = π by their form ("an angle whose sign is not decided")
    ('[| log((i + 1) / (j + 1)) | i, j : Range 4 |]', lambda i, j: mp.log(mp.mpf(i + 1) / (j + 1)), 4),
    ('[| log((i + 1) / (j + 1)) | i, j : Range 8 |]', lambda i, j: mp.log(mp.mpf(i + 1) / (j + 1)), 8),
    # (ω₈³ + ω₈⁵)^i = (−√2)^i: its arccos's argument real by its parts, as the writer writes it ("cannot write an exact
    # angle … not decided a real number")
    ('[| [i == j] * ((phase(3, 8) + phase(5, 8))^i) | i, j : Range 8 |]', lambda i, j: W8 ** i if i == j else 0, 8),
]
Z_MP = 1 + mp.exp(2j * mp.pi / 3) + mp.exp(2j * mp.pi * 3 / 5)


@pytest.mark.parametrize('source, want, n', REFUSED, ids=[r[0] for r in REFUSED])
def test_a_once_refused_small_circuit_is_its_matrix(source, want, n):
    prog = marble.check_source(source)
    report, runs, _ = compiler.simulate_columns(core_mlir.program(prog), {}, {}, list(range(n)), frontier='')
    report = json.loads(report)
    assert report['circuits'] and all(not c.get('refusal') for c in report['circuits']), report['circuits']
    alpha = mp.mpf(report['frontier'][0]['alpha']['decimal'][0])
    expect = mp_matrix(want, n)
    scale = max(abs(complex(v)) for row in expect for v in row)
    for run in runs:
        assert not run[3], run[3]
        for col, nonzeros in enumerate(run[2]):
            got = {row: amplitude * complex(alpha) for row, amplitude in nonzeros}
            for row in range(n):
                assert abs(got.get(row, 0) - complex(expect[row][col])) <= 1e-8 * scale, (row, col)
