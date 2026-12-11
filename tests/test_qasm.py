"""The emitted OpenQASM 3 against the C++ simulator: random circuits written with CircuitBuilder
(compiler/unittests/QasmSamples.cpp) come with their text and the block Simulate.h computes; tests/qasm_sim.py, which
reads the text alone, must give the same block, whichever outcome its measurements take (the AND uncompute's correction
makes them equal). Also the simulator on texts written by hand, and the shape of what the emitter writes."""
import re
import subprocess

import numpy as np
import pytest

from native_override import TREE
from qasm_sim import QasmError, block

SAMPLES = TREE / 'compiler' / 'unittests' / 'marble_qasm_samples'
needs_samples = pytest.mark.skipif(not SAMPLES.exists(), reason=f'no {SAMPLES}')
CIRCUITS = 48  # circuits a seed writes: "a few dozen"
SEEDS = (1, 2, 3)


def read_block(path):
    lines = path.read_text().splitlines()
    rows, cols = map(int, lines[0].split())
    values = np.array([complex(*map(float, line.split())) for line in lines[1:]])
    return values.reshape(rows, cols)


@pytest.fixture(scope='module')
def samples(tmp_path_factory):
    out = {}
    for seed in SEEDS:
        directory = tmp_path_factory.mktemp(f'samples{seed}')
        subprocess.run([str(SAMPLES), str(directory), str(CIRCUITS), str(seed)], check=True)
        out[seed] = directory
    return out


@needs_samples
@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('outcome', [0, 1])
def test_the_emitted_text_has_the_simulators_block(samples, seed, outcome):
    measured = 0
    for k in range(CIRCUITS):
        text = (samples[seed] / f'c{k}.qasm').read_text()
        want = read_block(samples[seed] / f'c{k}.block')
        measured += text.count('measure')
        got = block(text, outcome)
        assert got.shape == want.shape, k
        assert np.allclose(got, want, atol=1e-9), f'circuit {k} of seed {seed}:\n{text}'
    assert measured > 0  # the ANDs' uncomputes are among them


@needs_samples
def test_the_circuits_use_what_the_emitter_has(samples):
    text = ''.join((samples[1] / f'c{k}.qasm').read_text() for k in range(CIRCUITS))
    for needed in ['negctrl', 'ctrl(2) @', 'swap', 'gphase', ' ry(', ' rz(', ' p(', 'measure']:
        assert needed in text, needed
    # The forms only: a multiple of π, π first, or a float literal; no const and no function call
    statements = [line.split('//', 1)[0] for line in text.splitlines() if not line.startswith('//')]
    assert not any(line.startswith('const') for line in statements)
    literal = re.compile(r'^(?:pi(?:\*\d+(?:\.0)?)?(?:/\d+(?:\.0)?)?|\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)$')
    angles = [m.group(1) for line in statements for m in re.finditer(r'\b(?:ry|rz|p|gphase)\(([^)]*)\)', line)]
    assert angles and all(literal.match(a) for a in angles), [a for a in angles if not literal.match(a)][:5]
    assert len({(samples[1] / f'c{k}.qasm').read_text() for k in range(CIRCUITS)}) == CIRCUITS


@needs_samples
def test_two_runs_write_the_same_bytes(samples, tmp_path):
    subprocess.run([str(SAMPLES), str(tmp_path), str(CIRCUITS), str(SEEDS[0])], check=True)
    for k in range(CIRCUITS):
        assert (tmp_path / f'c{k}.qasm').read_bytes() == (samples[SEEDS[0]] / f'c{k}.qasm').read_bytes()


HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'


def program(output, declarations, body, postselected='(none)'):
    return f'{HEADER}// output, lowest bit first: {output}\n// postselect on |0>: {postselected}\n{declarations}\n{body}\n'


def test_the_simulator_reads_a_bell_pair_and_a_hadamard():
    h = 1 / np.sqrt(2)
    text = program('data[0], data[1]', 'qubit[2] data;', 'h data[0];\nctrl @ x data[0], data[1];')
    assert np.allclose(block(text), [[h, h, 0, 0], [0, 0, h, -h], [0, 0, h, h], [h, -h, 0, 0]])


def test_the_simulator_applies_controls_of_both_values():
    text = program('data[1], data[0]', 'qubit[2] data;', 'negctrl @ x data[0], data[1];')
    # data = 00 (column 0): data[0] is 0, so data[1] flips: data[1] data[0] = 10, read lowest bit first from (data[1], data[0])
    # as the row 0b01; data = 01 (column 1): nothing flips, the row is data[1] data[0] = 0 1, 0b10
    assert np.isclose(block(text)[0b01, 0b00], 1) and np.isclose(block(text)[0b10, 0b01], 1)


def test_an_and_then_its_uncompute_is_the_identity_whichever_outcome():
    body = ('ctrl(2) @ x data[0], data[1], t0[0];\nh t0[0];\nm = measure t0[0];\nif (m) {\n  cz data[0], data[1];\n'
            '  x t0[0];\n}')
    text = program('data[0], data[1]', 'qubit[2] data;\nqubit[1] t0;\nbit m;', body)
    for outcome in (0, 1):
        assert np.allclose(block(text, outcome), np.eye(4))


def test_a_missing_correction_is_caught():
    body = 'ctrl(2) @ x data[0], data[1], t0[0];\nh t0[0];\nm = measure t0[0];\nif (m) {\n  x t0[0];\n}'
    text = program('data[0], data[1]', 'qubit[2] data;\nqubit[1] t0;\nbit m;', body)
    assert not np.allclose(block(text, 1), np.eye(4))  # the phase of 11 is wrong after outcome 1


def test_a_postselected_qubit_that_holds_a_1_removes_the_column():
    text = program('data[0]', 'qubit[1] data;\nqubit[1] a0;', 'ctrl @ x data[0], a0[0];', 'a0[0]')
    assert np.allclose(block(text), [[1, 0], [0, 0]])


def test_the_simulator_refuses_what_is_outside_the_subset():
    """What OpenQASM 3 would read otherwise, or a reader in doubles would: a function call, a power, a const, a
    parameter outside [0, 2π) (an angle's period under a control)."""
    for body in ['y data[0];', 'ry(pi * data) data[0];', 'reset data[0];', 'ry(sqrt(2)) data[0];',
                 'ry(2 ** 3) data[0];', 'ry(7.0) data[0];', 'ry(-pi/2) data[0];', 'p(pi*2) data[0];']:
        with pytest.raises((QasmError, KeyError)):
            block(program('data[0]', 'qubit[1] data;', body))
    with pytest.raises(QasmError):
        block(program('data[0]', 'qubit[1] data;\nconst float[64] c0 = 1.0;', 'ry(c0) data[0];'))


def test_an_integer_division_reads_as_openqasm_reads_it():
    """1/2*pi is 0 by OpenQASM 3's integer division (fault `angle-integer-division` writes it so): Ry(0), the
    identity; pi*1/2 and pi/2 are π/2."""
    identity = block(program('data[0]', 'qubit[1] data;', 'ry(1/2*pi) data[0];'))
    assert np.allclose(identity, np.eye(2))
    for text in ['pi*1/2', 'pi/2', '1.5707963267948966']:
        half = block(program('data[0]', 'qubit[1] data;', f'ry({text}) data[0];'))
        h = 1 / np.sqrt(2)
        assert np.allclose(half, [[h, -h], [h, h]]), text


def test_a_measurement_that_is_not_a_fair_coin_is_caught():
    text = program('data[0]', 'qubit[1] data;\nbit m;', 'm = measure data[0];')
    with pytest.raises(QasmError, match='not 1/2'):
        block(text)
