"""The weighted blocks on the Carleman matrix: the D1Q3 program of eval/programs compiled
at n = 0 and 1 with tau = 3/5, the headline the blocks combinator at alpha = ‖M‖₂ for M the six blocks' alpha (within
the certificate), below the LCU's sum of them, its lemma's T and R the circuit's or above it, and the whole circuit
simulated against the front end's denotation on every stored entry, 0 on padding."""
import json
from pathlib import Path

import numpy as np
import pytest

import corpus_compile as C
import marble_quantum as marble
from marble_quantum.semantics import denotation_matrix
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

PROGRAM = Path(__file__).resolve().parents[1] / 'eval' / 'programs' / 'lbm_d1q3_carleman.mb'
CONSTS = {'tau': '3/5'}
# The relative slack above the certified bound: 2^(tau + 2 - 53) with tau = 32, and the bound's own 2^-tau.
CERTIFICATE = 2.0 ** -19 + 2.0 ** -32
# alpha of the six blocks' matrix: M = [[a, f2, f3], [0, 2a, 2 f2], [0, 0, 3a]] with a = alpha(L) at tau = 3/5, f2 and
# f3 the sigma_1 of the collision tensors: ‖M‖₂ from a reference computation.
EXPECTED_ALPHA = 23.326614
LCU_ALPHA = 55.24390960


@pytest.fixture(scope='module')
def prog():
    return marble.check_file(PROGRAM)


# The denotation refuses past 2^8 rows (it exists for testing): n = 1 is 648 x 648, so its limit is raised here.
DENOTATION_DIMENSION = 1024


@pytest.mark.parametrize('n', [0, 1])
def test_the_carleman_matrix_is_the_blocks_and_simulates_whole(prog, n, monkeypatch):
    monkeypatch.setattr(denotation_matrix, 'MAX_DIM', DENOTATION_DIMENSION)
    program = core_mlir.program(prog)
    targets = {'n': [str(n)]}
    text, blocks, diagnostics, _ = compiler.simulate(program, targets, CONSTS, False, False)
    report = json.loads(text)
    head = report['frontier'][0]
    assert head['realization'].startswith('blocks⟨Schur'), head['realization'][:200]
    alpha = float(head['alpha']['decimal'][0])
    assert EXPECTED_ALPHA * (1 - 1e-6) <= alpha <= EXPECTED_ALPHA * (1 + CERTIFICATE) + 1e-5
    assert alpha < LCU_ALPHA * 0.5
    rows, cols, entries, error, _ = blocks[0]
    assert not error, error
    detail = C.compare(prog, {'n': n}, CONSTS, np.array(entries, dtype=complex).reshape(rows, cols), alpha)
    assert detail is None, detail
    circuit = report['circuits'][0]
    assert int(circuit['t']) + int(circuit['r']) <= int(head['t']['at'][0]) + int(head['r']['at'][0])
    assert int(circuit['qubits']) <= int(head['qubits']['at'][0])
