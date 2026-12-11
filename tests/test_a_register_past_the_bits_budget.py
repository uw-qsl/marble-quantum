"""A circuit whose register cannot be sized at a target declines that circuit, never the compilation: the identity (or
a scalar times it) on Qubits b at b = 2^24 (an extent 2^(2^24) of one bit more than number_bits, 2^24), 2^25, 2^60 and
2^100 is priced as at b = 64, and its circuit is "no circuit at b = ...", naming number_bits, the limit an extent of
2^b passes. At b = 64 the circuit is written.

Lowering that read each extent as a number to size its register and, past the bits budget, emitted an error
that no scope absorbs would fail the whole compilation with "cannot size a register" and lose every price."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

PROGRAMS = ['param b >= 1\n[| [i == j] | i, j : Qubits b |]', 'param b >= 1\n[| [i == j] * 3 | i, j : Qubits b |]']


def lowered(source, b):
    core = core_mlir.program(marble.check_source(source))
    text, files, diagnostics, failed = compiler.compile(core, {'b': [str(b)]}, {}, False, False, True)
    return json.loads(text), files, diagnostics, failed


@pytest.mark.parametrize('source', PROGRAMS)
@pytest.mark.parametrize('b', [2**24, 2**25, 2**60, 2**100])
def test_the_circuit_is_declined_and_the_report_kept(source, b):
    report, files, diagnostics, failed = lowered(source, b)
    small, _, _, _ = lowered(source, 64)
    assert not failed, diagnostics
    assert not files, diagnostics
    assert f'no circuit at b = {b}' in diagnostics, diagnostics
    assert 'number_bits' in diagnostics, diagnostics
    assert [m['realization'] for m in report['frontier']] == [m['realization'] for m in small['frontier']]
    assert all(m['alpha']['expression'] for m in report['frontier'])


@pytest.mark.parametrize('source', PROGRAMS)
def test_within_the_budget_the_circuit_is_written(source):
    _, files, diagnostics, failed = lowered(source, 64)
    assert not failed and files, diagnostics
