"""A circuit that cannot be written within a budget declines that circuit at that size, never the compilation: wherever
lowering reads a target value, a budget's refusal is "no circuit at b = ...", naming the setting to raise, and the
report (every result, its α and costs) is the one compiled without lowering; within the budget the circuit is written.
The register's sizes are tests/test_a_register_past_the_bits_budget.py; the readers themselves, and the rule that any
other error is the compiler's fault, compiler/unittests/LoweringDeclineTest.cpp.

- A phase whose coefficient's residue mod 2^(b + 2 - i) has more bits than number_bits (e.g.
  phase(i·2^b + i, 2^(b + 2)) on Range 8): bit 2's residue mod 2^b is past the budget from b = 2^24 + 1. The whole
  compilation failing there ("cannot lower a phase: its coefficient's residue mod 2^33554432 is past the number_bits
  limit") would lose every price.
- A per-value loader whose stored value is past the budget ((2^b + i) div 3): declined at the circuit, saying that a
  stored value could not be evaluated, not only "passed a budget in its lowering"."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

PHASE = 'param b >= 1\n[| phase(i * 2^b + i, 2^(b + 2)) * [i == j] | i, j : Range 8 |]'
STORED_VALUE = 'param b >= 1\n[| [i == j] * ((2^b + i) div 3) | i, j : Range 4 |]'


def compiled(source, b, lower):
    core = core_mlir.program(marble.check_source(source))
    text, files, diagnostics, failed = compiler.compile(core, {'b': [str(b)]}, {}, False, False, lower)
    return json.loads(text), files, diagnostics, failed


def held_without_lowering(report, source, b):
    """The report's results, α and costs, as compiled without lowering at the same size."""
    unlowered, _, _, _ = compiled(source, b, False)
    shown = [(m['realization'], m['alpha']['expression'], m['t']['expression'], m['qubits']['expression'])
             for m in report['frontier']]
    assert shown == [(m['realization'], m['alpha']['expression'], m['t']['expression'], m['qubits']['expression'])
                     for m in unlowered['frontier']]


@pytest.mark.parametrize('b', [2**24 + 1, 2**25, 2**60, 2**100])
def test_a_phase_past_the_bits_budget_declines_its_circuit(b):
    report, files, diagnostics, failed = compiled(PHASE, b, True)
    assert not failed and not files, diagnostics
    assert f'no circuit at b = {b}' in diagnostics, diagnostics
    assert 'number_bits' in diagnostics, diagnostics
    held_without_lowering(report, PHASE, b)


@pytest.mark.parametrize('b', [4, 2**20, 2**24])
def test_a_phase_within_the_bits_budget_is_written(b):
    report, files, diagnostics, failed = compiled(PHASE, b, True)
    assert not failed and files, diagnostics
    assert 'no circuit' not in diagnostics, diagnostics


@pytest.mark.parametrize('b', [2**25, 2**60])
def test_a_stored_value_past_the_bits_budget_declines_its_circuit(b):
    report, files, diagnostics, failed = compiled(STORED_VALUE, b, True)
    assert not failed and not files, diagnostics
    declined = [line for line in diagnostics.splitlines() if f'no circuit at b = {b}' in line]
    assert declined, diagnostics
    assert 'stored value' in declined[0] and 'number_bits' in declined[0], declined[0]
    held_without_lowering(report, STORED_VALUE, b)


def test_a_stored_value_within_the_bits_budget_is_written():
    report, files, diagnostics, failed = compiled(STORED_VALUE, 4, True)
    assert not failed and files, diagnostics
