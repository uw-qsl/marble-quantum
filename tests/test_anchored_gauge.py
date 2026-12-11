"""A digit of a register raised or lowered under a family, next to a fermion hop (the eval's gauge couplings):
Σ_r x·(hop_r ⊗ raise_r + hop_r† ⊗ lower_r) read as one
dense window across two registers (the anchors of the second at a stride), compiled and simulated against the dense
denotation, with its neighbours: another base, the registers in the other order, a map that is no permutation.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json
from fractions import Fraction

import numpy as np
import pytest

import marble_quantum as marble
from circuit_compare import every_circuit_matches
from eval_one import raised_guard
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir


def program(base=4, gauge_first=False, shifted=False, raised='(slot(e, r) + 1) mod B', lowered='(slot(e, r) + B - 1) mod B'):
    shape = f'Range ({base}^(N - 1)) * Qubits N' if gauge_first else f'Qubits N * Range ({base}^(N - 1))'
    fermions, gauge = ('j.2', 'j.1') if gauge_first else ('j.1', 'j.2')
    fi, li = ('i.2', 'i.1') if gauge_first else ('i.1', 'i.2')
    text = f"""param N >= 2
const x
def slot(e, r) = (e div {base}^r) mod {base}
def raise(e, r) = e - slot(e, r) * {base}^r + ({raised}) * {base}^r
def lower(e, r) = e - slot(e, r) * {base}^r + ({lowered}) * {base}^r
[| sum r : Range (N - 1).
     x * [{fi} == {fermions} xor (3 << r)]
       * ([bit({fermions}, r) == 0 and bit({fermions}, r + 1) == 1] * [{li} == raise({gauge}, r)]
          + [bit({fermions}, r) == 1 and bit({fermions}, r + 1) == 0] * [{li} == lower({gauge}, r)])
   | i, j : {shape} |]
"""
    if shifted:  # the digit's weight written 1 << (s·r), not base^r
        text = text.replace(f'{base}^r', f'(1 << ({base.bit_length() - 1} * r))')
    return text.replace('B', str(base))


def circuit_matches(text, n, columns, x='5/2'):
    """Every circuit of the headline and of the dense windows of the frontier on `columns` against the denotation."""
    report, _ = every_circuit_matches(text, {'N': n}, {'x': x}, columns, frontier='dense window', require='dense window')
    best = report['frontier'][0]
    assert 'dense window' in best['realization'], best['realization']
    return float(best['alpha']['decimal'][0]), None


@pytest.mark.parametrize('n', [2, 3])
def test_the_gauge_circuit_is_the_denotation(n):
    dim = 2 ** n * 4 ** (n - 1)
    alpha, _ = circuit_matches(program(), n, list(range(dim)))
    assert abs(alpha - (n - 1) * 2.5) < 1e-9


def test_four_fermion_sites():
    n = 4
    dim = 2 ** n * 4 ** (n - 1)
    alpha, _ = circuit_matches(program(), n, list(range(0, dim, 37)) + [dim - 1, 5, 1000])
    assert abs(alpha - 3 * 2.5) < 1e-9


@pytest.mark.parametrize('n', [2, 3])
def test_the_registers_in_the_other_order(n):
    text = program(gauge_first=True)
    dim = 2 ** n * 4 ** (n - 1)
    alpha, _ = circuit_matches(text, n, list(range(dim)))
    assert abs(alpha - (n - 1) * 2.5) < 1e-9


@pytest.mark.parametrize('n', [2, 3])
def test_a_base_of_eight(n):
    text = program(base=8)
    dim = 2 ** n * 8 ** (n - 1)
    alpha, _ = circuit_matches(text, n, list(range(0, dim, 3)))
    assert abs(alpha - (n - 1) * 2.5) < 1e-9


@pytest.mark.parametrize('base', [2, 4])
@pytest.mark.parametrize('n', [2, 3])
def test_the_weight_of_the_digit_written_as_a_shift(base, n):
    dim = 2 ** n * base ** (n - 1)
    alpha, _ = circuit_matches(program(base=base, shifted=True), n, list(range(0, dim, 3)))
    assert abs(alpha - (n - 1) * 2.5) < 1e-9


@pytest.mark.parametrize('n', [2, 3])
def test_a_digit_of_one_bit(n):
    """M = 2: the digit is a bit, raised and lowered by the same flip."""
    dim = 2 ** n * 2 ** (n - 1)
    alpha, _ = circuit_matches(program(base=2), n, list(range(dim)))
    assert abs(alpha - (n - 1) * 2.5) < 1e-9


@pytest.mark.parametrize('raised', ['(slot(e, r) + r) mod B', '(slot(e, r) + e) mod B'])
@pytest.mark.parametrize('n', [2, 3])
def test_a_map_whose_image_reads_the_index_is_still_the_denotation(raised, n):
    """The image depends on r (or on the whole slot value): the circuit, whichever its route, is the denotation."""
    dim = 2 ** n * 4 ** (n - 1)
    circuit_matches(program(raised=raised), n, list(range(dim)))


def test_a_map_that_is_no_permutation_is_declined():
    text = program(raised='(slot(e, r) div 2)', lowered='(slot(e, r) div 2)')
    prog = core_mlir.program(marble.check_source(text))
    report, _, _, _ = compiler.compile(prog, {'N': ['2', '3']}, {'x': '1'}, False, False, False)
    assert all('dense window' not in r['realization'] for r in json.loads(report)['frontier'])


def test_the_work_is_the_same_at_every_size():
    prog = core_mlir.program(marble.check_source(program()))
    report, _, _, _ = compiler.compile(prog, {'N': ['100', str(2 ** 100)]}, {'x': '5/2'}, False, False, False)
    best = json.loads(report)['frontier'][0]
    assert 'dense window' in best['realization']
    assert abs(float(best['alpha']['decimal'][0]) - 99 * 2.5) < 1e-9
    assert abs(float(best['alpha']['decimal'][1]) / (2 ** 100 - 1) / 2.5 - 1) < 1e-9


def test_the_comparison_can_fail():
    """The control: the same circuit against the matrix of a different coupling differs on a column."""
    with pytest.raises(AssertionError):
        _against_other_coupling()


def _against_other_coupling():
    prog = marble.check_source(program())
    report, runs, _ = compiler.simulate_columns(core_mlir.program(prog), {'N': ['2']}, {'x': '5/2'}, list(range(16)))
    alpha = float(json.loads(report)['frontier'][0]['alpha']['decimal'][0])
    with raised_guard():
        other = marble.evaluate_with_doubles(prog, {'N': 2}, {'x': complex(Fraction('3/2'))}).matrix
    for c, nz in enumerate(runs[0][2]):
        got = np.zeros(16, dtype=complex)
        for r, a in nz:
            got[r] = alpha * a
        assert np.max(np.abs(got - other[:, c])) < 1e-8
