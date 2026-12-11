"""A product over bits for any per-bit factor. The product over bits covers only (if bit k of x = bit k of
y then u else v) with u and v real, and the diagonal's bit product only s^popcount, so H^⊗n written as a product, a
table or a polynomial in the bits, a positive 2 × 2's tensor power, and the per-bit diagonals (−1)^bit, (1/2)^bit, c
or 1 by the bit, i^bit and (−1)^parity(i) must not fall to the per-value loader, exponential in n. Each is one 2 × 2
circuit a bit: here each compiles efficient at n = 3 and n = 100 with no fallback, and its circuit at n = 3 is
simulated, every column against the denotation.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json
from fractions import Fraction

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

QUBITS = '[| {w} | i, j : Qubits n |]'
DIAGONAL = '[| [i == j] * ({w}) | i, j : Qubits n |]'
PROGRAMS = {
    'hadamard': ('', QUBITS, 'prod k : Range n. (-1)^(bit(i, k) * bit(j, k)) / sqrt(2)', {}),
    'hadamard_if': ('', QUBITS, 'prod k : Range n. (if bit(i, k) == 1 and bit(j, k) == 1 then -1 else 1) / sqrt(2)', {}),
    'hadamard_outside': ('', QUBITS, '(1 / sqrt(2^n)) * (prod k : Range n. (-1)^(bit(i, k) * bit(j, k)))', {}),
    'hadamard_polynomial': ('', QUBITS, 'prod k : Range n. (1 - 2 * bit(i, k) * bit(j, k)) / sqrt(2)', {}),
    'hadamard_table': ('table q : Range 2 * Range 2 -> Value = (1, 1, 1, -1)', QUBITS,
                       'prod k : Range n. q[bit(i, k), bit(j, k)] / sqrt(2)', {}),
    'hadamard_mod': ('', QUBITS, 'prod k : Range n. (-1)^(((i >> k) mod 2) * ((j div 2^k) mod 2)) / sqrt(2)', {}),
    'walsh_parity': ('', QUBITS, '(-1)^parity(i & j)', {}),
    'walsh_sum': ('', QUBITS, '(-1)^(sum k : Range n. bit(i, k) * bit(j, k))', {}),
    'positive_table': ('table q : Range 2 * Range 2 -> Value = (3, 1, 1, 2)', QUBITS,
                       'prod k : Range n. q[bit(i, k), bit(j, k)]', {}),
    'bit_flip': ('const p', QUBITS, 'prod k : Range n. (if bit(i, k) == bit(j, k) then 1 - p else p)', {'p': '1/4'}),
    'signs': ('', QUBITS, 'prod k : Range n. (if bit(i, k) == bit(j, k) then 1 else -2)', {}),
    'fewer_bits': ('', QUBITS, 'prod k : Range (n - 1). (if bit(i, k) == bit(j, k) then 2 else 1)', {}),
    'sign_bits': ('', DIAGONAL, 'prod k : Range n. (-1)^bit(i, k)', {}),
    'half_bits': ('', DIAGONAL, 'prod k : Range n. (1/2)^bit(i, k)', {}),
    'const_bits': ('const c', DIAGONAL, 'prod k : Range n. (if bit(i, k) == 1 then c else 1)', {'c': '3'}),
    'complex_bits': ('', DIAGONAL, 'prod k : Range n. im^bit(i, k)', {}),
    'parity': ('', '[| (-1)^parity(i) * [i == j] | i, j : Qubits n |]', '', {}),
    'phase_popcount': ('', DIAGONAL, 'phase(sum k : Range n. bit(j, k), 8)', {}),
    'popcount': ('', '[| (1/2)^(sum k : Range n. bit(i, k)) * [i == j] | i, j : Qubits n |]', '', {}),
}


def source(name: str) -> str:
    decls, shape, weight, _ = PROGRAMS[name]
    return '\n'.join(['param n', decls, shape.format(w=weight)])


def heads(name: str, sizes: list) -> list:
    core = core_mlir.program(marble.check_source(source(name)))
    text, _, diagnostics, failed = compiler.compile(core, {'n': [str(s) for s in sizes]}, PROGRAMS[name][3], False,
                                                    False, False)
    assert not failed, diagnostics
    return [m for m in json.loads(text)['frontier'] if m['headline'] in ('least α', 'both')]


@pytest.mark.parametrize('name', PROGRAMS)
def test_efficient_with_no_fallback(name):
    for head in heads(name, [3, 100]):
        assert head['efficient'] and not head['blockers'], (name, head['realization'], head['blockers'])
        assert 'per-value' not in head['realization'] and 'entry loader' not in head['realization'], name


@pytest.mark.parametrize('name', PROGRAMS)
def test_simulated_against_the_denotation(name):
    checked = marble.check_source(source(name))
    consts = PROGRAMS[name][3]
    sizes = {'n': 3}
    want = np.asarray(marble.evaluate_with_doubles(checked, sizes, {k: Fraction(v) for k, v in consts.items()}).matrix,
                      dtype=complex)
    core = core_mlir.program(checked)
    report, runs, _ = compiler.simulate_columns(core, {'n': ['3']}, consts, list(range(want.shape[1])))[:3]
    _, _, nonzeros, error, _ = runs[0]
    assert not error, error
    alpha = float(json.loads(report)['frontier'][0]['alpha']['decimal'][0])
    got = np.zeros(want.shape, dtype=complex)
    for col, nz in enumerate(nonzeros):
        for r, a in nz:
            got[r, col] = alpha * a
    assert np.abs(got - want).max() < 1e-8, name


def test_hadamard_is_free():
    """H^⊗n in each spelling: no T, no R, the data qubits alone, α = 1."""
    for name in [n for n in PROGRAMS if n.startswith('hadamard')]:
        for head in heads(name, [3, 100]):
            assert head['t']['at'] == ['0', '0'] and head['r']['at'] == ['0', '0'], name
            assert head['qubits']['at'] == ['3', str(100)], name
            assert [float(a) for a in head['alpha']['decimal']] == [1.0, 1.0], name
