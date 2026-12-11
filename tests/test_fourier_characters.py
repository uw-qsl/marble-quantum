"""The characters for any multiplier. Z_N's transform read only phase(i·j, N) and the QFT only
phase(±2^s·i·j, 2^n), so the adjoint of Z_N's transform (phase(−(i·j), N) / √N, which the conjugate's push writes for
A' and conj(A)), a power of 2 sharing N's (phase(2·i·j, N), α = √(2N) at an even N), an
odd unit on 2^n, and the transform's first K columns or rows must not fall to the per-value entry loader. Here each compiles
efficient with no fallback at a small size, at 2^100 and at the odd 2^100 + 1 (n = 100 for Qubits n), and each
circuit at small sizes is simulated, every column against the denotation, read at the register's codes.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

TRANSFORM = '[| phase(i * j, N) / sqrt(N) | i, j : Range N |]'
PROGRAMS = {
    'adjoint': ('param N', '[| phase(-(i * j), N) / sqrt(N) | i, j : Range N |]', 'N'),
    'dagger': ('param N', TRANSFORM + "'", 'N'),
    'conj': ('param N', 'conj(' + TRANSFORM + ')', 'N'),
    'two': ('param N', '[| phase(2 * i * j, N) | i, j : Range N |]', 'N'),
    'minus_four': ('param N', '[| phase(-4 * i * j, N) | i, j : Range N |]', 'N'),
    'qft_unit': ('param n', '[| phase(3 * i * j, 2^n) / sqrt(2^n) | i, j : Qubits n |]', 'n'),
    'qft_six': ('param n', '[| phase(6 * i * j, 2^n) | i, j : Qubits n |]', 'n'),
    'columns': ('param N >= 2', '[| phase(x * j, N) | x : Range N, j : Range (N - 1) |]', 'N'),
    'rows': ('param N >= 2', '[| phase(-(x * j), N) | x : Range (N - 1), j : Range N |]', 'N'),
    'qft_columns': ('param n >= 2', '[| phase(3 * x * j, 2^n) | x : Qubits n, j : Range 3 |]', 'n'),
}
LARGE = {'N': [2 ** 100, 2 ** 100 + 1], 'n': [100]}
SMALL = {'N': [3, 4, 6], 'n': [2, 3]}


def checked(name: str):
    decls, matrix, _ = PROGRAMS[name]
    return marble.check_source(decls + '\n' + matrix)


@pytest.mark.parametrize('name', PROGRAMS)
def test_efficient_with_no_fallback(name):
    param = PROGRAMS[name][2]
    core = core_mlir.program(checked(name))
    sizes = [str(SMALL[param][-1])] + [str(v) for v in LARGE[param]]
    text, _, diagnostics, failed = compiler.compile(core, {param: sizes}, {}, False, False, False)
    assert not failed, diagnostics
    heads = [m for m in json.loads(text)['frontier'] if m['headline'] in ('least α', 'both')]
    assert heads, name
    for head in heads:
        assert head['efficient'] and not head['blockers'], (name, head['realization'], head['blockers'])
        assert 'per-value' not in head['realization'], (name, head['realization'])
        assert 'fourier' in head['realization'] or 'characters' in head['realization'], (name, head['realization'])


def codes(n: int) -> list:
    return list(range(n))  # one component: a value is its code


@pytest.mark.parametrize('name', PROGRAMS)
def test_simulated_against_the_denotation(name):
    param = PROGRAMS[name][2]
    program = checked(name)
    core = core_mlir.program(program)
    for size in SMALL[param]:
        want = np.asarray(marble.evaluate_with_doubles(program, {param: size}, {}).matrix, dtype=complex)
        report, runs, _ = compiler.simulate_columns(core, {param: [str(size)]}, {}, codes(want.shape[1]))[:3]
        _, _, nonzeros, error, _ = runs[0]
        assert not error, error
        alpha = float(json.loads(report)['frontier'][0]['alpha']['decimal'][0])
        got = np.zeros(want.shape, dtype=complex)
        for col, nz in enumerate(nonzeros):
            for r, a in nz:
                assert r < want.shape[0] or abs(a) < 1e-12, (name, size, r)  # 0 on padding
                if r < want.shape[0]:
                    got[r, col] = alpha * a
        assert np.abs(got - want).max() < 1e-8, (name, size)
