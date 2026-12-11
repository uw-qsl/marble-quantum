"""The phase diagonal for any modulus. The phase class must build c·phase(a·x + b, M)·[x = y] for any M, not only for M a
power of 2: phase(i, N)·[i == j] on Range N must not fall to the per-value loader for a parameter N
(2^W Walsh angles), and
nor may any composition using it: its ⊗ and @ with itself, a sum with I, the column [| phase(x, N) | x : Range N, e :
Unit |] by the entry loader, phase(i, 3) on Qubits n. Bit i's phase is 2π·(a·2^i mod M)/M whatever M is, priced
exactly: every bit an R where M / gcd(a, M) has an odd factor, the classes of a power of 2 where it has none. Here each
compiles efficient at a small size and at 2^100 with no fallback, and each circuit at small sizes is simulated, every
column against the denotation.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

DIAGONAL = '[| phase({e}, {m}) * [i == j] | i, j : Range N |]'
PROGRAMS = {
    'z_n': ('param N', DIAGONAL.format(e='i', m='N'), 'N'),
    'z_n_affine': ('param N', DIAGONAL.format(e='3 * i + 1', m='N'), 'N'),
    'z_n_negative': ('param N', DIAGONAL.format(e='-i', m='N'), 'N'),
    'z_n_minus_one': ('param N >= 2', DIAGONAL.format(e='i', m='N - 1'), 'N'),
    'z_3n': ('param N', DIAGONAL.format(e='2 * i', m='3 * N'), 'N'),
    'kron': ('param N', DIAGONAL.format(e='i', m='N') + ' kron ' + DIAGONAL.format(e='i', m='N'), 'N'),
    'product': ('param N', DIAGONAL.format(e='i', m='N') + ' @ ' + DIAGONAL.format(e='2 * i', m='N'), 'N'),
    'sum': ('param N', DIAGONAL.format(e='i', m='N') + ' + [| [i == j] | i, j : Range N |]', 'N'),
    'column': ('param N', '[| phase(x, N) | x : Range N, e : Unit |]', 'N'),
    'thirds': ('param n', '[| phase(i, 3) * [i == j] | i, j : Qubits n |]', 'n'),
    'shared_factor': ('param n', '[| phase(6 * i, 3 * 2^n) * [i == j] | i, j : Qubits n |]', 'n'),
}
LARGE = {'N': 2 ** 100, 'n': 100}
SMALL = {'N': [5, 6, 7, 8, 12], 'n': [2, 3]}


def checked(name: str):
    decls, matrix, _ = PROGRAMS[name]
    return marble.check_source(decls + '\n' + matrix)


@pytest.mark.parametrize('name', PROGRAMS)
def test_efficient_with_no_fallback(name):
    param = PROGRAMS[name][2]
    core = core_mlir.program(checked(name))
    sizes = [str(SMALL[param][0]), str(LARGE[param])]
    text, _, diagnostics, failed = compiler.compile(core, {param: sizes}, {}, False, False, False)
    assert not failed, diagnostics
    heads = [m for m in json.loads(text)['frontier'] if m['headline'] in ('least α', 'both')]
    assert heads, name
    for head in heads:
        assert head['efficient'] and not head['blockers'], (name, head['realization'], head['blockers'])
        assert 'per-value' not in head['realization'], (name, head['realization'])
        assert 'phase' in head['realization'], (name, head['realization'])


def codes(n: int, components: int) -> list:
    """Each index of (Range n)^components (the first component highest) as its register's code, w(n) bits a
    component."""
    w = max(n - 1, 0).bit_length()
    out = []
    for index in range(n ** components):
        code, place = 0, 0
        for _ in range(components):
            index, digit = divmod(index, n)
            code |= digit << place
            place += w
        out.append(code)
    return out


@pytest.mark.parametrize('name', PROGRAMS)
def test_simulated_against_the_denotation(name):
    """Every column of the circuit, read at the register's codes (a product of padded components is not its index)."""
    param = PROGRAMS[name][2]
    program = checked(name)
    core = core_mlir.program(program)
    for size in SMALL[param]:
        want = np.asarray(marble.evaluate_with_doubles(program, {param: size}, {}).matrix, dtype=complex)
        n = size if param == 'N' else 2 ** size
        rows = codes(n, 2 if name == 'kron' else 1)
        cols = codes(n, 2 if name == 'kron' else 1) if want.shape[1] > 1 else [0]
        report, runs, _ = compiler.simulate_columns(core, {param: [str(size)]}, {}, cols)[:3]
        _, _, nonzeros, error, _ = runs[0]
        assert not error, error
        alpha = float(json.loads(report)['frontier'][0]['alpha']['decimal'][0])
        at = {code: k for k, code in enumerate(rows)}
        got = np.zeros(want.shape, dtype=complex)
        for col, nz in enumerate(nonzeros):
            for r, a in nz:
                assert r in at or abs(a) < 1e-12, (name, size, r)  # 0 on padding
                if r in at:
                    got[at[r], col] = alpha * a
        assert np.abs(got - want).max() < 1e-8, (name, size)


def test_an_odd_modulus_is_an_r_a_bit():
    """phase(i, N) at N = 2^100 + 1 (odd: 101 bits, each an R) and 2^100 (the power of 2's classes: 97 R and a T)."""
    core = core_mlir.program(checked('z_n'))
    text, _, diagnostics, failed = compiler.compile(core, {'N': [str(2 ** 100 + 1), str(2 ** 100)]}, {}, False, False,
                                                    False)
    assert not failed, diagnostics
    report = json.loads(text)
    head = report['frontier'][0]
    r = {t['N']: v for t, v in zip(report['targets'], head['r']['at'])}
    assert r == {str(2 ** 100 + 1): '101', str(2 ** 100): '97'}, r
