"""A map step adding a register or a function of a family's index, mod a parameter: the circuit is the matrix at every size, a
power of 2 among them. At those the modular adder's gadget does not apply and the plain adder does: lowering must not abort
at N = 4 where a price with no lowering says all is well, so each case here writes its circuit."""
import json
import subprocess

import numpy as np
import pytest

import corpus_compile as CC
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from native_override import FRONT_END, FRONT_END_ENV

SIZES = [2, 3, 4, 5, 7, 8, 16]
# each family member's entry at row i, column j, by hand: a shift of the column by f(t), mod N
CASES = {
    't*t': ('[i == (j + t * t) mod N]', lambda i, j, t, n: i == (j + t * t) % n),
    '-t*t': ('[i == (j - t * t) mod N]', lambda i, j, t, n: i == (j - t * t) % n),
    't': ('[i == (j + t) mod N]', lambda i, j, t, n: i == (j + t) % n),
    '-t': ('[i == (j - t) mod N]', lambda i, j, t, n: i == (j - t) % n),
    '2^t': ('[i == (j + 2^t) mod N]', lambda i, j, t, n: i == (j + 2 ** t) % n),
    't*t+1': ('[i == (j + t * t + 1) mod N]', lambda i, j, t, n: i == (j + t * t + 1) % n),
    'row side': ('[(i + t * t) mod N == j]', lambda i, j, t, n: j == (i + t * t) % n),
}


def source(entry):
    return f'param N >= 2\nsum t : Range 3. [| {entry} | i, j : Range N |]\n'


def by_hand(f, n):
    return np.array([[sum(int(f(i, j, t, n)) for t in range(3)) for j in range(n)] for i in range(n)], dtype=complex)


@pytest.mark.parametrize('name', CASES)
@pytest.mark.parametrize('n', SIZES)
def test_the_circuit_is_the_matrix(name, n):
    entry, f = CASES[name]
    prog = marble.check_source(source(entry), 'p.mb')
    report, blocks, _, failed = compiler.simulate(core_mlir.program(prog), {'N': [str(n)]}, {}, False, True)
    assert not failed
    head = json.loads(report)['frontier'][0]
    rows, cols, entries, error, _ = blocks[0]
    assert not error
    den = marble.evaluate_with_doubles(prog, {'N': n}, {})
    r = CC.codes(den.rows, CC.extents(prog.result_type.out, {'N': n}))
    c = CC.codes(den.columns, CC.extents(prog.result_type.inp, {'N': n}))
    alpha = float(head['alpha']['decimal'][0])
    block = alpha * np.array(entries, dtype=complex).reshape(rows, cols)
    want = by_hand(f, n)
    assert np.allclose(block[np.ix_(r, c)], want, atol=1e-6 * max(1.0, alpha))
    assert alpha >= np.linalg.norm(want, 2) * (1 - 1e-7) - 1e-7


@pytest.mark.parametrize('n', [2 ** 10, 2 ** 20, 2 ** 100, 2 ** 100 + 1])
def test_a_huge_size_writes_its_file(tmp_path, n):
    path = tmp_path / 'p.mb'
    path.write_text(source(CASES['t*t'][0]))
    run = subprocess.run([*FRONT_END, 'compile', str(path), '-o', str(tmp_path / 'out'), '-p', f'N={n}'],
                         capture_output=True, text=True, timeout=120, env=FRONT_END_ENV)
    assert run.returncode == 0, run.stderr[-300:]
    assert (tmp_path / 'out' / f'N={n}.qasm').exists()
