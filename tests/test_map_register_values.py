"""A map step adding a function's values, each as its adder takes it: mod 2^bits, so −v is 2^bits − v, and 0 where v is 0
at the size. −(z mod 2^n) at z = 2, n = 1 must not be priced 2^bits, which the lowering reduces to 0 and skips while the lemma
counts a gate of it: the compile must not abort, "not as its lemma counts it", on these small programs. Every matrix by hand;
every circuit the frontier holds written and simulated, which checks its count."""
import itertools
import json

import numpy as np
import pytest

import corpus_compile as C
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

HEAD = 'param n >= 1\ntable d : Range 3 -> Index = (5, 9, 0)\n'
# body, shapes (rows, columns), the row an input goes to at (b, n): a function of the column, or None for no row
CASES = {
    # a magnitude 0 at the size only: 2 mod 2^n at n = 1
    'a negative value 0 at the size': (
        '[a.1 == 2^n + b.1 - (b.2 mod 2^n)] * [a.2 == b.2]',
        'a : Range (2^(n + 1)) * Range 3, b : Qubits n * Range 3',
        lambda n: ([2 ** (n + 1), 3], [2 ** n, 3]),
        lambda b, n: (2 ** n + b[0] - b[1] % 2 ** n, b[1])),
    'with a constant before it': (
        '[a.1 == 3 + b.1 - (b.2 mod 2^n)] * [a.2 == b.2]',
        'a : Range (2^n + 3) * Range 3, b : Qubits n * Range 3',
        lambda n: ([2 ** n + 3, 3], [2 ** n, 3]),
        lambda b, n: (3 + b[0] - b[1] % 2 ** n, b[1])),
    # a negative value, past the period at n = 1, 2, 3: the modular step's residue
    'a table past the period, negative': (
        '[a.1 == (b.1 - d[b.2]) mod 2^n] * [a.2 == b.2]', 'a, b : Qubits n * Range 3',
        lambda n: ([2 ** n, 3], [2 ** n, 3]),
        lambda b, n: ((b[0] - (5, 9, 0)[b[1]]) % 2 ** n, b[1])),
    'a table past the period, positive': (
        '[a.1 == (b.1 + d[b.2]) mod 2^n] * [a.2 == b.2]', 'a, b : Qubits n * Range 3',
        lambda n: ([2 ** n, 3], [2 ** n, 3]),
        lambda b, n: ((b[0] + (5, 9, 0)[b[1]]) % 2 ** n, b[1])),
    # the ring's adder widened to hold them: values never past the period, and a literal 0 among the negative ones
    'a table in the ring, negative, with a 0': (
        '[a.1 == 9 + b.1 - d[b.2]] * [a.2 == b.2]', 'a : Range (2^n + 9) * Range 3, b : Qubits n * Range 3',
        lambda n: ([2 ** n + 9, 3], [2 ** n, 3]),
        lambda b, n: (9 + b[0] - (5, 9, 0)[b[1]], b[1])),
}


def stored(row_of, extents):
    rows, cols = extents
    row_list = list(itertools.product(*[range(e) for e in rows]))
    col_list = list(itertools.product(*[range(e) for e in cols]))
    want = np.zeros((2 ** sum((e - 1).bit_length() for e in rows), 2 ** sum((e - 1).bit_length() for e in cols)),
                    dtype=complex)
    for j, b in zip(C.codes(col_list, cols), col_list):
        a = row_of(b)
        want[C.codes(row_list, rows)[row_list.index(a)], j] = 1
    return want


@pytest.mark.parametrize('name', CASES)
@pytest.mark.parametrize('n', [1, 2, 3])
def test_every_circuit_is_counted_and_is_the_matrix(name, n):
    body, binders, extents, row_of = CASES[name]
    text = core_mlir.program(marble.check_source(f'{HEAD}[| {body} | {binders} |]\n'))
    want = stored(lambda b: row_of(b, n), extents(n))
    columns = list(range(want.shape[1]))
    report, runs, _ = compiler.simulate_columns(text, {'n': [str(n)]}, {}, columns, frontier='⟨')
    parsed = json.loads(report)
    assert parsed['circuits']
    for entry, run in zip(parsed['circuits'], runs):
        assert not entry.get('refusal') and not run[3], entry
        mark = entry['headline']
        place = int(mark.split()[1]) if mark.startswith('frontier') else (1 if mark == 'least α·(T + R)' else 0)
        alpha = float(parsed['frontier'][place]['alpha']['decimal'][entry['target']])
        got = np.zeros_like(want)
        for col, nonzeros in zip(columns, run[2]):
            for row, amplitude in nonzeros:
                if row < want.shape[0]:
                    got[row, col] = alpha * amplitude
        assert np.allclose(got, want, atol=1e-8), parsed['frontier'][place]['realization']


def test_both_the_lookup_and_the_values_are_written():
    """The negative value 0 at n = 1 in each of the map's leaves."""
    body, binders, _, _ = CASES['a negative value 0 at the size']
    text = core_mlir.program(marble.check_source(f'{HEAD}[| {body} | {binders} |]\n'))
    realizations = [m['realization'] for m in json.loads(compiler.compile(text, {'n': ['1']}, {}, False, False, True)[0])['frontier']]
    assert any('per value' in r for r in realizations), realizations
