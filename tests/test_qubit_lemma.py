"""A circuit keeps the qubits its lemma counts.
An exact headline's circuit has its lemma's qubits, a bound's no more, and the block is the
denotation. The programs here are tools/generators/compositions.py's cases that a build miscounted (each circuit
a qubit or two past its lemma, exact: a product's right factor whose registers past what it is given hold what it
postselects while the left runs, a narrow product's left factor given less than the rows it could draw), and an LCU's
branches that each draw their own fresh qubits for a middle register (one pool, as the blocks' terms do), and
two cases that follow up the same fix (a ⊕ that drops the rest of its pool, a ⊗ whose outputs the pool covers)."""
import json

import numpy as np
import pytest

import corpus_compile as C
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

GENERATED = [  # compositions.py seed 1: the shortest a build miscounted
    '((-1) * (((-1) * [| ((i * j + 1) mod 5) - 2 | i : Range 3, j : Range 8 |]) @ ([| (i + j + 1) mod 4 | i : Range 8, '
    'j : Range 2 |] @ [| [i <= j] | i : Range 2, j : Range 8 |])))',
    '((([| [j == 0] * (i + 1) | i : Range 3, j : Range 2 |] @ [| ((i * j + 1) mod 5) - 2 | i : Range 2, j : Range 6 |]) '
    '@ [| [i == j] | i : Range 6, j : Range 4 |]) @ [| [i == j] | i : Range 4, j : Range 16 |])',
    '([| (i + j + 1) mod 4 | i : Range 16, j : Range 2 |] @ ([| [i <= j] | i : Range 2, j : Range 3 |] + ([| ((i + 2 * j) '
    'mod 3) - 1 | i : Range 2, j : Range 16 |] @ [| ((i + 2 * j) mod 3) - 1 | i : Range 16, j : Range 3 |])))',
    '((-3/4) * (([| ((i + 2 * j) mod 3) - 1 | i : Range 2, j : Range 6 |] @ [| 1 | i : Range 6, j : Range 3 |]) @ ([| [j '
    '== 0] * (i + 1) | i : Range 3, j : Range 2 |] @ [| 1 | i : Range 2, j : Range 4 |]))) kron [| [j == 0] * (i + 1) | '
    'i : Range 2, j : Range 3 |]',
    '([| 1 | i : Range 2, j : Range 8 |] + (([| ((i * j + 1) mod 5) - 2 | i : Range 2, j : Range 8 |] + [| (i + j + 1) '
    'mod 4 | i : Range 2, j : Range 8 |]) @ ([| ((i + 2 * j) mod 3) - 1 | i : Range 8, j : Range 16 |] @ [| ((i + 2 * j) '
    'mod 3) - 1 | i : Range 16, j : Range 8 |])))',
    '(([| [i == j] | i : Range 4, j : Range 16 |] @ ([| [i + j == 3] | i : Range 16, j : Range 3 |] @ [| [i <= j] | i : '
    'Range 3, j : Range 16 |])) + (((1/2) * [| [i <= j] | i : Range 4, j : Range 16 |]) + ([| (i + j + 1) mod 4 | i : '
    'Range 4, j : Range 4 |] @ [| [i == j] * (i + 1) | i : Range 4, j : Range 16 |])))',
]
# an LCU's branches, each a product whose middle (n qubits) is wider than its ends (one): parametric, so that no dense
# leaf takes the sum whole
A = '[| (j + 1) * [i == j mod 2] | i : Range 2, j : Qubits n |]'
B = '[| [i mod 2 == j] | i : Qubits n, j : Range 2 |]'
A2 = '[| [i == j mod 2] | i : Range 2, j : Qubits n |]'
B2 = '[| (i + 1) * [i mod 2 == j] | i : Qubits n, j : Range 2 |]'
C2 = '[| (i.1 + 2 * j.2 + 1) * [i.1 <= j.1] | i, j : Range 2 * Range 2 |]'
P = '[| [i == j mod 4] | i : Range 4, j : Qubits n |]'
Q = '[| (i + 1) * [i mod 4 == j] | i : Qubits n, j : Range 4 |]'
NEIGHBOURS = [
    f'param n >= 2\n({A} @ {B}) + ({A2} @ {B2})',                             # two branches
    f'param n >= 2\n({A} @ {B}) + ({A2} @ {B2}) + (1/2) * ({A} @ {B2})',      # three: a sum of a sum
    # the fix's follow-up: a ⊕ whose body is wider than its ends, under a branch (the pool's rest its body's), and a
    # ⊗ of a column and a row beside a wide product (its outputs drawn from the pool: its data register)
    f'param n >= 2\n(dsum a : Range 2. ({A} @ {B})) + {C2}',
    f'param n >= 2\n(dsum a : Range 2. ({A} @ {B})) + (dsum a : Range 2. ({A2} @ {B2}))',
    f'param n >= 2\n([| i + 1 | i : Range 4, u : Unit |] kron [| j + 2 | u : Unit, j : Range 4 |]) + ({P} @ {Q})',
]
POINT = {'n': 3}


@pytest.mark.parametrize('src', GENERATED + NEIGHBOURS)
def test_the_circuit_keeps_the_qubits_its_lemma_counts(src):
    prog = marble.check_source(src + '\n')
    point = POINT if src.startswith('param') else {}
    text, blocks, _, _ = compiler.simulate(core_mlir.program(prog), {p: [str(v)] for p, v in point.items()}, {},
                                              False, False)
    report = json.loads(text)
    head = report['frontier'][0]
    circuit = report['circuits'][0]
    lemma = int(head['qubits']['at'][0])
    if head['countsAre'][0] == 'exact':
        assert int(circuit['qubits']) == lemma, head['realization'][:160]
    else:
        assert int(circuit['qubits']) <= lemma, head['realization'][:160]
    rows, cols, entries, error, _ = blocks[0]
    assert not error, error
    alpha = float(head['alpha']['decimal'][0])
    assert C.compare(prog, point, {}, np.array(entries, dtype=complex).reshape(rows, cols), alpha) is None
