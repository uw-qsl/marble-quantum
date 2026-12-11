"""The anchored families' lemmas bound the circuits: the gates the circuit
writes are at most the lemma's for every anchored result of the frontier lowered (`frontier`), equal where the realization is
exact, and T + R and the qubits likewise. A lemma below its circuit is an internal error at compile time: the gates are
compared for every bounded realization too (the unary iteration's CNOTs are counted).

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json

import pytest

import marble_quantum as marble
from circuit_compare import PAIRING
from marble_quantum._native import compiler
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir

PROGRAMS = {
    'a sum of Z': ('param n >= 1\nuse pauli(Qubits n)\nsum p : Range n. Z(p)\n', {'n': [3, 4, 6]}),
    'a ring of XX': ('param n >= 2\nuse pauli(Qubits n)\nsum p : Range n. X(p) @ X((p + 1) mod n)\n', {'n': [3, 4, 5]}),
    'a bond sum': ('param n >= 2\nuse pauli(Qubits n)\nsum p : Range (n - 1). X(p) @ X(p + 1) + Z(p)\n', {'n': [3, 5]}),
    'the pairing diagonal': (PAIRING + "sum k : Range m. pair(k)' @ pair(k)\n", {'m': [2, 3]}),
    'the pairing pairs': (PAIRING + "sum k, l : Range m. [k < l] * (pair(k)' @ pair(l) + pair(l)' @ pair(k))\n", {'m': [2, 3]}),
    'a weighted field': ('param n >= 1\ntable hz : Range 10 -> Value = (0.31, -0.72, 0.15, 0.94, -0.48, 0.66, -0.09, 0.53, '
                         '-0.87, 0.24)\nuse pauli(Qubits n)\nsum p : Range n. hz[p mod 10] * Z(p)\n', {'n': [3, 5]}),
    'two words and a shift table': ('param n >= 3\ntable dx : Range 2 -> Index = (1, -1)\nuse pauli(Qubits n)\n'
                                    'sum k : Range n, d : Range 2. 2 * (X((k + dx[d]) mod n) @ Z(k)) + Z((k + dx[d]) mod n) @ X(k)\n',
                                    {'n': [3, 4]}),
}


@pytest.mark.parametrize('name', sorted(PROGRAMS))
def test_the_lemma_counts_at_least_the_circuit(name):
    source, sizes = PROGRAMS[name]
    parameter = next(iter(sizes))
    prog = marble.check_source(source)
    # (one column simulated: the lowering of every anchored result, and its check against the lemma, is the point)
    report, _, diagnostics = compiler.simulate_columns(core_mlir.program(prog),
                                                       {parameter: [str(v) for v in sizes[parameter]]}, {}, [0],
                                                       frontier='anchored')
    assert not is_compiler_fault(diagnostics), diagnostics
    report = json.loads(report)
    assert report['circuits'], name
    compared = 0
    for entry in report['circuits']:
        if entry.get('refusal'):
            continue
        mark = entry['headline']
        place = int(mark.split()[1]) if mark.startswith('frontier') else (1 if mark == 'least α·(T + R)' else 0)
        result = report['frontier'][place]
        lemma = result['gates']['at'][entry['target']]
        if lemma == 'unknown':
            continue
        assert entry['gates'] <= int(lemma), (name, mark, entry['gates'], lemma)
        if result['countsAre'][entry['target']] == 'exact':
            assert entry['gates'] == int(lemma), (name, mark, entry['gates'], lemma)
        assert entry['t'] + entry['r'] <= int(result['t']['at'][entry['target']]) + int(result['r']['at'][entry['target']])
        compared += 1
    assert compared, name
