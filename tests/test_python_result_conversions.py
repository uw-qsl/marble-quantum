"""What a Python user needs to check a compiled program without a .mb file: the circuit with its measurements written
as gates (`result.circuit().unitary_qasm()`, the CLI's `.unitary.qasm` file), and an exact value as a complex number
(`complex(entry)` of a `program.matrix()` entry). Before, the unitary circuit came only from `marble compile` on a
.mb file, and `complex(...)` of a nonreal value raised "only real numbers are ordered"."""
import cmath

import pytest

import marble_quantum as marble


@marble.program
def shifted_sum(n: marble.Size):
    N = 2 ** n
    return [[2 * (i == j) + marble.i * (j == (i + 1) % N) for j in range(N)] for i in range(N)]


def test_a_circuit_has_its_unitary_form():
    circuit = shifted_sum.compile(n=2).circuit()
    assert 'measure' in circuit.qasm(), 'the program was chosen for a circuit that measures'
    unitary = circuit.unitary_qasm()
    assert unitary != circuit.qasm() and 'measure' not in unitary and 'if (' not in unitary
    assert 'postselect on |0>' in unitary


def test_a_circuits_unitary_form_encodes_the_matrix():
    qiskit = pytest.importorskip('qiskit')
    import numpy as np
    from qiskit import qasm3
    from qiskit.quantum_info import Operator
    result = shifted_sum.compile(n=2)
    operator = Operator(qasm3.loads(result.circuit().unitary_qasm())).data
    want = np.array([[complex(entry) for entry in row] for row in shifted_sum.matrix(n=2)])
    block = operator[:4, :4] * complex(result.alpha)
    assert np.abs(block - want).max() < 1e-9, block


def test_an_exact_value_is_a_complex_number():
    assert complex(marble.i) == 1j
    assert complex(marble.sqrt(-4)) == 2j
    assert abs(complex(marble.root_of_unity(1, 8)) - cmath.exp(2j * cmath.pi / 8)) < 1e-15
    assert complex(marble.sqrt(2)) == complex(float(marble.sqrt(2)), 0.0)
