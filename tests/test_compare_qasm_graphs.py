"""tools/compare_qasm_graphs.py: written circuits equal as circuits when only gates on disjoint qubits change order.
Class test: every order of a generated circuit's gates that keeps each qubit's order is equal; moving a gate past one
that shares a qubit, changing an angle, a control or a postselected qubit is a difference."""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import compare_qasm_graphs as graphs  # noqa: E402

HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4] q;\nbit m;\n'
FOOTER = '// output, lowest bit first: q[0], q[1]\n// postselect on |0>: q[3]\n'


def circuit(gates: list[str]) -> str:
    return HEADER + ''.join(gate + '\n' for gate in gates) + FOOTER


def generated(seed: int, count: int = 14) -> list[str]:
    rng = random.Random(seed)
    gates = []
    for _ in range(count):
        kind = rng.choice(['h', 'x', 'ry', 'cx', 'and', 'phase'])
        a, b = rng.sample(range(4), 2)
        if kind == 'h':
            gates.append(f'h q[{a}];')
        elif kind == 'x':
            gates.append(f'x q[{a}];')
        elif kind == 'ry':
            gates.append(f'ry(pi/{rng.randint(2, 9)}) q[{a}];')
        elif kind == 'cx':
            gates.append(f'ctrl @ x q[{a}], q[{b}];')
        elif kind == 'and':
            gates.append(f'm = measure q[{a}];\nif (m) {{\n  x q[{b}];\n  cz q[{b}], q[{a}];\n  x q[{b}];\n}}')
        else:
            gates.append(f'gphase(pi/{rng.randint(2, 9)});')
    return gates


def reorderings(gates: list[str], rng: random.Random) -> list[str]:
    """A random topological order of the gates' dependency graph (phases anywhere)."""
    remaining = list(range(len(gates)))
    order = []
    while remaining:
        ready = [i for i in remaining
                 if not any(j < i and set(graphs.wires(gates[j])) & set(graphs.wires(gates[i])) for j in remaining)]
        pick = rng.choice(ready)
        remaining.remove(pick)
        order.append(gates[pick])
    return order


def test_every_order_that_keeps_each_qubits_order_is_equal():
    for seed in range(60):
        gates = generated(seed)
        rng = random.Random(1000 + seed)
        for _ in range(5):
            assert graphs.first_difference(circuit(gates), circuit(reorderings(gates, rng))) is None, seed


def test_a_gate_moved_past_one_on_a_shared_qubit_is_a_difference():
    gates = ['h q[0];', 'ctrl @ x q[0], q[1];', 'x q[2];']
    assert graphs.first_difference(circuit(gates), circuit(['ctrl @ x q[0], q[1];', 'h q[0];', 'x q[2];']))
    assert graphs.first_difference(circuit(gates), circuit(['x q[2];', 'h q[0];', 'ctrl @ x q[0], q[1];'])) is None


def test_angles_controls_postselections_and_counts_are_compared():
    gates = ['ry(pi/3) q[0];', 'ctrl @ x q[0], q[1];']
    assert graphs.first_difference(circuit(gates), circuit(['ry(pi/4) q[0];', 'ctrl @ x q[0], q[1];']))
    assert graphs.first_difference(circuit(gates), circuit(['ry(pi/3) q[0];', 'negctrl @ x q[0], q[1];']))
    assert graphs.first_difference(circuit(gates), circuit(gates + ['x q[3];']))
    other = circuit(gates).replace('postselect on |0>: q[3]', 'postselect on |0>: q[2]')
    assert graphs.first_difference(circuit(gates), other)


def test_global_phases_are_compared_as_a_list_in_any_order():
    first = ['gphase(pi/2);', 'h q[0];', 'gphase(pi/3);']
    assert graphs.first_difference(circuit(first), circuit(['gphase(pi/3);', 'h q[0];', 'gphase(pi/2);'])) is None
    assert graphs.first_difference(circuit(first), circuit(['gphase(pi/2);', 'h q[0];']))
