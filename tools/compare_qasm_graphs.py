#!/usr/bin/env python3
"""tools/compare_qasm_graphs.py: two written circuits (OpenQASM 3 files) compared as circuits: the same declarations,
outputs and postselections, and the same gates on the same qubits, where the order of two gates may differ only when
they act on disjoint qubits. The check a construction rewritten in the circuit vocabulary falls back on where byte
identity would need an order no general verb fixes (each such construction is approved by hand).

    .venv/bin/python tools/compare_qasm_graphs.py OLD.qasm NEW.qasm

Each gate statement is one node, an AND uncompute block (`m = measure q; if (m) { ... }`) one node over every qubit it
names, and an uncontrolled global phase acts on nothing (the phases are compared as a list sorted by text). Two files
are equal when a statement whose qubits have it next in the first file always has an identical statement next on the
same qubits in the second, until both are empty.

Exit status: 0 equal as circuits, 1 different (the first difference is printed), 2 on a usage error.
"""
from __future__ import annotations

import re
import sys
from collections import deque
from pathlib import Path

QUBIT = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]')
HEADER_PREFIXES = ('OPENQASM', 'include', 'qubit[', 'qubit ', 'bit ', 'bit[')
KEPT_COMMENTS = ('// output', '// postselect')


def statements(text: str) -> tuple[list[str], list[str], list[str]]:
    """The file's declarations and kept comments, its global phases and its gate statements, in order."""
    declarations: list[str] = []
    phases: list[str] = []
    gates: list[str] = []
    lines = [line.strip() for line in text.splitlines()]
    position = 0
    while position < len(lines):
        line = lines[position]
        position += 1
        if not line:
            continue
        if line.startswith(HEADER_PREFIXES) or line.startswith(KEPT_COMMENTS):
            declarations.append(line)
            continue
        if line.startswith('//'):
            continue
        code = line.split('//', 1)[0].strip()
        if '= measure' in code:
            block = [code]
            while position < len(lines) and not lines[position].startswith('}'):
                block.append(lines[position].split('//', 1)[0].strip())
                position += 1
            position += 1
            gates.append(' '.join(block) + ' }')
            continue
        if code.startswith('gphase') and not QUBIT.search(code):
            phases.append(code)
            continue
        gates.append(code)
    return declarations, sorted(phases), gates


def wires(statement: str) -> list[str]:
    return sorted({f'{name}[{index}]' for name, index in QUBIT.findall(statement)})


def first_difference(old: str, new: str) -> str | None:
    """None when the two files are equal as circuits, else the first difference found."""
    old_declarations, old_phases, old_gates = statements(old)
    new_declarations, new_phases, new_gates = statements(new)
    if old_declarations != new_declarations:
        return f'declarations differ: {old_declarations} != {new_declarations}'
    if old_phases != new_phases:
        return f'global phases differ: {old_phases} != {new_phases}'
    if len(old_gates) != len(new_gates):
        return f'{len(old_gates)} gates against {len(new_gates)}'

    def queues(gates: list[str]) -> dict[str, deque[int]]:
        by_wire: dict[str, deque[int]] = {}
        for index, gate in enumerate(gates):
            for wire in wires(gate):
                by_wire.setdefault(wire, deque()).append(index)
        return by_wire

    old_queues, new_queues = queues(old_gates), queues(new_gates)
    if set(old_queues) != set(new_queues):
        return f'the files act on different qubits: {sorted(set(old_queues) ^ set(new_queues))}'
    old_done = [False] * len(old_gates)
    new_done = [False] * len(new_gates)

    def ready(gates: list[str], done: list[bool], by_wire: dict[str, deque[int]], index: int) -> bool:
        return not done[index] and all(by_wire[wire] and by_wire[wire][0] == index for wire in wires(gates[index]))

    def pop(gates: list[str], done: list[bool], by_wire: dict[str, deque[int]], index: int) -> None:
        done[index] = True
        for wire in wires(gates[index]):
            by_wire[wire].popleft()

    pending_new: dict[str, list[int]] = {}
    for index, gate in enumerate(new_gates):
        pending_new.setdefault(gate, []).append(index)
    for index, gate in enumerate(old_gates):
        # The old file's gates in their order are always ready in turn: each wire's earlier gates came before.
        if not wires(gate):
            candidates = [k for k in pending_new.get(gate, []) if not new_done[k]]
            if not candidates:
                return f'gate {index} ({gate}) has no counterpart'
            new_done[candidates[0]] = True
            continue
        match = next((k for k in pending_new.get(gate, []) if ready(new_gates, new_done, new_queues, k)), None)
        if match is None:
            return f'gate {index} ({gate}) is not next on its qubits in the second file'
        pop(old_gates, old_done, old_queues, index)
        pop(new_gates, new_done, new_queues, match)
    return None


def main(arguments: list[str]) -> int:
    if len(arguments) != 2:
        print(__doc__.split('\n\n')[1], file=sys.stderr)
        return 2
    difference = first_difference(Path(arguments[0]).read_text(), Path(arguments[1]).read_text())
    if difference is None:
        print('equal as circuits')
        return 0
    print(difference)
    return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
