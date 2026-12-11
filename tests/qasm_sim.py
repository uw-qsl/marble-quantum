"""A statevector simulator of the OpenQASM 3 the compiler writes (test-only, numpy), reading it by OpenQASM 3's rules and
sharing no code with the compiler: what OpenQASM 3 would read differently, or not at all,
is an error.

The subset: `qubit[n] name;`, `bit m;`, the gates x z h s sdg t tdg swap ry rz rx p and gphase under `ctrl`/`negctrl`
modifiers (`ctrl(2) @ negctrl @ x a, b, c;`: the controls first, in modifier order), cz, `m = measure q;` and
`if (m) { ... }`. An angle is an expression in `pi`, integer and floating literals, `*`, `/`, `+`, `-` and
parentheses, typed as OpenQASM 3 types it: an integer literal is an int, a literal with a point or an exponent and pi
are floats, int / int is an integer division (truncated), an operation with a float operand a float one. Anything else
is an error: `const`, a function call (sqrt, arccos), `**`, `^`, an identifier. A gate's angle must lie in [0, 2π):
OpenQASM 3 types a parameter as an angle modulo 2π, so a reader that reduces it and one that does not agree only there
(a rotation outside it changes its sign under a control). The output qubits and the ones to postselect are read from the
comments `// output, lowest bit first: ...` and `// postselect on |0>: ...`.

block(text, outcome) runs every column: the data register `data` holding the column, all else |0>, each measurement
taking the outcome `outcome` (one for all, or a sequence taken in turn; the state projected and scaled by sqrt(2): the outcomes of the AND uncompute are equally likely
whatever the state, since its target is a function of qubits the other terms differ in), and gives
B[r][c] = <r on the output, 0 on every other qubit| U |c on data, 0 elsewhere>.
"""
import math
import re

import numpy as np

GATES = {
    'x': np.array([[0, 1], [1, 0]]), 'z': np.array([[1, 0], [0, -1]]),
    'h': np.array([[1, 1], [1, -1]]) / np.sqrt(2), 's': np.diag([1, 1j]), 'sdg': np.diag([1, -1j]),
    't': np.diag([1, np.exp(1j * np.pi / 4)]), 'tdg': np.diag([1, np.exp(-1j * np.pi / 4)]),
}


class QasmError(Exception):
    pass


TOKEN = re.compile(r'\s*(?:(?P<float>(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)|(?P<int>\d+)|'
                   r'(?P<pi>pi\b)|(?P<op>[*/()+-])|(?P<other>\S))')


def angle(text):
    """An angle expression's value as OpenQASM 3 reads it (int / int an integer division), a float."""
    tokens = []
    for m in TOKEN.finditer(text):
        if m.group('other'):
            raise QasmError(f'an angle outside the subset: {text!r}')
        tokens.append(next((k, v) for k, v in m.groupdict().items() if v is not None))
    at = 0

    def peek():
        return tokens[at] if at < len(tokens) else (None, None)

    def operand():
        nonlocal at
        kind, value = peek()
        at += 1
        if kind == 'float':
            return float(value), False
        if kind == 'int':
            return int(value), True
        if kind == 'pi':
            return math.pi, False
        if (kind, value) == ('op', '-'):
            v, is_int = operand()
            return -v, is_int
        if (kind, value) == ('op', '('):
            v = expression()
            if peek() != ('op', ')'):
                raise QasmError(f'unbalanced parenthesis in {text!r}')
            at += 1
            return v
        raise QasmError(f'an angle outside the subset: {text!r}')

    def term():
        nonlocal at
        left = operand()
        while peek() in (('op', '*'), ('op', '/')):
            op = peek()[1]
            at += 1
            right = operand()
            if left[1] and right[1]:  # int op int: an int, a quotient truncated
                if op == '/':
                    if right[0] == 0:
                        raise QasmError(f'an integer division by 0 in {text!r}')
                    q = abs(left[0]) // abs(right[0])
                    left = (q if (left[0] >= 0) == (right[0] >= 0) else -q, True)
                else:
                    left = (left[0] * right[0], True)
            else:
                a, b = float(left[0]), float(right[0])
                left = (a * b if op == '*' else a / b, False)
        return left

    def expression():
        nonlocal at
        left = term()
        while peek() in (('op', '+'), ('op', '-')):
            op = peek()[1]
            at += 1
            right = term()
            left = (left[0] + right[0] if op == '+' else left[0] - right[0], left[1] and right[1])
        return left

    value = expression()
    if at != len(tokens):
        raise QasmError(f'trailing tokens in {text!r}')
    theta = float(value[0])
    if not 0 <= theta < 2 * math.pi:
        raise QasmError(f'an angle outside [0, 2π): {text!r} reads {theta}')
    return theta


def rotation(name, theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    if name == 'rx':
        return np.array([[c, -1j * s], [-1j * s, c]])
    if name == 'ry':
        return np.array([[c, -s], [s, c]])
    if name == 'rz':
        return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])
    return np.diag([1, np.exp(1j * theta)])  # p


class Program:
    def __init__(self, text):
        self.lines = [line.strip() for line in text.splitlines() if line.strip()]
        self.qubits = {}      # 'name[k]' -> position
        self.output = []
        self.postselected = []
        self.body = []
        self.parse()

    def parse(self):
        assert self.lines[0] == 'OPENQASM 3.0;' and self.lines[1] == 'include "stdgates.inc";'
        for line in self.lines[2:]:
            if not line.startswith('//') and '//' in line:  # a statement's trailing comment: its exact form
                line = line.split('//', 1)[0].strip()
            if line.startswith('// output, lowest bit first: '):
                self.output = [] if line.endswith('(none)') else line.split(': ', 1)[1].split(', ')
            elif line.startswith('// postselect on |0>: '):
                self.postselected = [] if line.endswith('(none)') else line.split(': ', 1)[1].split(', ')
            elif line.startswith('//'):
                continue
            elif (m := re.fullmatch(r'qubit\[(\d+)\] (\w+);', line)):
                for k in range(int(m[1])):
                    self.qubits[f'{m[2]}[{k}]'] = len(self.qubits)
            elif line == 'bit m;':
                continue
            elif line.startswith(('const ', 'float', 'angle', 'input ', 'def ', 'gate ')):
                raise QasmError(f'a declaration outside the subset: {line}')
            else:
                self.body.append(line)


def gate_matrix(name, args):
    if name in GATES:
        if args is not None:
            raise QasmError(f'{name} takes no angle')
        return GATES[name]
    if name in ('rx', 'ry', 'rz', 'p'):
        if args is None:
            raise QasmError(f'{name} without its angle')
        return rotation(name, angle(args))
    raise QasmError(f'a gate outside the subset: {name}')


def run(program, column, outcome):
    n = len(program.qubits)
    index = np.arange(1 << n)
    state = np.zeros(1 << n, dtype=complex)
    data = [program.qubits[f'data[{k}]'] for k in range(sum(q.startswith('data[') for q in program.qubits))]
    state[sum(((column >> k) & 1) << p for k, p in enumerate(data))] = 1
    bit = None
    taken = 0  # the measurements so far: each takes `outcome` (one for all) or its item, in turn
    body = iter(program.body)
    skipping = False
    for line in body:
        if line == '}':
            skipping = False
            continue
        if skipping:
            continue
        if (m := re.fullmatch(r'm = measure (\S+);', line)):
            p = program.qubits[m[1]]
            taking = outcome if isinstance(outcome, int) else outcome[taken % len(outcome)]
            taken += 1
            keep = ((index >> p) & 1) == taking
            probability = np.sum(np.abs(state[keep]) ** 2) / max(np.sum(np.abs(state) ** 2), 1e-300)
            if abs(probability - 0.5) > 1e-9:
                raise QasmError(f'the AND uncompute measures with probability {probability}, not 1/2')
            state = np.where(keep, state, 0) * np.sqrt(2)
            bit = taking
            continue
        if (m := re.fullmatch(r'if \(m\) \{', line)):
            skipping = not bit
            continue
        state = gate(program, state, index, line)
    return state


def gate(program, state, index, line):
    m = re.fullmatch(r'((?:(?:ctrl|negctrl)(?:\(\d+\))? @ )*)(\w+)(?:\((.*)\))? ?(.*);', line)
    if m is None:
        raise QasmError(f'a statement outside the subset: {line}')
    modifiers, name, args, operands = m[1], m[2], m[3], [o for o in m[4].split(', ') if o]
    positions = [program.qubits[o] for o in operands]
    controls = []
    for kind, count in re.findall(r'(ctrl|negctrl)(?:\((\d+)\))? @ ', modifiers):
        controls += [(kind == 'ctrl')] * int(count or 1)
    if name == 'cz':
        controls, name = [True], 'z'
    mask = value = 0
    for want, p in zip(controls, positions):
        mask |= 1 << p
        value |= (1 << p) if want else 0
    targets = positions[len(controls):]
    live = (index & mask) == value
    if name == 'gphase':
        return np.where(live, state * np.exp(1j * angle(args)), state)
    if name == 'swap':
        a, b = targets
        swapped = np.where(((index >> a) & 1) != ((index >> b) & 1), index ^ ((1 << a) | (1 << b)), index)
        out = state.copy()
        out[index[live]] = state[swapped[live]]
        return out
    u = gate_matrix(name, args)
    (t,) = targets
    zero = live & (((index >> t) & 1) == 0)
    i0, i1 = index[zero], index[zero] | (1 << t)
    out = state.copy()
    out[i0] = u[0, 0] * state[i0] + u[0, 1] * state[i1]
    out[i1] = u[1, 0] * state[i0] + u[1, 1] * state[i1]
    return out


def block(text, outcome=0):
    """The block B[r][c] of the program `text`, with the measurements taking `outcome`."""
    program = Program(text)
    width = sum(q.startswith('data[') for q in program.qubits)
    outputs = [program.qubits[q] for q in program.output]
    rest = [p for q, p in program.qubits.items() if q not in program.output]
    out = np.zeros((1 << len(outputs), 1 << width), dtype=complex)
    for c in range(1 << width):
        state = run(program, c, outcome)
        for key in np.nonzero(np.abs(state) > 0)[0]:
            if any((key >> p) & 1 for p in rest):
                continue
            r = sum(((key >> p) & 1) << k for k, p in enumerate(outputs))
            out[r, c] += state[key]
    return out
