"""A counted OpenQASM file's T and R from the file alone: the compiler's code is not
used. After the ladders are written (Qasm.cpp), every gate has at most one control but the temporary AND, a doubly
controlled X onto a fresh qubit (4 T); the measured uncompute is free. A gate with one control costs: H 2 T;
a controlled Ry or Rz two rotations at ±θ/2, a controlled P three, at θ/2, −θ/2 and θ/2, a controlled global phase one
rotation on the control; X, Z free; S, S†, T, T† as the phases they are. A rotation is Clifford at a multiple of π/2, T at
an odd multiple of π/4, otherwise R; a literal that is not a multiple of π written as `pi*p/q` is R (0.0 is Clifford).

And its Cliffords by the cost models' Clifford+T expansion (Count.h), from the file alone too,
statement by statement: a Pauli (X, Z, a negative control's flips, the uncompute's reset) free; CNOT and CZ one each;
H, S and S† alone one each, T and T† none; a SWAP three CNOTs; H under a control 3 (S†·H, T†, CNOT, T, H·S); a
controlled Ry, Rz or P its two CNOTs and its rotations; the temporary AND 6 (H, T, four CNOTs, T† and T between them,
H·S); a rotation about Z (P, S, S†, T, T†, a controlled phase's three, a controlled global phase's) by its residue: an
odd multiple of π/2 (S, S†) 1, else none (I, Z, T, T† up to Z); about another axis (Ry, Rz) its normal form's bound,
1 at a multiple of π/2, 2 at an odd multiple of π/4; an R none. The measured uncompute is its statements: H, the
measurement (no gate), on a 1 the CZ and the X's."""
import re
from fractions import Fraction

AND_T = 4
AND_CLIFFORDS = 6  # the temporary AND's expansion (Count.h's kAndCliffords), written here from the expansion itself
CONTROLLED_H_CLIFFORDS = 3
CONTROLLED_ROTATION_CLIFFORDS = 2  # the two CNOTs about a controlled rotation's rotations
SWAP_CLIFFORDS = 3
ROTATION_CLIFFORDS = {'clifford': 1, 't': 2, 'r': 0}  # about Ry or Rz's axis: n + 1 for T-count n, an R its synthesis's


def z_cliffords(angle):
    """A phase's Cliffords by its residue: 1 at an odd multiple of π/2 (S, S†), else none."""
    k = multiple(angle)
    return 1 if k is not None and (k * 2).denominator == 1 and (k * 2).numerator % 2 == 1 else 0

STATEMENT = re.compile(r'^(?P<mods>(?:(?:ctrl|negctrl)(?:\((?P<n>\d+)\))? @ )*)(?P<gate>[a-z]+)(?:\((?P<angle>[^)]*)\))? ?(?P<rest>[^;]*);$')
PI = re.compile(r'pi(?:\*(\d+)(?:\.0)?)?(?:/(\d+)(?:\.0)?)?$')


def multiple(angle):
    """θ/π where the literal is a rational multiple of π (0.0 is 0), else None."""
    angle = angle.strip()
    if angle in ('0.0', '0'):
        return Fraction(0)
    m = PI.match(angle)
    return Fraction(int(m[1] or 1), int(m[2] or 1)) if m else None


def rotation(angle):
    """'clifford', 't' or 'r' for a rotation by the literal's angle (in units of π: a multiple of 1/2, an odd multiple of
    1/4)."""
    k = multiple(angle)
    if k is None:
        return 'r'
    quarters = k * 4
    if quarters.denominator != 1:
        return 'r'
    return 'clifford' if quarters.numerator % 2 == 0 else 't'


def halved(angle, sign=1):
    """The literal of ±θ/2, as a multiple of π (a decimal stays a decimal: R)."""
    k = multiple(angle)
    if k is None:
        return angle
    half = abs(k) / 2  # a rotation's class is its angle's magnitude's
    return 'pi*%d/%d' % (half.numerator, half.denominator) if half else '0.0'


def counts(text):
    """(t, r, cliffords) of a counted file."""
    t = r = c = 0
    for line in text.splitlines():
        line = line.split('//')[0].strip()
        m = STATEMENT.match(line)
        if m is None or m['gate'] in ('qubit', 'bit', 'include', 'if') or line.startswith(('OPENQASM', 'qubit', 'bit')):
            continue
        controls = 0
        for mod in re.finditer(r'(ctrl|negctrl)(?:\((\d+)\))?', m['mods']):
            controls += int(mod[2] or 1)
        gate, angle = m['gate'], m['angle']

        def add(literal, about_z):
            nonlocal t, r, c
            kind = rotation(literal)
            t += kind == 't'
            r += kind == 'r'
            c += z_cliffords(literal) if about_z else ROTATION_CLIFFORDS[kind]

        if controls >= 2:
            assert gate == 'x' and controls == 2, line  # the temporary AND, the only gate under two controls
            t += AND_T
            c += AND_CLIFFORDS
        elif gate == 'cz':  # the measured uncompute's correction
            c += 1
        elif gate in ('x', 'z'):
            c += 1 if controls else 0
        elif gate == 'swap':
            c += SWAP_CLIFFORDS
        elif gate == 'h':
            t += 2 if controls else 0
            c += CONTROLLED_H_CLIFFORDS if controls else 1
        elif gate in ('s', 'sdg', 't', 'tdg'):
            sign = -1 if gate.endswith('dg') else 1
            theta = 'pi*%d/%d' % ((1, 2) if gate[0] == 's' else (1, 4))
            if not controls:
                add(theta, True)  # S a Clifford gate, T its T and no Clifford
            else:
                c += CONTROLLED_ROTATION_CLIFFORDS
                for s in (1, -1, 1):
                    add(halved(theta, s * sign), True)
        elif gate in ('ry', 'rz'):
            if not controls:
                add(angle, False)
            else:
                c += CONTROLLED_ROTATION_CLIFFORDS
                add(halved(angle, 1), False)
                add(halved(angle, -1), False)
        elif gate == 'p':
            if not controls:
                add(angle, True)
            else:
                c += CONTROLLED_ROTATION_CLIFFORDS
                for s in (1, -1, 1):
                    add(halved(angle, s), True)
        elif gate == 'gphase':
            if controls:
                add(angle, True)
    return t, r, c


def count(text):
    """(t, r) of a counted file."""
    t, r, _ = counts(text)
    return t, r


QUBITS = re.compile(r"qubit\[(\d+)\] \w+;")
WIRES = re.compile(r"\w+\[\d+\]")
MEASURE = re.compile(r"(\w+) = measure (\w+\[\d+\]);")
CONDITION = re.compile(r"if \((\w+)\) \{")


def layout_counts(text):
    """Count gate statements, declared wires and gate layers in the counted file.

    A measurement establishes a dependency without adding a gate layer.
    Conditional gates are all counted and depend on the measured bit.
    """
    gates = qubits = depth = condition = 0
    layers = {}
    measured = {}
    for line in text.splitlines():
        line = line.split("//", 1)[0].strip()
        if match := QUBITS.fullmatch(line):
            qubits += int(match[1])
        elif match := MEASURE.fullmatch(line):
            measured[match[1]] = layers.get(match[2], 0)
        elif match := CONDITION.fullmatch(line):
            condition = measured[match[1]]
        elif line == "}":
            condition = 0
        elif STATEMENT.fullmatch(line) and not line.startswith(("qubit", "bit", "include", "OPENQASM")):
            gates += 1
            wires = WIRES.findall(line)
            if wires:
                layer = max(condition, *(layers.get(wire, 0) for wire in wires)) + 1
                layers.update(dict.fromkeys(wires, layer))
                depth = max(depth, layer)
    return gates, qubits, depth
