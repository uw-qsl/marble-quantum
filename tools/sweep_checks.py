"""The criteria of the 2^100 sweep, each a function of the rungs' records or of the top
rung's compilation. A criterion's result is a short word, `ok` or what is wrong, with the reason after a colon where
there is one: "refused: ...", "unchecked: ...", "differs: ...", "grows: ..."."""
from __future__ import annotations

import math
import warnings
from fractions import Fraction

import sweep_closed

DEPTH_DEGREE = 3    # depth within (k / k0)^3 of the first rung's: polynomial in the register's bits
FLAT = 4            # the work as small as at the first rung within this factor: flat
READBACK_PHASE = 1e-9  # the readers' global phases agree within this, mod 2 pi (doubles)
READBACK_LINES = 1 << 17  # the lines of a file the readers read back here; past it, not read back


def flat(rungs: list[dict]) -> str:
    """Flatness: the e-graph's classes and nodes the same at every rung; marble_math's steps and the bits of the
    largest exact number within FLAT of the first rung's (flat), or within (k / k0)^2, k the register's bits (polylog
    in N), else growing."""
    done = [r for r in rungs if 'work' in r]
    if len(done) < len(rungs):
        return f'unmeasured: {len(rungs) - len(done)} of {len(rungs)} rungs refused'
    first = done[0]
    if any(r['work'][key] != first['work'][key] for r in done for key in ('classes', 'nodes')):
        return 'grows: ' + ', '.join(f"{key} {[r['work'][key] for r in done]}" for key in ('classes', 'nodes'))
    words = []
    for key in ('steps', 'bits'):
        base = max(first['work'][key], 1)
        worst = 'flat'
        for r in done:
            ratio = Fraction(r['work'][key], base)
            if ratio > Fraction(r['bits'], first['bits']) ** 2:
                return f"grows: {key} {[x['work'][key] for x in done]} at the bits {[x['bits'] for x in done]}"
            if ratio > FLAT:
                worst = 'polylog'
        words.append(f'{key} {worst}')
    return 'ok: ' + ', '.join(words)


def alpha(top: dict, program: dict) -> str:
    """α: exact and equal to expected.json's closed form at the top size, its decimal from a ball. The
    closed form is a route's, not always the least α's: it passes when the headline or any member of the frontier has it,
    and a headline below it is a better route (named), above it the route is not built."""
    head = top.get('headline')
    if head is None:
        return 'unmeasured: no frontier at the top size'
    if head['alpha'] == 'unknown':
        return 'unknown: α is not valued at this size'
    form = program.get('closed')
    if form is None:
        return f'ok: α = {head["alphaDecimal"]} (no closed form to compare)'
    try:
        value = sweep_closed.closed_form(form, top['size'], program['consts'])
    except (sweep_closed.Undecided, sweep_closed.math.EvaluationError):
        return f'undecided: the exact closed form "{form}" could not be evaluated'
    if value is None:
        return f'ok: α = {head["alphaDecimal"]} (the closed form "{form}" is not machine readable)'
    order = value.order(head['alpha'])
    if order == 0:
        return f'ok: α = {head["alphaDecimal"]} = {form}'
    undecided = order is None
    for m in head['members']:
        if m['alpha'] == 'unknown':
            continue
        alternate = value.order(m['alpha'])
        if alternate == 0:
            return f'ok: "{m["realization"][:60]}" has α = {form} = {m["alphaDecimal"]}; the headline is {head["alphaDecimal"]}'
        undecided |= alternate is None
    if undecided:
        return f'undecided: cannot establish whether α matches the exact closed form "{form}"'
    shown = value.value.display(10)
    return f'differs: α = {head["alphaDecimal"]}, {"below" if order < 0 else "above"} the closed form "{form}" = {shown}'


def lagrange(points: list[tuple[int, int]], x: int) -> Fraction:
    out = Fraction(0)
    for i, (xi, yi) in enumerate(points):
        term = Fraction(yi)
        for j, (xj, _) in enumerate(points):
            if j != i:
                term *= Fraction(x - xj, xi - xj)
        out += term
    return out


def depth(rungs: list[dict], x_of) -> str:
    """The circuit's depth as a polynomial of degree 2 in the size's `x`, fitted at the first three rungs and checked at
    the others. The report has no lemma for depth, and the widths' logarithms and the bit counts enter it, so a fit that
    fails is `unfitted`, with the growth read: within (k / k0)^3 of the first rung's (polynomial in the register's
    bits), else `grows`."""
    have = [(x_of(r['size']), r['circuit']['depth'], r['bits']) for r in rungs if r.get('circuit')]
    if len(have) < len(rungs):
        return 'unmeasured: a rung has no circuit'
    values = [y for _, y, _ in have]
    if all(lagrange([(x, y) for x, y, _ in have[:3]], x) == y for x, y, _ in have[3:]):
        return f'ok: depth {values} is the polynomial fitted at the first three rungs'
    first = max(values[0], 1)
    if any(Fraction(y, first) > Fraction(k, have[0][2]) ** DEPTH_DEGREE for _, y, k in have):
        return f'grows: depth {values} at the bits {[k for _, _, k in have]}'
    return f'unfitted: depth {values} is no polynomial of degree 2 in x = {[x for x, _, _ in have]}, within (k / k0)^3'


def costs(top: dict) -> str:
    """Check published written counts after the circuit passes. Check priced counts against the circuit as built.
    For priced upper bounds, compare T + R together because a rotation counted R may be written as a T."""
    c, head = top.get('circuit'), top.get('headline')
    if c is None:
        return 'no circuit: ' + top.get('noCircuit', 'refused')
    if 'unknown' in head['lemma'].values():
        return 'unmeasured: the lemma is past a budget'
    want = {key: int(head['lemma'][key]) for key in ('t', 'r', 'qubits')}
    if head['countsAre'] == 'written':
        written = c['afterPasses']
        bad = [f'{key} {written[key]} against the published count {want[key]}'
               for key in want if written[key] != want[key]]
        return 'differs: ' + ', '.join(bad) if bad else 'ok: published T, R and qubits equal the written circuit'
    if head['countsAre'] == 'exact':
        bad = [f'{key} {c[key]} against the lemma {want[key]}' for key in want if c[key] != want[key]]
    else:
        bad = [f'{name} {got} against the lemma\'s bound {bound}'
               for name, got, bound in (('t + r', c['t'] + c['r'], want['t'] + want['r']),
                                        ('qubits', c['qubits'], want['qubits'])) if got > bound]
    if bad:
        return 'differs: ' + ', '.join(bad)
    return 'ok: T, R and qubits equal the lemma' if head['countsAre'] == 'exact' else \
        'ok: T + R and qubits within the lemma\'s upper bounds'


def readback(top: dict, files: dict) -> str:
    """Read-back: the counted file and the unitary file read back by the spec reader (qasm_sim) and Qiskit's importer:
    the qubits, the unitary file's statements and T, R by the file alone (qasm_count) are the report's counts."""
    c = top.get('circuit')
    if c is None:
        return 'no circuit: ' + top.get('noCircuit', 'refused')
    counted, unitary = files[c['file']], files[c['unitaryFile']]
    if max(counted.count('\n'), unitary.count('\n')) > READBACK_LINES:
        return f'not read back: a file of more than {READBACK_LINES} lines'
    import qasm_count
    from qasm_sim import Program, angle
    import qiskit.qasm3 as qasm3
    warnings.filterwarnings('ignore')
    spec_c, spec_u = Program(counted), Program(unitary)
    qc = qasm3.loads(unitary)
    after = c['afterPasses']
    problems = []
    if not (len(spec_c.qubits) == len(spec_u.qubits) == qc.num_qubits == after['qubits']):
        problems.append(f"qubits {len(spec_c.qubits)}, {len(spec_u.qubits)}, {qc.num_qubits} against {after['qubits']}")
    # counted from the file alone; an angle below half the least subnormal is written 0.0 and its gate stays
    # (QasmAngle), the identity there, and afterPasses counts it the same way
    counts = qasm_count.count(counted)
    if counts != (after['t'], after['r']):
        problems.append(f"T, R {counts} against {(after['t'], after['r'])}")
    if qasm_count.count(unitary)[0] != c['unitaryT']:
        problems.append(f"the unitary file's T {qasm_count.count(unitary)[0]} against {c['unitaryT']}")
    # Qiskit keeps a global phase beside the instructions: the spec reader's gphase statements are its phase
    gates = [line for line in spec_u.body if not line.startswith('gphase(')]
    phases = sum(angle(line[len('gphase('):-2]) for line in spec_u.body if line.startswith('gphase('))
    if len(gates) != len(qc.data):
        problems.append(f'statements {len(gates)} (spec reader) against {len(qc.data)} (Qiskit)')
    if abs((float(qc.global_phase) - phases + math.pi) % (2 * math.pi) - math.pi) > READBACK_PHASE:
        problems.append(f'global phase {float(qc.global_phase)} (Qiskit) against {phases} (spec reader)')
    if problems:
        return 'differs: ' + '; '.join(problems)
    return f"ok: {len(spec_u.body)} statements, {after['qubits']} qubits, T {after['t']}, R {after['r']}"
