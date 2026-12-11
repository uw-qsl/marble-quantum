"""Every emitted unitary file read back: by the spec reader
(qasm_sim, OpenQASM 3's rules, no code of the compiler's) and by Qiskit's importer (test-only), its block with the
global phase kept equal to the matrix within δ plus the simulation's rounding; the counted file equal to it gate for
gate outside the measured uncomputes; the same structure with the report's exact angles at 50 digits (qasm_exact).
The corpus at its smallest target size, against the front end's denotation (each entry the double nearest its value:
the exact-angle check is then within its rounding); the exactness corpus (tests/programs/exactness) against matrices
written here, at 50 digits; the QFT at n = 80 read back but not simulated."""
import json
import random
import re
from fractions import Fraction
from pathlib import Path

import mpmath
import numpy as np
import pytest

import corpus_compile as C
import marble_quantum as marble
import qasm_count
import qasm_exact
from qasm_exact import alpha_of
from marble_quantum._native import compiler
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir
from qasm_sim import Program, angle, block

# Qiskit's importer builds controlled gates by an argument its own release deprecates
pytestmark = pytest.mark.filterwarnings('ignore:.*annotated.*:DeprecationWarning')
qiskit_qasm3 = pytest.importorskip('qiskit.qasm3')
quantum_info = pytest.importorskip('qiskit.quantum_info')

EXACTNESS = Path(__file__).resolve().parent / 'programs' / 'exactness'
EPS = 2.0 ** -53
# The simulation's rounding: each gate applied in doubles moves an amplitude by at most this many units of ε (a 2 × 2
# complex product and sum, the gate's own entries rounded), and the denotation's entries are rounded as often.
ROUNDING_UNITS = 8
# The dense readers' work: a gate on 2^q amplitudes for each column. A circuit past it is not read back here (the corpus
# test simulates it in C++).
READBACK_WORK = 2 ** 27
# The dense readers' memory: a state of 2^q amplitudes, and the spec reader's index arrays beside it.
READBACK_QUBITS = 20
# The sparse readers' largest state: past it a file is not simulated here (the corpus test simulates it in C++).
SUPPORT = 2 ** 14


def compiled(prog, point, consts, explore=False):
    """(report, {file name: text}) of a compilation with its circuits written."""
    targets = {p: [str(v)] for p, v in point.items()}
    report, files, diagnostics, failed = compiler.compile(core_mlir.program(prog), targets, consts, False, explore,
                                                          True)
    assert not failed, diagnostics
    return json.loads(report), dict(files)


def uncomputes(counted):
    """The counted file's statements with each measured uncompute (h q; m = measure q; if (m) { ... }) as ('and', q)."""
    out, body, k = [], Program(counted).body, 0
    while k < len(body):
        m = re.fullmatch(r'h (\S+);', body[k])
        if m and k + 1 < len(body) and body[k + 1] == f'm = measure {m[1]};':
            out.append(('and', m[1]))
            k = body.index('}', k + 2) + 1
            continue
        out.append(body[k])
        k += 1
    return out


def check_files(counted, unitary, circuit):
    """The counted file and the unitary one, gate for gate outside the measured uncomputes (each the doubly controlled X
    onto its qubit in the unitary file), the unitary file's T the counted one's plus the AND's for each."""
    a, b = uncomputes(counted), Program(unitary).body
    assert len(a) == len(b)
    measured = 0
    for x, y in zip(a, b):
        if isinstance(x, tuple):
            measured += 1
            assert re.fullmatch(r'(?:(?:ctrl|negctrl)(?:\(2\))? @ ){1,2}x \S+, \S+, ' + re.escape(x[1]) + ';', y), y
        else:
            assert x == y
    assert circuit['unitaryT'] == circuit['afterPasses']['t'] + 4 * measured
    assert Program(unitary).output == Program(counted).output


def qiskit_block(text, columns, rows):
    """The unitary file's block by Qiskit: its importer, and its statevector for each column."""
    qc = qiskit_qasm3.loads(text)
    index = {f'{reg.name}[{k}]': qc.find_bit(q).index for reg in qc.qregs for k, q in enumerate(reg)}
    data, outputs = [index[q] for q in columns], [index[q] for q in rows]
    rest = sum(1 << p for q, p in index.items() if q not in rows)
    out = np.zeros((1 << len(outputs), 1 << len(data)), dtype=complex)
    for c in range(1 << len(data)):
        start = sum(((c >> k) & 1) << p for k, p in enumerate(data))
        state = quantum_info.Statevector.from_int(start, 2 ** qc.num_qubits).evolve(qc).data
        for key in np.nonzero(state)[0]:
            if not int(key) & rest:
                out[sum(((int(key) >> p) & 1) << k for k, p in enumerate(outputs)), c] += state[key]
    return out


def denotation(prog, point, consts):
    """The front end's denotation placed at its codes: (the block's shape filled, 0 on padding)."""
    den = marble.evaluate_with_doubles(prog, point, {c: Fraction(v) for c, v in consts.items()})
    r_codes = C.codes(den.rows, C.extents(prog.result_type.out, point))
    c_codes = C.codes(den.columns, C.extents(prog.result_type.inp, point))
    return lambda shape: _placed(den.matrix, r_codes, c_codes, shape)


def _placed(matrix, r_codes, c_codes, shape):
    out = np.zeros(shape, dtype=complex)
    out[np.ix_(r_codes, c_codes)] = matrix
    return out


def written(matrix):
    """A matrix written here (rows of numbers), its rows and columns the first codes."""
    m = np.array([[complex(v) for v in row] for row in matrix])
    return lambda shape: _placed(m, np.arange(m.shape[0]), np.arange(m.shape[1]), shape)


def within(full, reference, tolerance):
    """The largest |α·B − the matrix| (0 on padding), which must be within `tolerance`."""
    worst = float(np.abs(full - reference(full.shape)).max(initial=0.0))
    assert worst <= tolerance, (worst, tolerance)
    return worst


def exact_angles(circuit):
    """The report's exact angles at the working precision, their shared subexpressions (`expressions`) once."""
    definitions = {e['name']: e['exact'] for e in circuit['expressions']}
    memo = {}
    return [mpmath.re(qasm_exact.value(a['exact'], definitions, memo)) for a in circuit['angles']]


def work(circuit):
    return (1 << len(circuit['layout']['columns'])) * circuit['gates'] * (1 << circuit['qubits'])


def readback(prog, point, consts, explore=False, reference=None):
    """Every check of the module on each circuit of one compilation (each headline's), against `reference`
    (written(...)) or the front end's denotation; (report, the first circuit, files, the readers' largest error)."""
    report, files = compiled(prog, point, consts, explore)
    reference = reference or denotation(prog, point, consts)
    worst = 0.0
    for circuit in report['circuits']:
        if circuit['file'] is None:
            pytest.skip(f'no circuit written: {circuit["refusal"]}')
        check_layout(prog, point, circuit, files)
        worst = max(worst, read_one(report, circuit, files, reference))
    return report, report['circuits'][0], files, worst


def check_layout(prog, point, circuit, files):
    """The report's layout against the file: the ancillas its comment postselects, the shapes the
    program's result has at the target, and each angle on its line."""
    counted = files[circuit['file']]
    layout = circuit['layout']
    assert Program(counted).postselected == layout['postselectedColumns'] + layout['ancillas']['qubits']
    assert set(layout['postselectedColumns']) <= set(layout['columns']) - set(layout['rows'])
    assert not set(layout['ancillas']['qubits']) & set(layout['columns'])
    assert layout['ancillas']['start'] == layout['ancillas']['postselectedOn'] == '0'
    assert layout['columnShape'] == [str(e) for e in C.extents(prog.result_type.inp, point)]
    assert layout['rowShape'] == [str(e) for e in C.extents(prog.result_type.out, point)]
    lines = counted.splitlines()
    for a in circuit['angles']:
        assert f"{a['gate']}({a['written']})" in lines[a['line'] - 1], (a, lines[a['line'] - 1])


def read_one(report, circuit, files, reference):
    """One circuit's files read back, simulated by both readers and at 50 digits: the readers' largest error."""
    counted, unitary = files[circuit['file']], files[circuit['unitaryFile']]
    layout = circuit['layout']
    check_files(counted, unitary, circuit)
    # the counted file's T and R recounted from the file alone (qasm_count), as the report has them: the ladders are written
    assert qasm_count.count(counted) == (circuit['afterPasses']['t'], circuit['afterPasses']['r'])
    assert [f'data[{k}]' for k in range(len(layout['columns']))] == layout['columns']
    assert Program(unitary).output == layout['rows']
    qiskit_qasm3.loads(counted)  # the counted file, its measurements and their corrections, read by Qiskit too
    assert qasm_exact.angled_lines(counted) == qasm_exact.angled_lines(unitary)
    assert [w for _, w in qasm_exact.angled_lines(unitary)] == [a['written'] for a in circuit['angles']]
    alpha = float(qasm_exact.settled(lambda: alpha_of(report, circuit)).real)
    rounding = ROUNDING_UNITS * EPS * max(1.0, alpha) * (circuit['gates'] + 2)
    tolerance = float(circuit['delta']['doubles']) + rounding
    qc = qiskit_qasm3.loads(unitary)  # read back by Qiskit's importer, simulated where a dense state fits
    # the report's qubits hold each multiply controlled gate's AND temporaries too, which the file writes as its ladder
    # the file declares exactly the report's qubits
    assert qc.num_qubits == len(Program(unitary).qubits) == circuit['afterPasses']['qubits']
    if work(circuit) <= READBACK_WORK and circuit['qubits'] <= READBACK_QUBITS:
        spec = block(unitary)
        worst = max(within(alpha * spec, reference, tolerance),
                    within(alpha * qiskit_block(unitary, layout['columns'], layout['rows']), reference, tolerance))
        # the counted file, whatever its measurements give (all 0, all 1, and mixed): the same block
        for outcome in (0, 1, (0, 1), (1, 0, 0)):
            within(alpha * block(counted, outcome), lambda _: alpha * spec, rounding)
    else:  # the spec reader's angles on sparse states
        spec = np.array(qasm_exact.block(unitary, numbers=qasm_exact.Doubles, support=SUPPORT), dtype=complex)
        worst = within(alpha * spec, reference, tolerance)
    # the report's angles exactly: the reference's own rounding is all that is left
    exact = qasm_exact.settled(lambda: [[alpha_of(report, circuit) * v for v in row] for row in qasm_exact.block(
        unitary, exact_angles(circuit), support=SUPPORT)])
    within(np.array([[complex(v) for v in row] for row in exact]), reference, ROUNDING_UNITS * EPS * max(1.0, alpha))
    return worst


@pytest.mark.parametrize('name', C.names())
def test_the_corpus_unitary_files_read_back(name):
    try:
        readback(C.checked(name), C.target_points(name)[0], C.consts(name), C.exploratory(name))
    except compiler.CompilerError as err:
        pytest.skip(f'refused: {C.refusal(str(err))}')
    except MarbleError as err:
        pytest.skip(f'no denotation: {err.code}')


# programs with multiply controlled gates (the ladders), and a few without
LADDERS = ['L25', 'L17', 'L20', 'L30', 'L12', 'L05']  # every corpus program is recounted in read_one too


@pytest.mark.parametrize('name', LADDERS)
def test_the_counted_file_has_the_reports_qubits_and_t(name):
    """Each multiply controlled gate's AND ladder is written, so the file declares the report's qubits
    and its T and R are recounted from the file alone (qasm_count: no code of the compiler's)."""
    prog = C.checked(name)
    for point in C.target_points(name)[:2]:
        try:
            report, files = compiled(prog, point, C.consts(name), C.exploratory(name))
        except compiler.CompilerError as err:
            pytest.skip(f'refused: {C.refusal(str(err))}')
        for circuit in report['circuits']:
            if circuit['file'] is None:
                continue
            counted = files[circuit['file']]
            assert len(Program(counted).qubits) == circuit['afterPasses']['qubits']
            assert qasm_count.count(counted) == (circuit['afterPasses']['t'], circuit['afterPasses']['r']), (name, point)
            assert '@ swap' not in counted  # a controlled SWAP is its Fredkin
            assert not re.search(r'ctrl\((?:[3-9]|\d\d)\)', counted)  # nothing under three controls or more


def exactness(name):
    return marble.check_file(EXACTNESS / f'{name}.mb')


def at_50(report, circuit, files, matrix):
    """α·B with the report's exact angles against `matrix` (a function of nothing giving mpmath entries, evaluated at
    the working precision), 0 past it, at 50 digits."""
    def error():
        want = matrix()
        got = qasm_exact.block(files[circuit['unitaryFile']], exact_angles(circuit))
        alpha = alpha_of(report)
        return [[alpha * v - (want[r][c] if r < len(want) and c < len(want[0]) else 0) for c, v in enumerate(row)]
                for r, row in enumerate(got)]
    worst = max(abs(v) for row in qasm_exact.settled(error) for v in row)
    assert worst < mpmath.mpf(10) ** -qasm_exact.DIGITS, worst



def test_a_wide_matrixs_column_qubits_are_no_ancillas():
    """A column's qubit that is no row's starts holding its bit, not |0⟩: the layout lists it apart from the ancillas
    (a 2 × 4 block's data[1] is not listed as an ancilla starting in |0⟩)."""
    prog = marble.check_source('[| [i == j mod 2] * (j + 1) | i : Qubits 1, j : Qubits 2 |]\n')
    report, circuit, files, worst = readback(prog, {}, {})
    assert circuit['layout']['postselectedColumns'] == ['data[1]'], circuit['layout']

CANCEL = [[1, -1], [Fraction(1, 2), 2]]


def test_like_terms_that_total_zero_leave_the_other():
    """1e17·A + B − 1e17·A is B: its own leaf, at σ₁(B), not an LCU of three at α ≈ 2·10^17 whose written angles are
    hundreds away from it."""
    report, circuit, files, worst = readback(exactness('cancel'), {}, {}, reference=written(CANCEL))
    sigma = qasm_exact.settled(lambda: mpmath.svd_r(mpmath.matrix([[mpmath.mpf(v.numerator) / v.denominator if
                                                                     isinstance(v, Fraction) else v for v in row]
                                                                    for row in CANCEL]), compute_uv=False)[0])
    assert abs(qasm_exact.settled(lambda: alpha_of(report)) - sigma) < mpmath.mpf(10) ** -50
    assert float(circuit['delta']['doubles']) < 1e-14
    at_50(report, circuit, files, lambda: [[mpmath.mpf(1), -1], [mpmath.mpf(1) / 2, 2]])


def test_an_entry_of_1e_12_survives():
    report, circuit, files, worst = readback(exactness('tiny'), {}, {}, reference=written([[1, 1e-12], [0, 1]]))
    assert worst < 1e-15  # a tolerance of 1e-9 would pass the entry dropped
    at_50(report, circuit, files, lambda: [[mpmath.mpf(1), mpmath.mpf(10) ** -12], [0, 1]])


NEAR = Fraction('0.7071067811865475')


def near():
    return mpmath.mpf(NEAR.numerator) / NEAR.denominator


def test_one_unit_in_the_last_place_is_a_rotation():
    """0.7071067811865475 and sqrt(2)/2 differ by one unit in the last place: the second's angle is π/4, written
    pi/4 and counted as no rotation; the first's is not, written as its double and counted (R)."""
    a, a_c, a_files, _ = readback(exactness('ulp'), {}, {}, reference=written([[1, 0], [0, float(NEAR)]]))
    b, b_c, b_files, _ = readback(exactness('root'), {}, {}, reference=written([[1, 0], [0, np.sqrt(2) / 2]]))
    assert b_c['r'] == 0 and b_c['t'] > 0
    assert {x['written'] for x in b_c['angles']} == {'pi/4'}
    assert float(b_c['delta']['printed']) == 0  # a multiple of π as printed is its angle
    assert b_c['normalizedError']['printed'] == '0'
    with mpmath.workdps(80):
        # Two rotations each contribute half of the binary64 reader's error in pi/4.
        gap = abs(mpmath.pi / 4 - float(np.pi / 4))
        assert gap <= mpmath.mpf(b_c['normalizedError']['doubles']) < 2 * gap
    assert a_c['r'] > 0
    assert all(re.fullmatch(r'\d+\.\d+', x['written']) for x in a_c['angles'])
    at_50(a, a_c, a_files, lambda: [[mpmath.mpf(1), 0], [0, near()]])
    at_50(b, b_c, b_files, lambda: [[mpmath.mpf(1), 0], [0, mpmath.sqrt(2) / 2]])
    c, c_c, c_files, _ = readback(exactness('both'), {}, {},
                                  reference=written([[float(NEAR), 0], [0, np.sqrt(2) / 2]]))
    at_50(c, c_c, c_files, lambda: [[near(), 0], [0, mpmath.sqrt(2) / 2]])


def pi_multiple(text):
    """A written multiple of π, pi*p/q (or 0.0), as the rational p/q."""
    if text == '0.0':
        return Fraction(0)
    m = re.fullmatch(r'pi(?:\*(\d+)(?:\.0)?)?(?:/(\d+)(?:\.0)?)?', text)
    assert m, text
    return Fraction(int(m[1] or 1), int(m[2] or 1))


def test_the_qft_at_80_qubits_reads_back():
    """Read back but not simulated (2^80 columns): each angle π·k/2^m written as that multiple, which the spec reader
    and Qiskit's importer each read as the double nearest it (within one unit in the last place)."""
    report, files = compiled(exactness('qft'), {'n': 80}, {})
    circuit = report['circuits'][0]
    unitary = files[circuit['unitaryFile']]
    assert circuit['qubits'] >= 80 and float(circuit['delta']['printed']) == 0
    lines = qasm_exact.angled_lines(unitary)
    assert len(lines) == len(circuit['angles'])
    seen = []
    with mpmath.workdps(40):
        for (statement, text), a in zip(lines, circuit['angles']):
            k = pi_multiple(text)
            assert k.denominator & (k.denominator - 1) == 0  # 2^m
            exact = mpmath.re(qasm_exact.value(a['exact'], {e['name']: e['exact'] for e in circuit['expressions']}))
            assert abs(exact - mpmath.pi * k.numerator / k.denominator) < mpmath.mpf(10) ** -35
            read = angle(text)
            assert abs(read - float(exact)) <= 2 * EPS * abs(float(exact)), (statement, read)
            seen.append(read)
    denominators = [pi_multiple(w).denominator for _, w in lines]
    assert min(denominators) <= 2 and max(denominators) >= 2 ** 79
    # Qiskit's importer: each gate's parameter, in order, as the spec reader's; a global phase into its global_phase
    qc = qiskit_qasm3.loads(unitary)
    params = [float(p) for instruction in qc.data for p in instruction.operation.params]
    gates = [read for (statement, _), read in zip(lines, seen) if not statement.startswith('gphase(')]
    assert len(params) == len(gates)
    for got, want in zip(params, gates):
        assert abs(got - want) <= 2 * EPS * abs(want)
    phases = sum(read for (statement, _), read in zip(lines, seen) if statement.startswith('gphase('))
    assert abs(float(qc.global_phase) - phases % (2 * np.pi)) <= 2 * EPS * max(1.0, phases)


def test_the_geometric_state_at_2_100_writes_and_reads_back():
    """G_n(r)'s angles 2·arccos(√(1/(1 + r^(2^i)))) at N = 2^100, r = e^(−1/2), run
    from 1.3 down past the doubles (e^(−1024) at i = 11 is 10^−445): each is written as its correctly rounded double,
    0.0 where the value lies below half the least subnormal, and the gate stays, so the counted file is the circuit gate
    for gate; the spec reader and Qiskit's importer read the file back, and δ covers what the zeros leave."""
    prog = marble.check_source('param N\n[| exp(-0.5 * (i - j)) * [i >= j] | i, j : Range N |]\n')
    report, files = compiled(prog, {'N': 2 ** 100}, {})
    circuit = report['circuits'][0]
    assert circuit['file'] is not None, circuit['refusal']
    counted, unitary = files[circuit['file']], files[circuit['unitaryFile']]
    check_files(counted, unitary, circuit)
    lines = qasm_exact.angled_lines(unitary)
    assert [w for _, w in lines] == [a['written'] for a in circuit['angles']]
    smallest = 5e-324  # the least subnormal double
    zeros = 0
    seen = []
    definitions = {e['name']: e['exact'] for e in circuit['expressions']}

    def precise(form):
        """The angle's value to the relative 10^-20, at the first precision that agrees with the one before (a form like
        2·arccos of a value 10^-445 below 1 cancels that many digits)."""
        before = None
        for digits in (100, 500, 1500):
            with mpmath.workdps(digits):
                now = mpmath.re(qasm_exact.value(form, definitions))
                if before is not None and abs(now - before) <= abs(now) * mpmath.mpf(10) ** -20:
                    return now
                before = now
        raise AssertionError(form)

    with mpmath.workdps(60):
        for (statement, text), a in zip(lines, circuit['angles']):
            read = angle(text)
            seen.append(read)
            if read == 0.0:  # the tail: 2·e^(−2^(i−1)/2) below half the least subnormal from i = 12 (e^(−2^11) is 10^−890),
                zeros += 1  # and mpmath does not evaluate e^(−2^40) and the like in a moment
                continue
            exact = precise(a['exact'])
            assert abs(exact) >= mpmath.mpf(smallest) / 2, (statement, text)  # a nonzero double is not a rounding of less
            if abs(exact) > 1e-300:
                assert abs(read - float(exact)) <= 2 * EPS * abs(float(exact)), (statement, text)
    nonzero = [r for r in seen if r != 0.0]
    assert min(abs(r) for r in nonzero if abs(r) < 1e-200) < 1e-200  # the descent past 10^-200 is written, then zeros
    assert zeros >= 80, zeros  # i from 12 to 99: the geometric state's tail
    assert float(circuit['delta']['printed']) > 0  # the zeros are not their angles; δ covers them
    qc = qiskit_qasm3.loads(unitary)
    params = [float(p) for instruction in qc.data for p in instruction.operation.params]
    gates = [read for (statement, _), read in zip(lines, seen) if not statement.startswith('gphase(')]
    assert len(params) == len(gates)
    assert all(abs(got - want) <= 2 * EPS * abs(want) for got, want in zip(params, gates))


def test_both_headlines_read_back():
    """X + Z as one block: the least α (dense at √2) and the least α·(T + R) (an LCU at 2 with no T or R), each
    file read back against X + Z at its own α."""
    prog = marble.check_source('[| [i == 1 - j] + (1 - 2 * i) * [i == j] | i, j : Range 2 |]\n')
    report, _, files, worst = readback(prog, {}, {}, reference=written([[1, 1], [1, -1]]))
    assert [c['headline'] for c in report['circuits']] == ['least α', 'least α·(T + R)']
    assert {'program.qasm', 'program.cost.qasm', 'program.cost.unitary.qasm'} <= set(files)
    assert report['circuits'][1]['t'] == report['circuits'][1]['r'] == 0
    assert worst < 1e-14


@pytest.mark.parametrize('entry', ['1 / (i + 1)', '(-1)^i / (i + 1)'])
@pytest.mark.parametrize('n', [8, 16])
def test_a_loaders_walsh_angles_read_back(entry, n):
    """A loader of many different values (more than bit_width(n) of them survive in a Walsh angle): such an angle's exact
    form is walsh_angle(#k, m), its loader's list of angles stated once under `expressions` as `#k = angle_list(...)`,
    and every angle reads back at 50 digits as the sum it is (qasm_exact.walsh_angle), with the file's literal its
    nearest double."""
    prog = marble.check_source(f'param n\n[| [i == j] * ({entry}) | i, j : Range n |]\n')
    report, _, _, worst = readback(prog, {'n': n}, {})
    assert worst < 1e-12
    for circuit in report['circuits']:
        forms = [a['exact'] for a in circuit['angles']]
        assert any('walsh_angle(#' in f for f in forms), forms
        assert sum(e['exact'].startswith('angle_list(') for e in circuit['expressions']) == 1
        with mpmath.workdps(60):
            for a, v in zip(circuit['angles'], exact_angles(circuit)):
                if not a['written'].startswith('pi') and a['written'] != '0.0':
                    assert float(a['written']) == float(v), (a['written'], v)


def test_a_dense_block_prints_every_angle():
    """A dense 8 × 8 block's angles, printed as trees, would lose forms to the text budget's marker;
    written with their shared parts once (`expressions`), every form is printed, reads back at 50 digits, and its
    literal is its nearest double."""
    rng = random.Random(8)
    entries = [[rng.randint(-3, 3) for _ in range(8)] for _ in range(8)]
    table = ', '.join(str(v) for row in entries for v in row)
    prog = marble.check_source(f'table m : Range 64 -> Value = ({table})\n[| m[8 * i + j] | i, j : Range 8 |]\n')
    report, _, _, worst = readback(prog, {}, {}, reference=written(entries))
    assert worst < 1e-12
    for circuit in report['circuits']:
        forms = [a['exact'] for a in circuit['angles']] + [e['exact'] for e in circuit['expressions']]
        assert forms and not any('not printed' in f for f in forms)
        with mpmath.workdps(60):
            for a, v in zip(circuit['angles'], exact_angles(circuit)):
                if not a['written'].startswith('pi') and a['written'] != '0.0':
                    assert float(a['written']) == float(v), (a['written'], v)

