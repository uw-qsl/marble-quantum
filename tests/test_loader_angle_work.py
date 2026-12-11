"""A per-value loader's circuit costs a few operations per gate whatever its entries are (compiler/lib/Circuit/
GadgetsWalsh.cpp: the Walsh angles of the loader's values; math/lib/WalshTransform.cpp: the transform over certified
enclosures). A diagonal [i == j] * (ENTRY) on Range n is one loader: n codes, n rotations and n CNOTs (twice that for
complex entries, whose phases are a second multiplexed rotation). For each kind of entry (integers past any word, the
reciprocals, a few distinct values, square roots, complex values, alternating signs, values repeated in blocks and in
mirror image, angles that are all rational turns), on a ladder of sizes up to 2^16: every rung writes the loader's
circuit; over the upper half of the ladder (from its geometric middle up, where the compile's fixed work is spread over
thousands of gates) the whole compile's steps stay within STEPS_PER_GATE of the gates it writes, and the steps per gate
do not grow: the steps' growth order in n (tools/growth_targets.order), the gates linear in n, is at most 1 + FLAT.
Work is the meter's steps, never time. A refusal at n = 2^16, on 131,072 gates, is a bug."""
import json
import math
import re
from fractions import Fraction

import mpmath
import pytest

import frontier_soundness as F
import growth_targets
import qasm_count
import qasm_exact
from marble_quantum._native import math as native_math

LADDER = (2 ** 8, 2 ** 10, 2 ** 12, 2 ** 14, 2 ** 16)
# A few steps per gate, a step being 1,024 of the meter's operations: room for each gate's own angle work (its exact
# parts, its ball, its class and its written double; a complex value's modulus and phase, each built and decided
# exactly in selection and again in lowering, take about 4 steps a gate in all) and nothing that grows with n.
STEPS_PER_GATE = 8
# Flat: a factor of log n per gate would read about 0.1 over 2^12..2^16 (16/12 = 2^(0.1·4)); half of that is allowed.
FLAT = 0.05
LOADER = 'per-value loader⟨diagonal⟩'

ENTRIES = [
    pytest.param('i^(i - 1)', id='integers past any word'),
    pytest.param('1 / (i + 1)', id='reciprocals'),
    pytest.param('i^(i - 1) mod 7', id='seven distinct values'),
    pytest.param('(i + 1)^(1/2)', id='square roots'),
    pytest.param('1 / (i + 1 + im)', id='complex'),
    pytest.param('(-1)^i / (i + 1)', id='alternating signs'),
    pytest.param('1 / ((i div 8) + 1)', id='repeated in blocks of eight'),
    pytest.param('1 / ((if i < (n - 1 - i) then i else (n - 1 - i)) + 1)', id='repeated in mirror image'),
    # Rational turns whose modulus reads the index, which no phase construction takes: exp(2·π·im·i / n), whose turns
    # share the modulus n, is the diagonal phase, read by its value.
    pytest.param('exp(2 * pi * im * i / (i + 1))', id='rational turns'),
]


def loader_compile(entry: str, n: int) -> tuple[int, int]:
    """The diagonal of ENTRY on Range n compiled and lowered: (the compile's steps, the gates its circuit writes)."""
    core = F.core_mlir.program(F.marble.check_source(f'param n\n[| [i == j] * ({entry}) | i, j : Range n |]'))
    report = json.loads(F.compiler.compile(core, {'n': [str(n)]}, {}, False, True, True)[0])
    [circuit] = report['circuits']
    member = report['frontier'][F.member_place(circuit['headline'], report['frontier'])]
    assert member['realization'] == LOADER, (entry, n, member['realization'])
    assert not circuit.get('refusal'), (entry, n, circuit['refusal'])
    assert circuit['gates'] >= 2 * n, (entry, n, circuit['gates'])
    return report['work']['steps'], circuit['gates']


@pytest.mark.parametrize('entry', ENTRIES)
def test_a_loaders_steps_per_gate_are_few_and_flat(entry):
    work = []
    for n in LADDER:
        steps, gates = loader_compile(entry, n)
        if n * n >= LADDER[0] * LADDER[-1]:  # the upper half
            assert steps <= STEPS_PER_GATE * gates, (entry, n, steps, gates)
        work.append((n, steps))
    order = growth_targets.order(work)
    assert order is not None and order <= 1 + FLAT, (entry, work, order)


# Tables whose angles keep many values that are related, or many denominators: phases equal though their values are
# written apart (arg((1 + i) / (i + 1)) at even codes, arg((2 + 2i)·(i + 1)) at odd ones: one phase, so every phase
# angle but the first is 0), a + bi beside b + ai (phases adding to π/2), and multiples of π and rationals over n
# different denominators. Each relation is proved once for a value (its real form and the class of a difference), so a
# gate may cost more than a plain loader's, but no table's work grows faster than its gates. (Zeros that cancel only
# across many denominators, π/3 ± π/(k + 5) in pairs, are decided on the transform's butterflies, n·log n as before.)
RELATED_STEPS_PER_GATE = 16
RELATED = [
    # The values that are equal are the phases: one phase at every i, written 1 + im at the even i and 2 + 2·im at
    # the odd ones (the magnitudes differ). (With the constant 1 + im at every even i the conditional, the sum of its
    # branches, is built from a table and a comparator and loads no value.)
    pytest.param('if i mod 2 < 1 then (1 + im) / (i + 1) else (2 + 2 * im) * (i + 1)',
                 id='equal values written apart'),
    pytest.param('if i mod 2 < 1 then ((i div 2) + 1) + ((i div 2)^2 + 2) * im '
                 'else ((i div 2)^2 + 2) + ((i div 2) + 1) * im', id='a + bi beside b + ai'),
    pytest.param('exp(pi * im * i / (i + 1))', id='multiples of pi over n denominators'),
    pytest.param('exp(im * i / (i + 1))', id='rationals over n denominators'),
]


@pytest.mark.parametrize('entry', RELATED)
def test_a_loader_of_related_values_or_many_denominators_grows_with_its_gates(entry):
    work = []
    for n in LADDER:
        steps, gates = loader_compile(entry, n)
        if n * n >= LADDER[0] * LADDER[-1]:  # the upper half
            assert steps <= RELATED_STEPS_PER_GATE * gates, (entry, n, steps, gates)
        work.append((n, steps))
    order = growth_targets.order(work)
    assert order is not None and order <= 1 + FLAT, (entry, work, order)


# Tables whose angles are close to multiples of π/4 but not on them (a near-quarter family): phases π/4 + 2·atan(10^-k /
# (i + 1)), whose angles but the first are about 10^-k, and magnitudes √(i + 10^40), equal to 40 digits. The 64-bit
# balls hold a multiple of π/4; each angle's own finer balls (256 or 1,024 bits, as the decider refines any value)
# decide it, so it costs the θ's balls at those precisions and no search for relations nor butterflies: a constant per
# gate however close the values are, as long as the finest ball sets them apart. (Asking these angles of the butterflies
# costs 31 steps a gate at 65,536 for 10^-24.)
NEAR_STEPS_PER_GATE = 24
NEAR = [
    pytest.param('(1 + im) * (1 + im / (10^24 * (i + 1)))', id='phases 10^-24 past a quarter'),
    pytest.param('(1 + im) * (1 + im * (if i mod 2 < 1 then 1 else -1) / (10^30 * (i + 1)))',
                 id='phases 10^-30 on either side of a quarter'),
    pytest.param('(1 + im) * (1 + im / (10^100 * (i + 1)))', id='phases 10^-100 past a quarter'),
    pytest.param('sqrt(i + 10^40)', id='magnitudes equal to 40 digits'),
]


@pytest.mark.parametrize('entry', NEAR)
def test_a_loader_of_values_near_a_quarter_grows_with_its_gates(entry):
    work = []
    for n in LADDER:
        steps, gates = loader_compile(entry, n)
        if n * n >= LADDER[0] * LADDER[-1]:  # the upper half
            assert steps <= NEAR_STEPS_PER_GATE * gates, (entry, n, steps, gates)
        work.append((n, steps))
    order = growth_targets.order(work)
    assert order is not None and order <= 1 + FLAT, (entry, work, order)


@pytest.mark.parametrize('entry, n', [
    # (1 + (1 + c·10^-400)·im)·(i + 1) with c = 1 at the even i and i + 2 at the odd ones, the conditional in an index
    # position (between two values it is the sum of its branches, built from brackets: no value is loaded)
    pytest.param('(1 + im) * (i + 1) + im * (i + 1) * (i + 2)^(if i mod 2 < 1 then 0 else 1) / 10^400', 64,
                 id='phases 10^-400 apart'),
    pytest.param('(1 + im) * (1 + im / (10^200 * (i + 1)))', 256, id='magnitudes equal to 400 digits'),
])
def test_an_angle_no_ball_decides_is_refused_for_its_sign(entry, n):
    """Values that agree past every ball (r-almost400 and cnear200): the relations searched
    among them are not proved, the search stops within decision_steps, and the angle that no ball decides is refused
    for its sign, not for the compilation's steps."""
    core = F.core_mlir.program(F.marble.check_source(f'param n\n[| [i == j] * ({entry}) | i, j : Range n |]'))
    report = json.loads(F.compiler.compile(core, {'n': [str(n)]}, {}, False, True, True)[0])
    [circuit] = report['circuits']
    member = report['frontier'][F.member_place(circuit['headline'], report['frontier'])]
    assert member['realization'] == LOADER, (entry, member['realization'])
    assert 'an angle whose sign is not decided' in (circuit.get('refusal') or ''), circuit.get('refusal')


# The class of angles whose balls leave a question open (for example r-almost300's angles of about 5·10^-302: no
# multiple of π/4 in their 1,024-bit balls, many doubles in them). Diagonals of exp(im·φ_i), φ_i = base + √(i + 2)/10^K:
# n different values, so the angles are defined values, and all but the first two about 10^-K. The base puts W[1] near a
# target q (0, π/4, π/2, π, or 2π: the odd codes just below π, the even ones just above −π) at an offset about 10^-K;
# one more table puts W[1] at 10^-300 past the midpoint of 1/2 and its next double. Each angle whose balls settle its
# class and its double is written from them, every other one from its exact form: so each table is written, and each
# literal is its angle's nearest double (below fl(2π), as QasmAngle.cpp writes it), read back at 420 digits. W[1] = 2π −
# 10^-K for K ≥ 310 is written too: its turn in the period (−2π, 2π] needs the sign of 10^-K·Σ ± √(i + 2), which the
# exact layer decides; those tables' phase angles are also computed here, never through the compiler
# (turn_table_phase_angles).
SWEEP_KS = (320, 310, 300, 290, 200, 100, 40, 20)


def sweep_phase(target, k):
    tiny = f'sqrt(i + 2) / 10^{k}'
    if target is None:
        return f'1 + {tiny}'
    if target == 'two pi':
        return f'if i mod 2 < 1 then -pi + {tiny} else pi - {tiny}'
    return f'if i mod 2 < 1 then -({target}) / 2 + {tiny} else ({target}) / 2 + {tiny}'


SWEEP = [pytest.param(sweep_phase(target, k), id=f'{name}-{k}') for k in SWEEP_KS
         for name, target in (('zero', None), ('quarter', 'pi / 4'), ('half', 'pi / 2'), ('pi', 'pi'),
                              ('turn', 'two pi'))]
SWEEP.append(pytest.param('if i mod 2 < 1 then -(1 / 2 + 1 / 2^54 + 1 / 10^300) / 2 + sqrt(i + 2) / 10^320 '
                          'else (1 / 2 + 1 / 2^54 + 1 / 10^300) / 2 + sqrt(i + 2) / 10^320', id='midpoint'))


def turn_table_phase_angles(k, n):
    """The phase gates' angles of sweep_phase('two pi', k) over n values, in the order they are written: each phase lies
    in (−π, π), so it is its value's argument; the gate at Gray position g has W[g ^ (g >> 1)], W the Walsh transform
    of −2·phase divided by n."""
    tiny = [mpmath.sqrt(i + 2) / mpmath.mpf(10) ** k for i in range(n)]
    angles = [-2 * (-mpmath.pi + tiny[i] if i % 2 < 1 else mpmath.pi - tiny[i]) for i in range(n)]
    span = 1
    while span < n:
        for block in range(0, n, 2 * span):
            for j in range(block, block + span):
                angles[j], angles[j + span] = angles[j] + angles[j + span], angles[j] - angles[j + span]
        span *= 2
    return [angles[g ^ (g >> 1)] / n for g in range(n)]


@pytest.mark.parametrize('n', [16, 256])
@pytest.mark.parametrize('phase', SWEEP)
def test_an_angle_its_balls_leave_open_is_written_from_its_exact_form(phase, n):
    core = F.core_mlir.program(F.marble.check_source(f'param n\n[| [i == j] * exp(im * ({phase})) | i, j : Range n |]'))
    report, files, _, _ = F.compiler.compile(core, {'n': [str(n)]}, {}, False, True, True)
    [circuit] = json.loads(report)['circuits']
    assert not circuit.get('refusal'), circuit['refusal']
    assert circuit['file'] in dict(files)
    if n > 16:
        return
    definitions = {e['name']: e['exact'] for e in circuit['expressions']}
    memo = {}
    with mpmath.workdps(420):
        if 'then -pi + ' in phase:
            expected = turn_table_phase_angles(int(phase.rsplit('10^', 1)[1]), n)
            written = [float(a['written']) for a in circuit['angles'] if a['gate'] == 'rz']
            assert written == [min(float(abs(w)), math.nextafter(2 * math.pi, 0)) for w in expected]
        for a in circuit['angles']:
            if a['written'].startswith('pi') or a['written'] == '0.0':
                continue
            exact = abs(mpmath.re(qasm_exact.value(a['exact'], definitions, memo)))
            # fl(2π) would read as a full turn: the double below it is written then (QasmAngle.cpp)
            nearest = min(float(exact), math.nextafter(2 * math.pi, 0))
            assert float(a['written']) == nearest, (a['gate'], a['written'], mpmath.nstr(exact, 20))


# The relation search wastes at most what the angles have already cost (GadgetsWalshRelations.cpp: its credit).
# Values that agree past every ball, e^0·(1 + i·10^-290/(j + 1)) (q0-K290): the moduli's angles
# hold 0 in every ball, and each question about them would cost an algebraic number's exact arithmetic, about 35,000
# steps; within the credit the search stops, and the angle no ball decides is refused for its sign. No switch turns the
# search off in a test, so the work is held below a tenth of the compilation's default steps (about 73,000 and 150,000
# steps with the search stopped by its credit; the search unbounded: 2.2 million).
@pytest.mark.parametrize('n', [16, 64])
def test_values_past_every_ball_are_refused_for_their_sign_within_the_searchs_credit(n):
    table = ', '.join(f'exp(im * 0) * (1 + im / (10^290 * {j + 1}))' for j in range(n))
    source = f'param n\ntable t : Range {n} -> Value = ({table})\n[| [i == j] * t[i mod {n}] | i, j : Range n |]\n'
    core = F.core_mlir.program(F.marble.check_source(source))
    report = json.loads(F.compiler.compile(core, {'n': [str(n)]}, {}, False, True, True)[0])
    [circuit] = report['circuits']
    assert 'an angle whose sign is not decided' in (circuit.get('refusal') or ''), circuit.get('refusal')
    assert report['work']['steps'] * 10 <= native_math.Budget().compilation_steps, report['work']['steps']


# r-quarter-off: each odd code's value is π/4 + 10^-40 from the even codes', so the questions across the two halves are
# not proved (a ball settles each, cheaply), and those within each half are: the credit outlasts the losses, the
# relations stand, and the work grows with the gates. Its butterflies' exact path grows faster (89,509 steps at 256,
# 1,155,361 at 1,024: order 1.8); no switch forces that path in a test.
def test_a_table_related_but_for_hairs_keeps_its_relations_and_grows_with_its_gates():
    entry = 'if i mod 2 < 1 then (1 + 2 * im) * (i + 1) else (1 + 2 * im) * (1 + im) * (1 + im / 10^40) * (i + 1)'
    work = []
    for n in (256, 1024, 4096):
        core = F.core_mlir.program(F.marble.check_source(f'param n\n[| [i == j] * ({entry}) | i, j : Range n |]'))
        report = json.loads(F.compiler.compile(core, {'n': [str(n)]}, {}, False, True, True)[0])
        [circuit] = report['circuits']
        assert not circuit.get('refusal'), (n, circuit['refusal'])
        work.append((n, report['work']['steps']))
    order = growth_targets.order(work)
    assert order is not None and order <= 1 + FLAT, (work, order)


# Tables where some angles have a flat form and others not (a k9-table at 64 and a t-chain at 16):
# each flat form's terms are ordered by their nodes' places, so its comment is written with the butterflies' nodes
# first.
K9 = ('(1, 1/3, 7/23, 1, 8/29, 2/7, 1/3, 5/17, 6/19, 2/7, 3/11, 1, 3/11, 1/3, 4/13, 3/11, 8/29, 8/29, 4/13, 5/17, '
      '3/11, 5/17, 3/11, 6/19, 6/19, 1/3, 1/3, 6/19, 8/29, 5/17, 7/23, 5/17, 1, 8/29, 3/11, 3/11, 1, 1/3, 7/23, 1, '
      '8/29, 2/7, 1/3, 5/17, 6/19, 2/7, 3/11, 1, 3/11, 1/3, 4/13, 3/11, 8/29, 8/29, 4/13, 5/17, 3/11, 5/17, 3/11, '
      '6/19, 6/19, 1/3, 1/3, 6/19)')
CHAIN = ('((-3 + 1 * im), (-4 + -2 * im), (-2 + -6 * im), (4 + -8 * im), (12 + -4 * im), (16 + 8 * im), '
         '(8 + 24 * im), (-16 + 32 * im), (-6 + 2 * im), (-8 + -4 * im), (-4 + -12 * im), (8 + -16 * im), '
         '(24 + -8 * im), (32 + 16 * im), (16 + 48 * im), (-32 + 64 * im))')


@pytest.mark.parametrize('n, table, comments', [
    pytest.param(64, K9, ['// 1/16 * arccos(3/11) - 1/32 * arccos(7/23)',
                          '// 1/32 * arccos(7/23) + 1/16 * arccos(8/29) - 1/16 * arccos(5/17)',
                          '// 1/32 * arccos(7/23) + 1/16 * arccos(5/17) - 1/16 * arccos(3/11)'], id='k9-table'),
    pytest.param(16, CHAIN, ['// 1/8 * arccos(1/32 * sqrt(2)) + 1/8 * arccos(1/16) - 1/32 * pi'], id='t-chain'),
])
def test_a_flat_forms_comment_keeps_its_terms_order(n, table, comments):
    source = f'param n\ntable t : Range {n} -> Value = {table}\n[| [i == j] * t[i mod {n}] | i, j : Range n |]\n'
    core = F.core_mlir.program(F.marble.check_source(source))
    report, files, _, failed = F.compiler.compile(core, {'n': [str(n)]}, {}, False, True, True)
    assert not failed
    [circuit] = json.loads(report)['circuits']
    written = dict(files)[circuit['file']]
    for comment in comments:
        assert comment in written, (comment, [line for line in written.splitlines() if '//' in line][:12])


def test_a_multiple_of_pi_found_by_few_denominators_is_written_exactly():
    """Phases π·(2i + 1)/(2^50·d), d = 3, 5 or 7 by i mod 3: at most four denominators survive in any angle, so each
    angle is its exact multiple of π, written `pi*p/q` where p and q are exact doubles (QasmAngle.h), although the
    denominators' common multiple passes 2^63/n (where each angle would be written as its double). The
    file's T and R, recounted from the file alone, are the report's."""
    entry = 'exp(im * pi * (2 * i + 1) / (2^50 * (3 + 2 * (i mod 3))))'
    core = F.core_mlir.program(F.marble.check_source(f'param n\n[| [i == j] * ({entry}) | i, j : Range n |]'))
    report, files, _, failed = F.compiler.compile(core, {'n': ['256']}, {}, False, True, True)
    assert not failed
    report = json.loads(report)
    [circuit] = report['circuits']
    written = dict(files)[circuit['file']]
    exact = re.findall(r'\brz\((pi\*\d+/\d+(?:\.0)?)\)', written)
    assert len(exact) > 128, exact[:4]
    assert any(int(literal.split('/')[1].removesuffix('.0')) > 2 ** 55 for literal in exact), exact[:4]
    assert qasm_count.count(written) == (circuit['afterPasses']['t'], circuit['afterPasses']['r'])


def compiled_phases(entry: str, n: int) -> tuple[dict, str]:
    """The diagonal of ENTRY on Range n compiled and written: (its one circuit's report, its counted file)."""
    core = F.core_mlir.program(F.marble.check_source(f'param n\n[| [i == j] * ({entry}) | i, j : Range n |]'))
    report, files, _, failed = F.compiler.compile(core, {'n': [str(n)]}, {}, False, True, True)
    assert not failed
    [circuit] = json.loads(report)['circuits']
    return circuit, dict(files)[circuit['file']]


@pytest.mark.parametrize('entry, n, literal', [
    ('exp(im * pi * (i + 1) / (2 * i + 3))', 16, 'rz(pi*4118199311183/4512611027925)'),
    ('exp(pi * im * i / (i + 1))', 32, 'rz(pi*4034852566972561/2310456846297600)'),
])
def test_a_multiple_of_pi_over_a_word_sized_denominator_stays_exact(entry, n, literal):
    """cprimes at 16 and cpiq at 32: the phases' common denominator times n fits
    a machine word, so every angle is its exact multiple of π."""
    _, written = compiled_phases(entry, n)
    assert literal in written


def held(k: Fraction) -> bool:
    """QasmAngle.cpp's test for writing k·π as `pi*p/q`: p and q exact doubles (at most 53 bits past their trailing
    zeros, below 2^1021) and |k|·π below 2π in doubles (a rotation's full turn, k = 2, aside)."""
    def exact(v: int) -> bool:
        return v.bit_length() <= 1021 and v.bit_length() - ((v & -v).bit_length() - 1) <= 53
    m = abs(k)
    return m == 0 or (exact(m.numerator) and exact(m.denominator) and
                      (m == 2 or math.pi * float(m.numerator) / float(m.denominator) < 2 * math.pi))


PI_MULTIPLE = re.compile(r'^(?:\(?(-?\d+)(?:/(\d+))?\)? \* )?pi$')


def turns(entry_turn, n: int) -> list[Fraction]:
    """Each code's phase θ_j = −2·arg(e^(iπ·r_j)) over π, r_j = entry_turn(j), arg in (−π, π]."""
    out = []
    for j in range(n):
        r = entry_turn(j) % 2  # in [0, 2)
        out.append(-2 * (r if r <= 1 else r - 2))
    return out


# Tables of rational turns of several kinds, and others drawn deterministically: (entry, its turn r_j)
TURN_TABLES = [
    ('exp(pi * im * i / (i + 1))', lambda j: Fraction(j, j + 1)),
    ('exp(im * pi * (i + 1) / (2 * i + 3))', lambda j: Fraction(j + 1, 2 * j + 3)),
    ('exp(im * pi * (1 / 3 + (1 - 2 * (i mod 2)) / ((i div 2) + 5)))',
     lambda j: Fraction(1, 3) + Fraction(1 - 2 * (j % 2), j // 2 + 5)),
    ('exp(im * pi * (1 / 5 + (1 - 2 * (i mod 2)) / ((i div 2) + 7)))',
     lambda j: Fraction(1, 5) + Fraction(1 - 2 * (j % 2), j // 2 + 7)),
] + [
    (f'exp(im * pi * (i + {a}) / ({b} * i + {c}))', lambda j, a=a, b=b, c=c: Fraction(j + a, b * j + c))
    for a, b, c in [(1, 3, 5), (2, 5, 3), (3, 7, 11), (1, 4, 9), (5, 2, 7), (2, 9, 4)]
]


def within_the_word(turn, n: int) -> bool:
    """Whether the phases' common denominator times n, and each phase over it, fit 63 bits: the rule under which
    every such angle is written as its multiple of π."""
    thetas = turns(turn, n)
    common = math.lcm(*(t.denominator for t in thetas))
    word = (2 ** 63 - 1) // n
    return common <= word and all(abs(t * common) <= word for t in thetas)


WORD_CASES = [pytest.param(entry, n, id=f'{n}-{entry}') for entry, turn in TURN_TABLES for n in (8, 16, 32, 64)
              if within_the_word(turn, n)]


@pytest.mark.parametrize('entry, n', WORD_CASES)
def test_no_multiple_of_pi_the_word_rule_knew_is_written_as_a_double(entry, n):
    """Where the phases' common denominator times n fits 63 bits (within_the_word), every angle is exact here too: none
    is a Walsh angle defined by its balls, and each multiple of π that a file can write as `pi*p/q` is written so."""
    circuit, _ = compiled_phases(entry, n)
    for a in circuit['angles']:
        assert 'walsh_angle(' not in a['exact'], (a['gate'], a['written'], a['exact'][:80])
        m = PI_MULTIPLE.match(a['exact'])
        if m and not a['written'].startswith('pi') and a['written'] != '0.0':
            k = Fraction(int(m[1]), int(m[2] or 1)) if m[1] else Fraction(1)
            assert not held(k), (a['written'], a['exact'])
