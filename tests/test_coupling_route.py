"""The coupling on a reducing subspace:
the second-order Carleman matrix of the D1Q5 collision at relaxation rates where the coupling is among
the results, every coupled result lowered (its lemma equal to its circuit, the exact check) and simulated column by
column against the matrix; and the rate where the coupling is no better than the rest, which leaves it out."""
import json
import re
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import qasm_count

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir

PROGRAM = '''const omega
type Q = Range 5
table cx : Q -> Index = (0, 1, -1, 2, -2)
table w  : Q -> Value = (1/3, 1/6, 1/6, 1/6, 1/6)
def dot(a, b) = cx[a] * cx[b]
def A(a, b) = (1 - omega) * [a == b] + omega * w[a] * (1 + 3 * dot(a, b))
def B(a, b, c) = omega * w[a] * (9/2 * dot(a, b) * dot(a, c) - 3/2 * dot(b, c))
[| [x.1 == 5 and y.1 == 5] * A(x.2, y.2)
   + [x.1 == 5 and y.1 < 5] * B(x.2, y.1, y.2)
   + [x.1 < 5 and y.1 < 5] * A(x.1, y.1) * A(x.2, y.2)
   | x, y : Range 6 * Q |]
'''
CX = [0, 1, -1, 2, -2]
W = [Fraction(1, 3)] + [Fraction(1, 6)] * 4


def matrix(omega):
    """The 30 x 30 matrix, rows and columns by (x.1, x.2) as x.1 * 5 + x.2."""
    dot = lambda a, b: CX[a] * CX[b]
    a_ = lambda a, b: (1 - omega) * (a == b) + omega * W[a] * (1 + 3 * dot(a, b))
    b_ = lambda a, b, c: omega * W[a] * (Fraction(9, 2) * dot(a, b) * dot(a, c) - Fraction(3, 2) * dot(b, c))
    x = np.zeros((30, 30))
    for x1 in range(6):
        for x2 in range(5):
            for y1 in range(6):
                for y2 in range(5):
                    v = 0
                    if x1 == 5 and y1 == 5:
                        v = a_(x2, y2)
                    elif x1 == 5 and y1 < 5:
                        v = b_(x2, y1, y2)
                    elif x1 < 5 and y1 < 5:
                        v = a_(x1, y1) * a_(x2, y2)
                    x[x1 * 5 + x2, y1 * 5 + y2] = float(v)
    return x


def code(i):
    """The register's basis state of the state i = x.1 * 5 + x.2: x.1 on the high three qubits, x.2 on the low three."""
    return (i // 5) * 8 + i % 5


def run(tmp_path, omega, frontier):
    path = tmp_path / 'd1q5.mb'
    path.write_text(PROGRAM)
    text = core_mlir.program(marble.check_file(path))
    report, runs, diagnostics = compiler.simulate_columns(text, {}, {'omega': omega}, [code(i) for i in range(30)],
                                                          frontier=frontier)
    return json.loads(report), runs, diagnostics


# at 3/2 at least 3 coupled results; at 1 none (the coupling is no better than the rest there)
@pytest.mark.parametrize('omega, least, exactly', [('3/2', 3, False), ('1', 0, True)])
def test_every_coupled_result_is_its_lemma_and_its_matrix(tmp_path, omega, least, exactly):
    report, runs, diagnostics = run(tmp_path, omega, 'coupled')
    coupled = [k for k, r in enumerate(report['frontier']) if r['realization'].startswith('coupled')]
    assert len(coupled) == least if exactly else len(coupled) >= least, [r['realization'][:40] for r in report['frontier']]
    marks = [c['headline'] for c in report['circuits']]
    place = lambda k: marks.index('least α' if k == 0 else f'frontier {k}')  # the first result is the headline
    x = matrix(Fraction(omega))
    for k in coupled:
        at = place(k)  # lowered, so its lemma was compared with its circuit (the exact check)
        rows, cols, columns, error, _ = runs[at]
        assert error is None or error == ''
        alpha = float(report['frontier'][k]['alpha']['decimal'][0])
        got = np.zeros((30, 30))
        for j, column in enumerate(columns):
            for row, amplitude in column:
                assert abs(amplitude.imag) < 1e-9, (k, j, row)  # a real matrix's real circuit
                for i in range(30):
                    if row == code(i):
                        got[i, j] = alpha * amplitude.real
        assert np.abs(got - x).max() < 1e-9, (k, report['frontier'][k]['realization'][:60])


def test_r05_at_three_halves_is_the_coupling_at_sigma1():
    """The D2Q9 collision's second-order Carleman matrix (90 × 90) at ω = 3/2: the least α is the coupled 14 × 14
    core at its target σ₁ = 18.2010032483, within the budget's work (pricing a 24-operand node first would spend the
    construction's share and lose it). Lowering off."""
    prog = marble.check_file(Path(__file__).resolve().parent.parent / 'eval' / 'programs'
                             / 'lbm_carleman_second_order_d2q9.mb')
    text, _, _, _ = compiler.compile(core_mlir.program(prog), {}, {'omega': '3/2'}, False, False, False)
    head = json.loads(text)['frontier'][0]
    assert head['realization'].startswith('coupled⟨14 × 14'), head['realization'][:80]
    assert float(head['alpha']['decimal'][0]) == pytest.approx(18.2010032483, rel=1e-9)  # the report's 10 significant digits


# Coverage of the candidates the old D1Q5 generator never asks about: diag(d) + w E_ab on a proper two-dimensional
# core, whose norm is below, equal to, or above the rest's. Both orders are checked against the candidates found with other budgets.
def small_coupling(size, core_norm, reverse):
    if core_norm == 'equal':
        diagonal = f'[| [i == j and i >= 2] * {size} | i, j : Range {size} |]'
        want = np.diag([0, 0] + [size] * (size - 2)).astype(float)
        row, column, weight = 0, 1, size
    else:
        diagonal = f'[| [i == j] * (i + 1) | i, j : Range {size} |]'
        want = np.diag(np.arange(1, size + 1)).astype(float)
        row, column = (0, 1) if core_norm == 'below' else (size - 2, size - 1)
        weight = 1
    coupling = f'[| {weight} * [i == {row} and j == {column}] | i, j : Range {size} |]'
    want[row, column] = weight
    return ' + '.join((coupling, diagonal) if reverse else (diagonal, coupling)), want


@pytest.mark.parametrize('size', (3, 4, 5))
@pytest.mark.parametrize('core_norm', ('below', 'equal', 'above'))
@pytest.mark.parametrize('reverse', (False, True))
def test_a_coupling_search_reports_stops_if_other_budgets_improve_its_result(size, core_norm, reverse):
    from selection_coverage import checked_circuits, missing_candidates
    source, want = small_coupling(size, core_norm, reverse)
    ordinary = checked_circuits(source, want)
    # A smaller recipe skips the dense candidate that otherwise triggers the alpha-only coupling cut.
    alternative = checked_circuits(source, want, {'attempt_steps': 100})
    missing = missing_candidates(ordinary, alternative)
    assert ordinary['selectionNotFinished'] or not missing, missing


# Independently widen only the admission test, only the work available to finish a recipe,
# or all the limits varied by the evaluation. The two absolute settings straddle I(9) * 9².
STEP_LIMITS = ('compilation_steps', 'certificate_steps_per_size', 'attempt_steps', 'decision_steps')
PLAN_LIMITS = ('construction_plan_size',)
BUDGET_FIELDS = {'work': STEP_LIMITS, 'nodes': PLAN_LIMITS,
                 'all': STEP_LIMITS + PLAN_LIMITS + ('value_size', 'text_size', 'unfolded_program_size',
                                                      'exploration_nodes',)}
SETTINGS = [(axis, factor) for axis in BUDGET_FIELDS for factor in (Fraction(1, 2), 1, 2, 4, 8, 16)]
SETTINGS += [('threshold', 212_219), ('threshold', 212_221)]


def stops(report):
    return [(entry['attempt'], entry['reason']) for entry in report['selectionNotFinished']]


def coupling_budget(axis, factor):
    budget = math.Budget()
    if axis == 'threshold':
        budget.construction_plan_size = factor
    else:
        for field in BUDGET_FIELDS[axis]:
            setattr(budget, field, int(getattr(budget, field) * factor))
    return budget


@lru_cache
def guarded_operator(q):
    root = native_override._ROOT
    if q == 'evaluation':
        source = (root / 'eval/programs/lbm_carleman_second_order_d2q9.mb').read_text()
    else:
        fixture = {3: 'repeated-moment.mb', 9: 'permuted-moments.mb'}[q]
        source = (root / 'tests/programs/coupling' / fixture).read_text()
    program = marble.check_source(source)
    return program, core_mlir.program(program)


@lru_cache
def guarded_norm(q, omega):
    program, _ = guarded_operator(q)
    matrix = marble.evaluate_with_doubles(program, {}, {'omega': Fraction(omega)}).matrix
    return np.linalg.svd(np.asarray(matrix), compute_uv=False)[0]


def compile_guarded(q, omega, budget):
    _, core = guarded_operator(q)
    text, files, diagnostics, failed = compiler.compile(core, {}, {'omega': omega}, False, False, True, budget)
    assert not failed, diagnostics
    parsed = json.loads(text)
    priced, _, diagnostics, failed = compiler.compile(core, {}, {'omega': omega}, lower=False, budget=budget)
    assert not failed, diagnostics
    pricing = json.loads(priced)
    norm = guarded_norm(q, omega)
    for member in parsed['frontier']:
        alpha = member['alpha']['decimal'][0]
        lower = member['lo']['decimal'][0]
        if alpha != 'unknown':
            assert float(alpha) + 1.e-8 >= norm
        if lower != 'unknown':
            assert float(lower) <= norm + 1.e-8
    heads = {}
    files = dict(files)
    for circuit in parsed['circuits']:
        assert not circuit['refusal'], circuit['refusal']
        mark = circuit['headline']
        published = next(m for m in parsed['frontier'] if m.get('headline') in (mark, 'both'))
        member = next(m for m in pricing['frontier'] if m.get('headline') in (mark, 'both'))
        assert circuit['writtenInstead'] is None and published['realization'] == member['realization']
        for key in ('t', 'r', 'gates', 'qubits'):
            assert int(published[key]['at'][0]) == circuit['afterPasses'][key]
        for role in (('least α', 'least α·(T + R)') if mark == 'both' else (mark,)):
            heads[role] = member, (files[circuit['file']], files[circuit['unitaryFile']], circuit['angles'])
    return parsed, heads, pricing


@lru_cache
def default_guarded(q, omega):
    return compile_guarded(q, omega, math.Budget())


@lru_cache
def exact_price(expression):
    # These single-target fixtures give closed algebraic numbers, including sums of nested square roots.
    import sympy
    return sympy.sympify(expression)


def price(member):
    return (exact_price(member['alpha']['at'][0]),
            *(int(member[field]['at'][0]) for field in ('t', 'r', 'qubits')))


def least_alpha_order(member):
    alpha, t, r, qubits = price(member)
    description = member['realization'].encode()
    return (not member['efficient'], alpha, t + r, t, qubits, int(member['gates']['at'][0]),
            len(description), description)


def preserved(old, frontier):
    old_price = price(old)
    for new in frontier:
        if old['efficient'] and not new['efficient']:
            continue
        new_price = price(new)
        if new['efficient'] == old['efficient'] and new_price == old_price and new['realization'] == old['realization']:
            return True
        if all(a <= b for a, b in zip(new_price[1:], old_price[1:])) and new_price[0] <= old_price[0] and (
                new_price[0] < old_price[0] or new_price[1:] != old_price[1:] or new['efficient'] != old['efficient']):
            return True
    return False


def repartitioned_compression(old, new):
    """The same expression using smaller symmetry blocks, with the same normalization and cheaper gates."""
    def unsplit(match):
        return f"compression⟨{sum(map(int, match[1].split('+')))},"

    route = re.sub(r'compression⟨split ([0-9]+(?:\+[0-9]+)+),', unsplit, new['realization'])
    if route == new['realization'] or route != old['realization'] or new['efficient'] != old['efficient']:
        return False
    old_alpha, old_t, old_r, _ = price(old)
    new_alpha, new_t, new_r, _ = price(new)
    return (new_alpha == old_alpha and new['lo']['at'] == old['lo']['at']
            and new_t <= old_t and new_r <= old_r and new_t + new_r < old_t + old_r)


@pytest.mark.parametrize('q,omega', [(q, w) for q in (3, 9) for w in ('0', '1', '3/2')] + [('evaluation', '3/2')])
@pytest.mark.parametrize('axis,factor', SETTINGS)
def test_guarded_block_headlines_survive_a_wider_budget(q, omega, axis, factor):
    default, heads, prices = default_guarded(q, omega)
    report, at, priced = ((default, heads, prices) if factor == 1
                          else compile_guarded(q, omega, coupling_budget(axis, factor)))
    assert least_alpha_order(at['least α'][0]) <= least_alpha_order(heads['least α'][0])
    cost = 'least α·(T + R)'
    assert exact_price(at[cost][0]['alphaCost']['at'][0]) <= exact_price(heads[cost][0]['alphaCost']['at'][0])
    if factor > 1:
        for member in prices['frontier']:
            if preserved(member, priced['frontier']):
                continue
            # In the generated family a newly eligible symmetry can replace the unsplit compression plan.
            # That trade can cost qubits. Check the actual split in the same expression and both gate counts.
            # R05 itself requires a strict Pareto witness for every displaced member.
            assert q != 'evaluation' and axis != 'work' and report['selectionNotFinished'], member
            assert ('compression symmetry', 'construction_plan_size') in stops(default)
            assert any(repartitioned_compression(member, new) for new in priced['frontier']), member
    if q == 'evaluation':
        least = at['least α'][0]
        assert price(least)[0] <= Fraction(4885794607, 268435456)
        for alpha, t, r, qubits in (('4885794607/268435456', '22204', '568', '22'), ('47/2', '2778', '256', '31')):
            assert any(tuple(m[k]['at'][0] for k in ('alpha', 't', 'r', 'qubits')) == (alpha, t, r, qubits)
                       for m in priced['frontier'])


def test_guarded_block_completes_its_recipes_at_default_budget():
    report, _, _ = default_guarded('evaluation', '3/2')
    assert report['work']['steps'] < 5_000_000
    assert ('candidate', 'attempt_steps') not in stops(report)


@pytest.mark.parametrize('omega', ['0', '1', '3/2'])
def test_guarded_block_circuits_over_every_register_column(omega):
    from selection_coverage import checked_circuits
    source = (native_override._ROOT / 'tests/programs/coupling/repeated-moment.mb').read_text()
    program, _ = guarded_operator(3)
    matrix = marble.evaluate_with_doubles(program, {}, {'omega': Fraction(omega)}).matrix
    # Each coordinate has two bits. Include every padding row and column of the stored matrix.
    codes = [4 * i + j for i in range(4) for j in range(3)]
    padded = np.zeros((16, 16), dtype=complex)
    padded[np.ix_(codes, codes)] = matrix
    checked_circuits(source, padded, consts={'omega': omega})


def test_lattice_identity_preserves_the_coupled_site_headline():
    path = native_override._ROOT / 'eval/programs/lbm_carleman_second_order_d2q9_lattice.mb'
    core = core_mlir.program(marble.check_file(path))
    text, files, diagnostics, failed = compiler.compile(core, {'n': ['1']}, {'omega': '3/2'}, False, False, True)
    assert not failed, diagnostics
    report = json.loads(text)
    least = next(m for m in report['frontier'] if m.get('headline') == 'least α')
    factor = 'fused sum⟨orthogonal⟩ + 1 - @omega · diagonal'
    assert least['realization'] == (f'(diagonal⟨identity⟩ ⊗ coupled⟨14 × 14, A ≥ σ₁⟩((({factor}⟨interval⟩)'
                                   f' ⊗ ({factor}⟨identity⟩))))')
    priced, _, diagnostics, failed = compiler.compile(core, {'n': ['1']}, {'omega': '3/2'}, lower=False)
    assert not failed, diagnostics
    price = next(m for m in json.loads(priced)['frontier'] if m.get('headline') == 'least α')
    assert price['realization'] == least['realization']
    assert tuple(price[k]['at'][0] for k in ('alpha', 't', 'r', 'qubits')) == ('4885794607/268435456', '21572', '462', '29')
    circuit = next(c for c in report['circuits'] if c['headline'] == 'least α')
    assert least['alpha']['at'] == price['alpha']['at']
    for key in ('t', 'r', 'gates', 'qubits'):
        assert int(price[key]['at'][0]) == circuit[key]
        assert int(least[key]['at'][0]) == circuit['afterPasses'][key]
    counted_file = dict(files)[circuit['file']]
    assert qasm_count.count(counted_file) == tuple(int(least[key]['at'][0]) for key in ('t', 'r'))
    assert qasm_count.layout_counts(counted_file)[:2] == tuple(
        int(least[key]['at'][0]) for key in ('gates', 'qubits'))
    assert all(c['file'] in dict(files) for c in report['circuits'])
    assert report['work']['steps'] <= 4_113_501 * 102 // 100


# The steps stay within 5% of the figure recorded for this program (Release: 33,684). A build with assertions charges
# its checks too, 2.5% more on a program this small (34,788 against 33,958 when this bound was set), so 2% over the
# Release figure held on the Release build alone and failed the full check, which runs the suite with assertions.
def test_f1_keeps_its_compile_work():   # F1, the collision block of the D3Q27 lattice Boltzmann method
    f1 = native_override._ROOT / 'eval/programs/lbm_d3q27_moment_collision.mb'
    core = core_mlir.program(marble.check_file(f1))
    text, _, diagnostics, failed = compiler.compile(core, {}, {}, False, False, True)
    assert not failed, diagnostics
    assert json.loads(text)['work']['steps'] <= 33_684 * 105 // 100


def test_permuted_moments_at_unit_rate_keep_both_circuits_and_the_bound():
    report, heads, _ = default_guarded(9, '1')
    assert set(heads) == {'least α', 'least α·(T + R)'}
    assert all(circuit and unitary for _, (circuit, unitary, _) in heads.values())
    assert all(m['lo']['at'] == ['3/2 * sqrt(33 + 4 * sqrt(66))'] for m in report['frontier'])


@pytest.mark.parametrize('interaction,base_steps', [('4', 31_597), ('8', 31_583)])
def test_a_parametric_sum_keeps_its_compile_work(interaction, base_steps):
    path = native_override._ROOT / 'eval/programs/hubbard_torus_majorana.mb'
    core = core_mlir.program(marble.check_file(path))
    targets, consts = {'L': ['32']}, {'t': '1', 'u': interaction}
    host_limit = base_steps * 102 // 100
    text, _, diagnostics, failed = compiler.compile(core, targets, consts, lower=False)
    assert not failed, diagnostics
    assert json.loads(text)['work']['steps'] <= host_limit

    text, files, diagnostics, failed = compiler.compile(core, targets, consts)
    assert not failed and files, diagnostics
    report = json.loads(text)
    assert report['circuits'] and all(circuit['file'] for circuit in report['circuits'])
    # Four instruction charges (build and three visits), each with at most the register's
    # width of operands, plus the count of gates and qubits written to the file.
    ops = sum(4 * (32 + circuit['qubits']) * (circuit['gates'] + circuit['qubits'])
              + circuit['afterPasses']['gates'] + circuit['afterPasses']['qubits']
              for circuit in report['circuits'])
    assert report['work']['steps'] <= host_limit + (ops + 1023) // 1024
