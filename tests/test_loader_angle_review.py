"""Exact angle readback and work for explicitly enumerated Walsh inputs."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import frontier_soundness as F
import qasm_count
import qasm_sparse


EVAL_PROGRAMS = Path(__file__).resolve().parents[1] / 'eval' / 'programs'


@pytest.mark.parametrize('program, size, rotations', [
    ('laplacian_periodic_unit_interval', 2, [(59, 0)]),
    ('laplacian_periodic_unit_interval', 3, [(93, 15)]),
    ('laplacian_periodic_unit_interval', 100, [(41807, 29988)]),
    ('laplacian_periodic_3d', 100, [(252482, 59982), (293485, 89970)]),
])
def test_laplacian_symbol_counts_both_signed_quarters(program, size, rotations):
    core = F.core_mlir.program(F.marble.check_file(EVAL_PROGRAMS / f'{program}.mb'))
    text, _, diagnostics = F.compiler.simulate_columns(core, {'n': [str(size)]}, frontier='⟨')
    report = json.loads(text)
    alternatives = []
    for circuit in report['circuits']:
        if not circuit['headline'].startswith('frontier '):
            continue
        member = report['frontier'][F.member_place(circuit['headline'], report['frontier'])]
        if 'symbol⟨circulant⟩' not in member['realization']:
            continue
        assert member['countsAre'] == ['exact'], member
        assert circuit.get('file') and circuit.get('unitaryFile'), (diagnostics, circuit)
        assert (circuit['t'], circuit['r']) == tuple(int(member[key]['at'][0]) for key in ('t', 'r'))
        alternatives.append((circuit['t'], circuit['r']))
    # The one-dimensional symbol alternative contains one pair of controlled rotations at ±3π/2.
    # The two three-dimensional alternatives contain two and three pairs.
    assert sorted(alternatives) == rotations


@pytest.mark.parametrize('perturbed', [False, True])
def test_orthogonal_fused_sum_uses_proved_walsh_classes(perturbed):
    epsilon = 2. ** -22 if perturbed else 0.
    literals = ['5+(sqrt(2)' + ('+ (1/2)^22' if perturbed else '') + ')*im',
                '5+sqrt(2)+im*(5-sqrt(2))', 'im', '1+im']
    terms = [f'({value}) * ([i == {code}] + [i == {code+1}]) * [j == {code}]'
             for code, value in zip(range(0, 8, 2), literals, strict=True)]
    source = '[| ' + ' + '.join(terms) + ' | i, j : Range 8 |]'
    core = F.core_mlir.program(F.marble.check_source(source))
    text, files, diagnostics, failed = F.compiler.compile(core)
    assert not failed, diagnostics
    report = json.loads(text)
    circuit, = report['circuits']
    member = report['frontier'][F.member_place(circuit['headline'], report['frontier'])]
    priced, _, diagnostics, failed = F.compiler.compile(core, lower=False)
    assert not failed, diagnostics
    lemma = json.loads(priced)['frontier'][F.member_place(circuit['headline'], report['frontier'])]
    assert member['realization'] == lemma['realization'] == 'fused sum⟨orthogonal⟩'
    assert lemma['countsAre'] == ['exact']
    # tan(arg(z0) + arg(z1)) = 1 at epsilon = 0 and the sum is in (0, π/2).
    # The remaining phases are π/2 and π/4. All four codes are even, so the two
    # all-plus masks on these codes each write -2(π/4 + π/2 + π/4)/8 = -π/4.
    expected = np.zeros((8, 8), dtype=complex)
    root = math.sqrt(2)
    for code, value in enumerate((5 + (root + epsilon)*1j, 5 + root + (5 - root)*1j, 1j, 1 + 1j)):
        expected[2*code:2*code+2, 2*code] = value
    alpha, _ = F.alpha_for_circuit(member, 0)
    written = dict(files)
    for field, normal_t in [('file', 72), ('unitaryFile', 136)]:
        qasm = written[circuit[field]]
        np.testing.assert_allclose(alpha * qasm_sparse.block(qasm), expected, atol=1e-10, rtol=0)
        assert qasm.count('rz(pi/4)') == (0 if perturbed else 2)
        assert qasm_count.count(qasm) == ((normal_t, 16) if perturbed else (normal_t + 2, 14))
    counts = (84, 16) if perturbed else (86, 14)
    assert (circuit['t'], circuit['r']) == counts
    assert tuple(int(lemma[key]['at'][0]) for key in ('t', 'r')) == counts
    for key in ('t', 'r', 'gates', 'qubits'):
        assert int(member[key]['at'][0]) == circuit['afterPasses'][key]


def compile_diagonal(literals, *, lower=True):
    width = len(literals)
    source = (f'table v : Range {width} -> Value = ({", ".join(literals)})\n'
              f'[| [i == j] * v[i] | i, j : Range {width} |]')
    core = F.core_mlir.program(F.marble.check_source(source))
    text, files, diagnostics, failed = F.compiler.compile(core, lower=lower)
    assert not failed, diagnostics
    return json.loads(text), files


@pytest.fixture(scope='module')
def nearly_equal_walsh_ladder():
    ladder = []
    for width in (32, 64, 128, 256, 512):
        # The larger perturbation at code zero dominates the sum of every other perturbation.
        # Every nonconstant phase coefficient is nonzero, even though all slopes are close to 1/2.
        literals = ['2+im*(1+(1/2)^99)']
        literals.extend(f'2+im*(1+{k+1}*(1/2)^129)' for k in range(1, width))
        ladder.append(compile_diagonal(literals))
    return ladder


@pytest.mark.parametrize('counter, reference', [
    ('held', (10838, 32091, 105626, 376364, 1410850)),
    ('steps', (43084, 98595, 230600, 561173, 1399529)),
    ('bits', (519,) * 5),
])
def test_nearly_equal_walsh_work_grows_no_faster_than_base(nearly_equal_walsh_ladder, counter, reference):
    # Base measurements from before the shared angle collector, used only as growth ratios.
    measured = [report['work'][counter] for report, _ in nearly_equal_walsh_ladder]
    for width, current, base in zip((64, 128, 256, 512), measured[1:], reference[1:], strict=True):
        assert current * reference[0] <= base * measured[0], (width, counter, measured)


def test_nearly_equal_walsh_angles_write_both_files(nearly_equal_walsh_ladder):
    for report, files in nearly_equal_walsh_ladder:
        assert len(files) == 2, report['circuits']


@pytest.mark.parametrize('width', [32, 256])
def test_radical_entries_on_one_ray_are_priced(width):
    literals = [f'sqrt({2*k+1})*(2+im)' for k in range(width)]
    priced, _ = compile_diagonal(literals, lower=False)
    report, files = compile_diagonal(literals)
    member, = priced['frontier']
    assert member['realization'] == report['frontier'][0]['realization'] == 'diagonal⟨table⟩'
    assert member['countsAre'] == ['exact']
    # Only the constant Walsh phase survives. There are at most width amplitude rotations.
    assert int(member['r']['at'][0]) <= width + 1
    assert len(files) == 2, report['circuits']

@pytest.mark.parametrize('bound_sums', [False, True])
def test_standalone_prices_and_controlled_prices_choose_independently(bound_sums):
    shifts = ('param n\n[| [j == (i + 1) mod 2^n] + [j == (i - 1) mod 2^n] '
              '| i, j : Qubits n |]')
    core = F.core_mlir.program(F.marble.check_source(shifts))
    text, _, diagnostics, failed = F.compiler.compile(core, {'n': ['1']}, lower=False, bound_sums=bound_sums)
    assert not failed, diagnostics
    members = json.loads(text)['frontier']
    tied = [(member['realization'], member['alpha']['decimal'], member['t']['at'],
             member['r']['at'], member['qubits']['at']) for member in members]

    source = 'laplacian_periodic_unit_interval'
    core = F.core_mlir.program(F.marble.check_file(EVAL_PROGRAMS / f'{source}.mb'))
    text, files, diagnostics, failed = F.compiler.compile(core, {'n': ['1']}, bound_sums=bound_sums)
    assert not failed, diagnostics
    best = json.loads(text)['frontier'][0]
    t, r = (int(best[name]['at'][0]) for name in ('t', 'r'))
    assert t + r <= 12 and r == 0, best
    assert len(files) == 2
    for _, qasm in files:
        np.testing.assert_allclose(16 * qasm_sparse.block(qasm), 8 * (np.flipud(np.eye(2)) - np.eye(2)),
                                   atol=1e-12, rtol=0)
    # The two encodings have the same standalone prices. Only one belongs on the
    # standalone frontier, even though the parent needs to choose the shift sum.
    tied_prices = (['2.000000000'], ['0'], ['0'], ['2'])
    assert sum(tuple(member[1:]) == tied_prices for member in tied) == 1, tied


@pytest.mark.parametrize('bound_sums', [False, True])
def test_standalone_tie_keeps_the_cheaper_second_derivative_alternative(bound_sums):
    core = F.core_mlir.program(F.marble.check_file(EVAL_PROGRAMS / 'second_derivative_order4_periodic.mb'))
    text, _, diagnostics, failed = F.compiler.compile(core, {'n': ['1']}, lower=False, bound_sums=bound_sums)
    assert not failed, diagnostics
    members = json.loads(text)['frontier']
    assert any(m['alpha']['decimal'] == ['5.333333333'] and int(m['t']['at'][0]) <= 32
               and int(m['r']['at'][0]) <= 4 and int(m['qubits']['at'][0]) <= 6 and m['countsAre'] == ['exact']
               for m in members), members


@pytest.mark.parametrize('program, sizes, quarter_increments', [
    ('first_derivative_order4_periodic', [3, 8, 100], (4, -4)),
    ('second_derivative_order4_periodic', [1, 2, 3, 100], (2, -2)),
])
def test_stencil_quarters_are_proved(program, sizes, quarter_increments):
    # The antisymmetric two-shift symbol has two π/2 rotations. Each inherits
    # a control and writes two T halves. The fourth-order second
    # derivative's real, palindromic symbol has two -π/4 rotations at layers
    # 1 and 3: palindromicity pairs those layers, and P(1)=0, P(-1)=-1
    # fix their congruence. Its other three rotations lie off the quarter grid.
    before = {'first_derivative_order4_periodic': [(113, 21), (467, 186), (42603, 29994)],
              'second_derivative_order4_periodic': [(0, 5), (18, 5), (24, 23), (607, 30383)]}
    core = F.core_mlir.program(F.marble.check_file(EVAL_PROGRAMS / f'{program}.mb'))
    for size, old_counts in zip(sizes, before[program], strict=True):
        text, _, diagnostics, failed = F.compiler.compile(core, {'n': [str(size)]}, lower=False)
        assert not failed, diagnostics
        members = [m for m in json.loads(text)['frontier'] if 'symbol⟨circulant⟩' in m['realization']]
        counts = tuple(old + new for old, new in zip(old_counts, quarter_increments, strict=True))
        assert any(m['countsAre'] == ['exact'] and
                   tuple(int(m[name]['at'][0]) for name in ('t', 'r')) == counts for m in members), (size, members)
