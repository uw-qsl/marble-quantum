"""Free boundaries:
the half-beam's Q4 elasticity on an m x m mesh, its middle Σ_c P_c ⊗ (k + Z_c) over the element
classes (the sides an element touches) with each class's zero summand by exact algebra (the interior's sector pinch,
each boundary place's remainder split evenly, a support's rows dropped), between tight gathers (each node reached with
amplitude 1/√(its elements), α 1, the classes' weights those counts): α = max_c ‖diag(√w)·(k + Z_c)·diag(√w)‖, the
supported element's σ₁ at m = 1, 400/91 from m = 3 (the interior's, the periodic optimum), against Z = 0's 40/7; each
emitted circuit simulated against the assembled matrix."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
import corpus_compile as C

import importlib.util

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location('oracles', ROOT / 'eval' / 'oracles.py')
oracles = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oracles)
sys.path.insert(0, str(ROOT / 'eval'))  # check_eval, which tools/eval_columns.py reads
import eval_columns as E  # noqa: E402

PROGRAM = core_mlir.program(marble.check_file(ROOT / 'eval' / 'programs' / 'fem_q4_elasticity_beam.mb'))
ALPHA = {1: '1.012881490', 2: '3.107184064', 3: '4.395604396', 4: '4.395604396', 8: '4.395604396'}


def least_alpha(m):
    """The frontier's least-α member."""
    report, _, diagnostics, failed = compiler.compile(PROGRAM, {'m': [str(m)]}, {}, False, False, False)
    assert not failed, diagnostics
    return next(f for f in json.loads(report)['frontier'] if f['headline'] in ('least α', 'both'))


@pytest.mark.parametrize('m', sorted(ALPHA))
def test_the_classes_bound(m):
    head = least_alpha(m)
    assert head['alpha']['decimal'][0] == ALPHA[m], head['realization']
    assert 'classes' in head['realization'], head['realization']
    assert float(head['alpha']['decimal'][0]) < 40 / 7


@pytest.mark.parametrize('m', (1, 2, 3))
def test_the_circuit_is_the_beam(m):
    """The least-α member's circuit, simulated (its block of 2^q rows), against the denotation and the beam's oracle."""
    report, blocks, _, _ = compiler.simulate(PROGRAM, {'m': [str(m)]}, {}, False, False)
    head = json.loads(report)['frontier'][0]
    assert 'classes' in head['realization'], head['realization']
    alpha = float(head['alpha']['decimal'][0])
    rows, cols, entries, error, _ = blocks[0]
    assert not error, error
    got = np.array(entries, dtype=complex).reshape(rows, cols)
    prog = marble.check_file(ROOT / 'eval' / 'programs' / 'fem_q4_elasticity_beam.mb')
    assert C.compare(prog, {'m': m}, {}, got, alpha) is None
    den = marble.evaluate_with_doubles(prog, {'m': m}, {})
    r_codes = C.codes(den.rows, C.extents(prog.result_type.out, {'m': m}))
    c_codes = C.codes(den.columns, C.extents(prog.result_type.inp, {'m': m}))
    assert np.allclose((alpha * got)[np.ix_(r_codes, c_codes)], np.asarray(oracles.beam(m), dtype=complex), atol=1e-8)


# ---------------------------------------------------------------- the regime past m₀, masks at both ends, two sizes

BEAM_TEXT = (ROOT / 'eval' / 'programs' / 'fem_q4_elasticity_beam.mb').read_text()


def variant(nodes: str, elements: str, mask: str, params: str = 'm') -> str:
    """The beam's program on other node and element ranges and another mask (its supports)."""
    text = BEAM_TEXT.replace('param m\n', f'param {params}\n')
    text = text.replace('Range (m + 1) * Range (m + 1) * Range 2 | (d.1 != 0 or d.3 != 0) and (d.1 != m or d.2 != m or '
                        'd.3 != 1)', f'{nodes} * Range 2 | {mask}')
    return text.replace('e : Range m * Range m * Range 4 * Range 2', f'e : {elements} * Range 4 * Range 2').replace(
        'e, f : Range m * Range m * Range 4 * Range 2', f'e, f : {elements} * Range 4 * Range 2')


def stiffness(nelx: int, nely: int, fixed) -> np.ndarray:
    """The Q4 stiffness on nelx × nely elements (oracles.beam's dof order: (x (nely + 1) + y) 2 + a), the dofs `fixed`
    (x, y, a) zero rows and columns."""
    nodes = (nelx + 1) * (nely + 1)
    a = np.zeros((2 * nodes, 2 * nodes))
    for ex in range(nelx):
        for ey in range(nely):
            n1, n2 = (nely + 1) * ex + ey, (nely + 1) * (ex + 1) + ey
            ed = [2 * n1 + 2, 2 * n1 + 3, 2 * n2 + 2, 2 * n2 + 3, 2 * n2, 2 * n2 + 1, 2 * n1, 2 * n1 + 1]
            a[np.ix_(ed, ed)] += oracles.KE
    for x in range(nelx + 1):
        for y in range(nely + 1):
            for c in range(2):
                if fixed(x, y, c):
                    d = 2 * ((nely + 1) * x + y) + c
                    a[d, :] = 0
                    a[:, d] = 0
    return a


def columns_agree(text: str, size: dict, want: np.ndarray, every: int) -> tuple[float, int]:
    """The least-α circuit's columns (every `every`-th of the reference's, and its last), each simulated alone, against
    `want`'s: the worst difference and the columns checked."""
    prog = marble.check_source(text, 'variant.mb')
    core = core_mlir.program(prog)
    inp = C.extents(prog.result_type.inp, size)
    out = C.extents(prog.result_type.out, size)
    chosen = sorted(set(range(0, want.shape[1], every)) | {want.shape[1] - 1})
    codes = [C.code(E.parts(c, inp), inp) for c in chosen]
    report, runs, _ = compiler.simulate_columns(core, {p: [str(v)] for p, v in size.items()}, {}, codes)
    head = json.loads(report)['frontier'][0]
    assert 'classes' in head['realization'], head['realization']
    alpha = float(head['alpha']['decimal'][0])
    error, nonzeros = runs[0][3], runs[0][2]
    assert not error, error
    worst = 0.0
    for c, column in zip(chosen, nonzeros):
        got = {}
        for r, value in column:
            at = E.position(int(r), out)
            if at is None:
                worst = max(worst, abs(alpha * value))
            else:
                got[at] = alpha * value
        expected = {int(r): want[r, c] for r in np.flatnonzero(want[:, c])}
        for r in set(got) | set(expected):
            worst = max(worst, abs(got.get(r, 0) - expected.get(r, 0)))
    return worst, len(chosen)


@pytest.mark.parametrize('m', (5, 8))
def test_past_the_threshold_the_regimes_zs_are_the_beams(m):
    """The regime threshold m₀ is 4: at m = 5 and 8 the classes' Zs are solved at m = 4, and the circuit is the
    beam's matrix."""
    want = stiffness(m, m, lambda x, y, c: (x == 0 and c == 0) or (x == m and y == m and c == 1))
    worst, checked = columns_agree(BEAM_TEXT, {'m': m}, want, 7)
    assert worst <= C.TOLERANCE * 10 and checked >= 10, worst


@pytest.mark.parametrize('m', (5, 6, 8))
def test_masks_at_both_ends(m):
    """x fixed on the two left columns (an offset 1 from the start) and on the right edge, y on the row one before the
    last (an offset 1 from the end): m₀ = 2·1 + 2 + 1 + 1 = 6 (counting one end only, 5, regimes would extrapolate from
    a grid whose ends meet), so m = 5 is a regime of its own and 6, 8 share one; each the matrix."""
    text = variant('Range (m + 1) * Range (m + 1)', 'Range m * Range m',
                   '(d.1 != 0 or d.3 != 0) and (d.1 != 1 or d.3 != 0) and (d.1 != m or d.3 != 0) and '
                   '(d.2 != m - 1 or d.3 != 1)')
    want = stiffness(m, m, lambda x, y, c: (x in (0, 1, m) and c == 0) or (y == m - 1 and c == 1))
    worst, _ = columns_agree(text, {'m': m}, want, 5)
    assert worst <= C.TOLERANCE * 10, worst


@pytest.mark.parametrize('m, n', [(2, 5), (5, 3)])
def test_a_beam_of_two_sizes(m, n):
    """An m × n beam (two parameters, each its own regime): x fixed on the left edge, y at the corner (m, n)."""
    text = variant('Range (m + 1) * Range (n + 1)', 'Range m * Range n',
                   '(d.1 != 0 or d.3 != 0) and (d.1 != m or d.2 != n or d.3 != 1)', 'm, n')
    want = stiffness(m, n, lambda x, y, c: (x == 0 and c == 0) or (x == m and y == n and c == 1))
    worst, _ = columns_agree(text, {'m': m, 'n': n}, want, 5)
    assert worst <= C.TOLERANCE * 10, worst


def test_a_mask_on_another_parameter_is_not_the_classes():
    """A mask comparing the x direction with n, the other direction's parameter, is not boundary-local in x (at m = 6,
    n = 3 the node x = 3 is inside): the classes' route leaves the product, whose least α is then another's."""
    text = variant('Range (m + 1) * Range (n + 1)', 'Range m * Range n',
                   '(d.1 != 0 or d.3 != 0) and (d.1 != n or d.3 != 1)', 'm, n')
    prog = marble.check_source(text, 'other.mb')
    report, _, diagnostics, failed = compiler.compile(core_mlir.program(prog), {'m': ['6'], 'n': ['3']}, {}, False,
                                                      False, False)
    assert not failed, diagnostics
    assert all('classes' not in f['realization'] for f in json.loads(report)['frontier'])


@pytest.mark.parametrize('m', (1, 2, 3, 5))
def test_the_lemmas_counts_bound_the_circuits(m):
    """The tight gathers' and the classes' lemmas against each written circuit (the pipeline's contract for a member
    whose counts are a bound): T + R and the qubits at most the frontier member's at its target. A rotation the lemma
    prices by its angle is an R there, which the circuit may write as T or Clifford gates (m = 2: 20 of the classes'
    rotations at multiples of π/4)."""
    targets = {'m': [str(m)]}
    report, _, diagnostics, failed = compiler.compile(PROGRAM, targets)
    assert not failed, diagnostics
    priced, _, diagnostics, failed = compiler.compile(PROGRAM, targets, lower=False)
    assert not failed, diagnostics
    r = json.loads(report)
    prices = {f['headline']: f for f in json.loads(priced)['frontier'] if f['headline']}
    headlines = {f['headline']: f for f in r['frontier'] if f['headline']}
    for circuit in r['circuits']:
        member = prices.get(circuit['headline']) or prices['both']
        published = headlines.get(circuit['headline']) or headlines['both']
        assert circuit['writtenInstead'] is None and published['realization'] == member['realization']
        assert circuit['t'] + circuit['r'] <= int(member['t']['at'][0]) + int(member['r']['at'][0]), circuit
        assert circuit['qubits'] <= int(member['qubits']['at'][0]), circuit
        for key in ('t', 'r', 'gates', 'qubits'):
            assert int(published[key]['at'][0]) == circuit['afterPasses'][key]
