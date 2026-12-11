"""The fused sum on vectors of complex values (compiler/lib/Construct/OrthogonalSum.h, FusedSides.cpp): its norms and
overlaps are Hermitian (⟨u, v⟩ = Σ conj(u_i)·v_i) and its changes of basis unitary on complex vectors, so that no
member of the frontier claims an α below σ₁ of the matrix the program means, which no block encoding can have, nor a
lower bound above it. The family (rank_one_sums.py): sums Σ_k u_k(i)·v_k(j) of real, imaginary, mixed complex and
root-of-unity entries, orthogonal and not, on 4 to 16 rows, hand cases and drawn ones; σ₁ by numpy from the vectors
themselves. For each program: every frontier member's α ≥ σ₁ and lo ≤ σ₁; every circuit (the headlines' and every
member's) simulated on every input code, padding too, against the matrix, one run for each circuit; every fused sum's
circuit written, and every headline's, unless tests/ledger/frontier_faults.tsv lists its refusal (strict both ways);
and the fused sum's route as the case expects: where both sides' vectors are orthogonal, the orthogonal case on the
frontier at α = σ₁ exactly (u = (1, i/2, 1) and v = e_0: α = 3/2, where the product without the conjugate,
1 − 1/4 + 1, gave √7/2), and for the boundary cases the route each one's reasoning gives.

Its work, counted in steps (never time): along each dimension of the source (the distinct vectors, a vector's
nonzero entries, the entries' digits, a literal extent's value) the complex path costs at most COMPLEX_FACTOR times the
real path's on the same members, and along the source's own size it grows at most linearly. The growth with a literal
extent's value, which the real path has too, is the valued families' (tools/growth_families.py,
tests/ledger/growth_orders.tsv)."""
import json
import random
from pathlib import Path

import numpy as np
import pytest

import marble_quantum as marble
import qasm_count
import qasm_sparse
import rank_one_sums as S
from certificate_check import ALPHA_DIGITS, ball
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

import expected_failures as E
import growth_targets
import work_measure

ROOT = Path(__file__).resolve().parent.parent
TOLERANCE = 1e-8  # a simulated amplitude's; the claims' gaps here are above 10^-2
ORTHOGONAL_CASE = 'fused sum⟨orthogonal⟩'
EVERY_MEMBER = '⟨'  # in every realization's text: each frontier member's circuit is written too
# The routes a boundary case expects, where its vectors alone do not say (orthogonal vectors: the orthogonal case)
NO_FUSED_SUM = 'no fused sum'                     # left to the other constructions
NO_ORTHOGONAL_CASE = 'no orthogonal case'         # its vectors not orthogonal (a split of the program may fuse parts)
FUSED_SUM_WITHIN = 'a fused sum within a larger realization'
COMPLEX_FACTOR = 2      # the complex path's steps at most this many times the real path's, member by member
SOURCE_ORDER = 1.25     # growth order in the source's own size: linear, with slack for the members' small sizes


def entry(text):
    return next(e for e in S.ENTRIES + (('0', 0),) if e[0] == text)


def vector(size, at):
    """Entries {place: text, or (text, value)} on `size` places, 0 elsewhere."""
    return [(at[r] if isinstance(at[r], tuple) else entry(at[r])) if r in at else ('0', 0) for r in range(size)]


def unit(size, k):
    return vector(size, {k: '1'})


def two_columns(size, left0, left1):
    return S.rank_one_sum([vector(size, left0), vector(size, left1)], [unit(size, 0), unit(size, 1)], size, size)


HALF_I_COLUMNS = np.zeros((8, 8), dtype=complex)
HALF_I_COLUMNS[[0, 1, 2], 0] = (1, 0.5j, 1)
HALF_I_COLUMNS[[4, 5, 6], 1] = (1, 0.5j, 1)
WIDTH_ZERO = HALF_I_COLUMNS.copy()
WIDTH_ZERO[:, 0] *= 1 + 1j
PARAMETER = np.zeros((4, 4), dtype=complex)
PARAMETER[[0, 1], 0] = (2, 1j)  # at n = 2
PARAMETER[[2, 3], 1] = (1, 1j)

HAND = {
    # two disjoint columns (1, i/2, 1): σ₁ = 3/2; the product without the conjugate gave √7/2
    'imaginary half, 8 rows': two_columns(8, {0: '1', 1: 'im/2', 2: '1'}, {4: '1', 5: 'im/2', 6: '1'}),
    # (1, i/2) twice: σ₁ = √5/2; without the conjugate √3/2, below the entries' lower bound 1 (an internal error)
    'imaginary half, 4 rows': two_columns(4, {0: '1', 1: 'im/2'}, {2: '1', 3: 'im/2'}),
    # (1, i, 1): σ₁ = √3, without the conjugate 1
    'imaginary, 16 rows': two_columns(16, {0: '1', 1: 'im', 2: '1'}, {8: '1', 9: 'im', 10: '1'}),
    # u = (1, i/2, 1, 0), v = (−i/2, 1, 0, 1): Σ u_i·v_i = 0 but ⟨u, v⟩ = −i, Gram eigenvalues 13/4 and 5/4, σ₁ = √13/2
    'orthogonal only without the conjugate': two_columns(8, {0: '1', 1: 'im/2', 2: '1'}, {0: '-im/2', 1: '1', 3: '1'}),
    # u = (1, i), v = (1, −i): ⟨u, v⟩ = 0 but Σ u_i·v_i = 2: orthogonal, σ₁ = √2
    'orthogonal only with the conjugate': two_columns(4, {0: '1', 1: 'im'}, {0: '1', 1: '-im'}),
    # (1, i): Σ u_i·u_i = 0, ‖u‖² = 2
    'a vector whose square sum is 0': two_columns(4, {0: '1', 1: 'im'}, {2: '1', 3: '1/2'}),
    # a phase times a real vector, beside a real one: the circuits were right before (i·(1, 1/2, 1)), kept
    'a phase times a real vector': two_columns(8, {0: 'im', 1: 'im/2', 2: 'im'}, {4: '1', 5: '1/2', 6: '1'}),
    'real': two_columns(8, {0: '1', 1: '1/2', 2: '1'}, {4: '1', 5: '-3/2', 6: '1'}),
    'roots of unity': two_columns(8, {0: '1', 1: 'exp(im * pi / 4)'}, {2: 'exp(3 * im * pi / 4)', 3: '1/2'}),
    'mixed, padding': two_columns(6, {0: '(1 + im)/2', 1: '1', 2: '(2 - im)/3'}, {3: '-1', 4: '(1 - im)/2'}),
    # complex on both sides
    'complex columns': S.rank_one_sum([vector(8, {0: '1', 1: 'im/2'}), vector(8, {4: '(1 + im)/2', 5: '1'})],
                                      [vector(8, {0: 'im', 2: '1/2'}), vector(8, {5: '1', 6: '-im'})], 8, 8),
    # ---- boundary cases, their routes in BOUNDARY
    # a term times 0: its vector is the zero vector; σ₁ = √2, the other term's
    'an all-zero vector': two_columns(4, {0: '1', 1: 'im'}, {}),
    # (1, i/2, 1) and i·(1, i/2, 1): parallel, ⟨u, iu⟩ = 9i/4, not orthogonal: no orthogonal case (the core over Q may
    # fuse the real parts the normal form splits off); rank 1, σ₁ = 3√2/2
    'parallel complex vectors': two_columns(8, {0: '1', 1: 'im/2', 2: '1'}, {0: 'im', 1: ('-1/2', -0.5), 2: 'im'}),
    # (1, i) and (1, −i) on two rows: a full basis, its last phase has no partner row left: declined; σ₁ = √2
    'a full complex basis': two_columns(2, {0: '1', 1: 'im'}, {0: '1', 1: '-im'}),
    # an entry that reads the parameter n: not fixed data, so no fused sum; at n = 2
    'an entry reading a parameter': S.RankOneSum(
        source='param n >= 1\n[| (n * [i == 0] + im * [i == 1]) * [j == 0] + ([i == 2] + im * [i == 3]) * [j == 1] '
               '| i, j : Range 4 |]\n', matrix=PARAMETER, orthogonal=False),
    # a one-value component holding 1 + i beside (1, i/2, 1): the value is its norm (width 0), the basis 1; σ₁ = 3√2/2
    'a one-value component of a complex value': S.RankOneSum(
        source='[| ((1 + im) * [a.1 == 0]) * ([a.2 == 0] + im * [a.2 == 1] / 2 + [a.2 == 2]) * [b.2 == 0] * [b.1 == 0] '
               '+ ([a.2 == 4] + im * [a.2 == 5] / 2 + [a.2 == 6]) * [b.2 == 1] * [a.1 == 0] * [b.1 == 0] '
               '| a, b : Range 1 * Range 8 |]\n', matrix=WIDTH_ZERO, orthogonal=True),
    # the fused sum ⊗ the identity on a second component, plus the identity: the leaf under a sum's control, its
    # register beside another; codes 2·a.1 + a.2 (the last component lowest)
    'controlled, beside a second component': S.RankOneSum(
        source='[| (([a.1 == 0] + im * [a.1 == 1] / 2 + [a.1 == 2]) * [b.1 == 0] + ([a.1 == 4] + im * [a.1 == 5] / 2 '
               '+ [a.1 == 6]) * [b.1 == 1]) * [a.2 == b.2] + [a == b] | a, b : Range 8 * Range 2 |]\n',
        matrix=np.kron(HALF_I_COLUMNS, np.eye(2)) + np.eye(16), orthogonal=False),
}
BOUNDARY = {'an all-zero vector': NO_FUSED_SUM, 'parallel complex vectors': NO_ORTHOGONAL_CASE,
            'a full complex basis': NO_FUSED_SUM, 'an entry reading a parameter': NO_FUSED_SUM,
            'controlled, beside a second component': FUSED_SUM_WITHIN}
SIZES = {'an entry reading a parameter': {'n': 2}}

DRAWN = {f'drawn {rows} rows, {"disjoint" if disjoint else "overlapping"}, '
         f'{"complex" if complex_columns else "unit"} columns':
         S.draw(random.Random(f'fused-complex/{rows}/{disjoint}/{complex_columns}'), rows, 2, disjoint, complex_columns)
         for rows in (4, 6, 8, 12, 16) for disjoint in (True, False) for complex_columns in (False, True)}

CASES = {**HAND, **DRAWN}


def text_of(source):
    """A program's text without its comment lines: a ledger's program file compared with a case's source."""
    return '\n'.join(line for line in source.splitlines() if not line.startswith('#')).strip()


def expected_refusals():
    """{program text: the realizations whose headline circuits tests/ledger/frontier_faults.tsv says are not
    written}."""
    out = {}
    for row in E.read_rows(E.LEDGERS / 'frontier_faults.tsv'):
        if row['finding'] == 'headline circuit not written':
            out.setdefault(text_of((ROOT / row['program']).read_text()), set()).add(row['about'])
    return out


def compiled(name):
    """The report without lowering; a compilation that fails is a failure of the case (an internal error among them)."""
    case = CASES[name]
    core = core_mlir.program(marble.check_source(case.source))
    targets = {p: [str(v)] for p, v in SIZES.get(name, {}).items()}
    text, _files, diagnostics, failed = compiler.compile(core, targets, {}, False, False, False)
    assert not failed and text, f'the compilation failed: {diagnostics}'
    return json.loads(text)


def written(name):
    """(circuit entry, its frontier member, the matrix it encodes on every input code, or None where it is not
    written) of every circuit: the headlines' and every frontier member's. Where lowering refused a headline's own
    result, the next result on its ladder is written instead: the block is that circuit's, scaled by
    its own α."""
    case = CASES[name]
    core = core_mlir.program(marble.check_source(case.source))
    codes = 1 << max(1, (case.matrix.shape[1] - 1).bit_length())  # the input register's codes, padding too
    columns = list(range(codes))
    targets = {p: [str(v)] for p, v in SIZES.get(name, {}).items()}
    text, runs, _ = compiler.simulate_columns(core, targets, {}, columns, frontier=EVERY_MEMBER)
    parsed = json.loads(text)
    assert len(parsed['circuits']) == len(runs), (len(parsed['circuits']), len(runs))
    out = []
    for circuit, run in zip(parsed['circuits'], runs):
        mark = circuit['headline']
        member = parsed['frontier'][int(mark.split()[1]) if mark.startswith('frontier') else
                                    next(k for k, m in enumerate(parsed['frontier']) if m['headline'] == mark)]
        if circuit.get('refusal'):
            out.append((circuit, member, None))
            continue
        assert not run[3], (mark, run[3])
        assert len(run[2]) == len(columns), (mark, len(run[2]), len(columns))
        instead = circuit.get('writtenInstead')
        alpha = float(instead['alpha'] if instead else member['alpha']['decimal'][circuit['target']])
        place = {(row, col): alpha * amplitude for col, nonzeros in zip(columns, run[2]) for row, amplitude in nonzeros}
        block = np.zeros((max([case.matrix.shape[0], *(row + 1 for row, _ in place)]), codes), dtype=complex)
        for (row, col), amplitude in place.items():
            block[row, col] = amplitude
        out.append((circuit, member, block))
    return out


@pytest.mark.parametrize('name', CASES)
def test_every_member_claims_alpha_at_least_sigma1_and_lo_at_most_it(name):
    case = CASES[name]
    sigma1 = float(np.linalg.norm(case.matrix, 2))
    frontier = compiled(name)['frontier']
    for member in frontier:
        alpha = float(member['alpha']['decimal'][0])
        lo = ball(member['lo']['ball'][0])
        assert alpha >= sigma1 * (1 - ALPHA_DIGITS), f'alpha {alpha} below sigma_1 {sigma1}: {member["realization"]}'
        assert lo is None or lo[0] <= sigma1 * (1 + ALPHA_DIGITS), \
            f'lo {lo} above sigma_1 {sigma1}: {member["realization"]}'
    realizations = [m['realization'] for m in frontier]
    expect = BOUNDARY.get(name)
    if expect == NO_FUSED_SUM:
        assert not any('fused sum' in r for r in realizations), realizations
    elif expect == NO_ORTHOGONAL_CASE:
        assert not any(ORTHOGONAL_CASE in r for r in realizations), realizations
    elif expect == FUSED_SUM_WITHIN:
        assert any('fused sum' in r and r != ORTHOGONAL_CASE for r in realizations), realizations
    elif case.orthogonal:
        fused = [m for m in frontier if m['realization'] == ORTHOGONAL_CASE]
        assert fused, f'no orthogonal case on the frontier: {[r[:60] for r in realizations]}'
        for member in fused:
            alpha = float(member['alpha']['decimal'][0])
            assert abs(alpha - sigma1) <= ALPHA_DIGITS * sigma1, f'the orthogonal case at {alpha}, not sigma_1 {sigma1}'


@pytest.mark.parametrize('name', CASES)
def test_every_circuit_is_the_matrix_and_every_headline_and_fused_sum_is_written(name):
    case = CASES[name]
    rows, cols = case.matrix.shape
    refused = expected_refusals().get(text_of(case.source), set())
    headlines = set()
    for circuit, member, block in written(name):
        # the headline's own result is not written where lowering refused it: the refusal of the size, or the next
        # result on its ladder written instead with the refused one named
        own_refused = block is None or bool(circuit.get('notWritten'))
        if not circuit['headline'].startswith('frontier'):
            headlines.add(member['realization'])
            assert own_refused == (member['realization'] in refused), \
                f'the headline {member["realization"]}: {circuit.get("refusal") or circuit.get("notWritten")}, ' \
                f'the ledger listing {sorted(refused)}'
        if own_refused:
            assert 'fused sum' not in member['realization'], \
                f'a fused sum not written: {circuit.get("refusal") or circuit.get("notWritten")}'
        if block is None:
            continue
        shown = (circuit.get('writtenInstead') or member)['realization']
        error = np.max(np.abs(block[:rows, :cols] - case.matrix))
        assert error < TOLERANCE, f'the circuit is not the matrix ({error}): {shown}'
        padding = max(np.max(np.abs(block[rows:]), initial=0.0), np.max(np.abs(block[:, cols:]), initial=0.0))
        assert padding < TOLERANCE, f'not 0 on padding ({padding}): {shown}'
    assert refused <= headlines, f'listed refusals of no headline: {sorted(refused - headlines)}'


def test_both_files_encode_the_overlapping_complex_vectors():
    case = CASES['drawn 6 rows, overlapping, complex columns']
    core = core_mlir.program(marble.check_source(case.source))
    text, files, diagnostics, failed = compiler.compile(core)
    assert not failed, diagnostics
    report = json.loads(text)
    assert len(report['circuits']) == 1
    circuit = report['circuits'][0]
    assert not circuit.get('refusal'), circuit['refusal']
    member = next(member for member in report['frontier'] if member['headline'] == circuit['headline'])
    assert member['realization'] == 'entry loader⟨table⟩'
    expected = np.zeros((8, 8), dtype=complex)
    rows, cols = case.matrix.shape
    expected[:rows, :cols] = case.matrix
    alpha = float(member['alpha']['decimal'][0])
    written = dict(files)
    assert set(written) == {circuit['file'], circuit['unitaryFile']}
    for key, t in [('file', circuit['afterPasses']['t']), ('unitaryFile', circuit['unitaryT'])]:
        qasm = written[circuit[key]]
        assert qasm_count.count(qasm) == (t, circuit['afterPasses']['r'])
        np.testing.assert_allclose(alpha * qasm_sparse.block(qasm), expected, rtol=0, atol=TOLERANCE)


# ---- work, counted in steps

def columns_program(columns, rows):
    """Σ_k column_k(i)·[j == k] on Range rows, each column [(row, entry text)]."""
    terms = ' + '.join('(' + ' + '.join(f'{text} * [i == {r}]' for r, text in column) + f') * [j == {k}]'
                       for k, column in enumerate(columns))
    return f'[| {terms} | i, j : Range {rows} |]\n'


def large(digits):
    return f'(10^{digits} + 1) / 10^{digits}'


# Each dimension of the source: its members, whether the source grows with a member (its work must grow at most
# linearly in it), and the program of a member with the entry `c` (complex: im/2, real: 1/2) in each column
AXES = {
    'distinct vectors': ((2, 4, 8, 16), True, lambda m, c: columns_program(
        [[(3 * k, '1'), (3 * k + 1, c), (3 * k + 2, '1')] for k in range(m)], 64)),
    'nonzero entries of a vector': ((3, 6, 12, 24), True, lambda s, c: columns_program(
        [[(r, '1' if r % 2 else c) for r in range(s)], [(32 + r, '1' if r % 2 else c) for r in range(s)]], 64)),
    'digits of an entry': ((10, 100, 1000), False, lambda d, c: columns_program(
        [[(0, large(d)), (1, c), (2, '1')], [(4, '1'), (5, c), (6, large(d))]], 8)),
    "a literal extent's value": ((512, 2048), False, lambda n, c: columns_program(
        [[(0, '1'), (1, c), (2, '1')], [(4, '1'), (5, c), (6, '1')]], n)),
}


def steps(source):
    """(the compile's work, tests/work_measure.py, whether the fused sum's orthogonal case is on its frontier)."""
    text, _files, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_source(source)), {}, {},
                                                         False, False, False)
    assert not failed, diagnostics
    report = json.loads(text)
    return work_measure.work(report), any(m['realization'] == ORTHOGONAL_CASE for m in report['frontier'])


@pytest.mark.parametrize('axis', AXES)
def test_the_complex_path_costs_a_constant_beyond_the_real_one_and_grows_with_its_source(axis):
    members, sized, make = AXES[axis]
    counts = []
    for x in members:
        complex_steps, complex_fused = steps(make(x, 'im/2'))
        real_steps, real_fused = steps(make(x, '1/2'))
        assert complex_fused and real_fused, (axis, x)
        assert complex_steps <= COMPLEX_FACTOR * real_steps, (axis, x, complex_steps, real_steps)
        counts.append((x, complex_steps))
    if sized:
        assert growth_targets.order(counts) <= SOURCE_ORDER, (axis, counts)
