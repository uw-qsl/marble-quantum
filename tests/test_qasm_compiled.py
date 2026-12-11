"""The emitted OpenQASM 3 of whole compilations, simulated from the text alone: dense blocks, whose exact
angles are long forms (the certified bound's LDLᵀ, the reduction's radicals), and fused sums. Each angle is written as
its correctly rounded double or a multiple of π, which tests/qasm_sim.py reads by OpenQASM 3's rules:
α·B must be the program's matrix, 0 on padding. test_qasm_readback.py holds the files to δ."""
import itertools
import json
import random
from fractions import Fraction

import numpy as np
import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
from marble_quantum._native import compiler
from qasm_sim import Program, block, run
from qasm_sparse import block as sparse_block



def circuits(files):
    """The counted files of a compilation's (name, text) files, in the targets' order (each beside its unitary file)."""
    return [text for name, text in files if not name.endswith('.unitary.qasm')]

def width(extent):
    return (extent - 1).bit_length()


def dense_program(rows):
    """A block read from a table, @m{i·C + j}."""
    r, c = len(rows), len(rows[0])
    entries = ', '.join(f'"{Fraction(e)}"' for row in rows for e in row)
    kind = f'!marble.matrix<["{r}"], ["{c}"]>'
    text = f'''marble.program "" {{
  marble.table @m : scalar ["{r * c}"] = [{entries}]
  %0 = marble.comp "i", "j" (#marble.scalar<"@m{{$i * {c} + $j}}">) : {kind}
  marble.return %0 : {kind}
}}'''
    return text, np.array([[float(Fraction(e)) for e in row] for row in rows])


def check(text, matrix):
    """Each frontier head's text simulated: α·B against the matrix on its block, 0 elsewhere."""
    report, files, diagnostics, failed = compiler.compile(text, {}, {}, False, False, True)
    qasm = circuits(files)
    assert not failed, diagnostics
    head = json.loads(report)['frontier'][0]
    alpha = float(head['alpha']['decimal'][0])
    got = alpha * sparse_block(qasm[0])
    want = np.zeros(got.shape, dtype=complex)
    want[:matrix.shape[0], :matrix.shape[1]] = matrix
    scale = max(1.0, float(np.abs(matrix).max()))  # α's decimal has ten digits
    assert np.allclose(got, want, atol=1e-8 * scale), (head['realization'], np.abs(got - want).max())
    return head['realization']


# Blocks whose angles must stay finite (a 330-digit radicand; a 3 × 3 whose c0 is large and negative), and neighbours.
REVIEW = [
    [['0', '-1', '0', '1'], ['-1', '1', '-1', '-1'], ['1', '-1', '0', '0'], ['-1', '0', '-1', '-1']],
    [['0', '1', '0'], ['0', '1', '1'], ['-1', '-1', '1']],
    [['1', '1'], ['1', '-1']],
    [['1', '2'], ['3', '4']],
    [['1'], ['-2'], ['2']],
    [['1/2', '-1/3', '1'], ['2', '0', '-1']],
]


@pytest.mark.parametrize('rows', REVIEW)
def test_dense_blocks_the_review_found(rows):
    check(*dense_program(rows))


# Near-degenerate blocks, whose a − b·√δ cancel in double (a reader that evaluates the exact forms in doubles
# would err by 1.0, 6.47, or give a NaN): each angle is its exact value's nearest double, from a
# certified enclosure, however ill-conditioned its form.
DEGENERATE = [
    [['2', '1/1000000000'], ['0', '1']],
    [['1', '2'], ['2', '4000000001/1000000000']],
    [['1', '1'], ['1', '1000000000000000001/1000000000000000000']],
    [['2', '1/1000000'], ['0', '1']],
]


@pytest.mark.parametrize('rows', DEGENERATE)
def test_near_degenerate_blocks(rows):
    """Kept by dense: a Givens angle as arcsin(Y/ρ) where |Y| < |X|, and a − b·√δ over a − b's one-signed terms."""
    assert check(*dense_program(rows)).startswith('dense')


def test_ill_conditioned_three():
    """Dense's single block, at a certified A ≥ σ₁, not the entry loader's 3·11671: the sign its
    reduction needs is decided, from the square roots' form (ExactRadicals.cpp), so it is no product of two dense."""
    text, matrix = dense_program([['11671', '1', '0'], ['0', '1', '1'], ['1', '0', '1']])
    assert check(text, matrix).startswith('dense')


# Literals past double's range, written as sums of 52-bit chunks scaled into it, radicands past it split: entries of
# about 2200 bits (3^700/(2^1100 + 1) ≈ 711), and 5^500/7^300 ≈ 2^319.
BIG = Fraction(3**700, 2**1100 + 1)
LONG = [
    [[BIG, 1], [1, -BIG]],
    [[BIG, Fraction(1, 3)], [Fraction(2, 7), 2 * BIG]],
    [[Fraction(5**500, 7**300), 1, 0], [0, 1, 1], [1, 0, Fraction(7**300, 5**500)]],
    [[Fraction(5**30, 7**20), 1], [1, Fraction(7**20, 5**30)]],
]


@pytest.mark.parametrize('rows', LONG)
def test_long_literals(rows):
    check(*dense_program([[str(e) for e in row] for row in rows]))


def test_random_four_by_four():
    """All 15 random 4 × 4 blocks in [−3, 3] are dense."""
    rng = random.Random(44)
    for _ in range(15):
        rows = [[str(rng.randint(-3, 3)) for _ in range(4)] for _ in range(4)]
        assert check(*dense_program(rows)).startswith('dense'), rows


def test_random_small_blocks():
    rng = random.Random(43)
    for _ in range(12):
        r, c = rng.choice([(2, 2), (3, 3), (4, 4), (3, 2), (2, 4)])
        rows = [[str(rng.choice([-1, 0, 1])) for _ in range(c)] for _ in range(r)]
        if all(e == '0' for row in rows for e in row):
            continue
        check(*dense_program(rows))


def test_a_fused_core():
    """w·(w + vel)ᵀ + q·wᵀ on 27 rows (FusedCoreTest.OverlappingSides): the core's radicals in the text; split before
    distribution, the core on a.1 beside the unread rows' 1."""
    w, vel, q = [Fraction(1, 4), Fraction(1, 4), 1], [1, -1, 0], [2, -1, 1]
    kind = '!marble.matrix<["3", "3", "3"], ["3"]>'
    text = f'''marble.program "" {{
  marble.table @vel : index ["3"] = ["1", "-1", "0"]
  marble.table @w : scalar ["3"] = ["1 / 4", "1 / 4", "1"]
  marble.table @q : scalar ["3"] = ["2", "-1", "1"]
  %0 = marble.comp "a", "b" (#marble.scalar<"@w{{$a.1}} * (@w{{$b}} + @vel[$b]) + @q{{$a.1}} * @w{{$b}}">) : {kind}
  marble.return %0 : {kind}
}}'''
    matrix = np.zeros((64, 4))
    for a in itertools.product(range(3), repeat=3):
        for b in range(3):
            matrix[(a[0] << 4) | (a[1] << 2) | a[2], b] = float(w[a[0]] * (w[b] + vel[b]) + q[a[0]] * w[b])
    assert check(text, matrix) == '(fused sum⟨σ₁⟩ ⊗ rank one⟨uniform ⊗ uniform⟩)'



def test_bit_product_past_the_normal_range():
    """(2/3)^i at N = 11: (2/3)^2048 is past double's range, so its angle,
    2·arccos((2/3)^2048), is the nearest double of a certified ball and its exact form stays in the report. The last
    column simulated (22 qubits: one column, not the block), its entry within 2^−32."""
    kind = '!marble.matrix<["2 ^ N"], ["2 ^ N"]>'
    text = f'''marble.program "N >= 1" {{
  %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * (2 / 3) ^ $i">) : {kind}
  marble.return %0 : {kind}
}}'''
    report, files, diagnostics, failed = compiler.compile(text, {'N': ['11']}, {}, False, False, True)
    qasm = circuits(files)
    assert not failed and qasm[0], diagnostics
    program = Program(qasm[0])
    outputs = [program.qubits[q] for q in program.output]
    rest = [p for q, p in program.qubits.items() if q not in program.output]
    for column in (2047,):
        state = run(program, column, 0)
        got = {}
        for key in np.nonzero(np.abs(state) > 0)[0]:
            if not any((key >> p) & 1 for p in rest):
                got[sum(((key >> p) & 1) << k for k, p in enumerate(outputs))] = state[key]
        assert abs(got.get(column, 0) - (2 / 3) ** column) < 2**-32, column
        assert all(abs(v) < 2**-32 for r, v in got.items() if r != column)


def test_a_window_stencil():
    """The windows: advection–diffusion (−3, 2, 1) on Range 8 as G·(I ⊗ K)·G†, K the 8 × 8 window block at a certified
    bound (its completion's radicands past double's range kept whole, its literals in chunks), from the text alone."""
    kind = '!marble.matrix<["m"], ["m"]>'
    text = f'''marble.program "m >= 3" {{
  %0 = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j] + [($i + 1) mod m == $j] - 3 * [$i == ($j + 1) mod m]">) : {kind}
  marble.return %0 : {kind}
}}'''
    report, files, diagnostics, failed = compiler.compile(text, {'m': ['8']}, {}, False, False, True)
    qasm = circuits(files)
    assert not failed and qasm[0], diagnostics
    head = json.loads(report)['frontier'][0]
    assert 'gather' in head['realization'], head['realization']
    alpha = float(head['alpha']['decimal'][0])
    got = alpha * block(qasm[0])
    want = np.zeros(got.shape)
    for i in range(8):
        want[i, i] = 2
        want[i, (i + 1) % 8] = 1
        want[i, (i - 1) % 8] = -3
    assert np.allclose(got[:8, :8], want, atol=1e-8 * alpha), np.abs(got[:8, :8] - want).max()
    assert np.allclose(got[8:, :], 0, atol=1e-8) and np.allclose(got[:, 8:], 0, atol=1e-8)



@pytest.mark.parametrize('n', [6, 12, 24])
def test_a_files_qubits_are_the_qubits_counted(n):
    """The temporaries' qubits are one register's, a freed one reused by a temporary of any width: Z_N's characters (a
    register of width > 1 beside the ladders' single qubits) must declare the qubits counted (at N = 6, 12 and 24); every
    compile checks its files against the counts."""
    kind = '!marble.matrix<["N"], ["N"]>'
    text = f'''marble.program "N >= 2" {{
  %0 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, N) / sqrt(N)">) : {kind}
  marble.return %0 : {kind}
}}'''
    report, files, diagnostics, failed = compiler.compile(text, {'N': [str(n)]}, {}, False, False, True)
    qasm = circuits(files)
    assert not failed and qasm[0], diagnostics
    assert len(Program(qasm[0]).qubits) == json.loads(report)['circuits'][0]['afterPasses']['qubits']


@pytest.mark.parametrize('n', [3, 5, 6])
def test_a_modular_register_steps_qubits_under_an_lcu(n):
    """map⟨± z mod M⟩ under an LCU's control: the modular adder's sum top bit, v's zero and its flag sit beside the
    carries and take no ladder, which the lemma counts for them (a count two qubits past the circuit's is an internal error at
    every M not a power of 2). The compile checks the counts; at N = 3 (15 qubits) the block
    is simulated, I + Σ_d S^d over d < 2."""
    kind = '!marble.matrix<["N"], ["N"]>'
    text = f'''marble.program "N >= 1" {{
  %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : {kind}
  %1 = marble.sum "d" : !marble.shape<["2"]> {{
    %2 = marble.comp "i", "j" (#marble.scalar<"[$i == ($j + $d) mod N]">) : {kind}
    marble.yield %2 : {kind}
  }} : {kind}
  %3 = marble.add %0, %1 : ({kind}, {kind}) -> {kind}
  marble.return %3 : {kind}
}}'''
    matrix = 2 * np.eye(n) + np.roll(np.eye(n), 1, axis=0)
    report, files, diagnostics, failed = compiler.compile(text, {'N': [str(n)]}, {}, False, False, True)
    assert not failed, diagnostics
    if n > 3:
        return
    head = json.loads(report)['frontier'][0]
    got = float(head['alpha']['decimal'][0]) * block(circuits(files)[0])
    assert np.allclose(got[:n, :n], matrix, atol=1e-8), np.abs(got[:n, :n] - matrix).max()

def f1_program():
    """The D3Q27 moment collision F1 on (Range 3)³: 27 × 27 on 6 qubits."""
    kind = '!marble.matrix<["3", "3", "3"], ["3", "3", "3"]>'
    body = ('@w{$a.1} * @w{$a.2} * @w{$a.3} * (1 + 3 * (@vel[$a.1] * @vel[$b.1] + @vel[$a.2] * @vel[$b.2] + '
            '@vel[$a.3] * @vel[$b.3])) - [($a.1, $a.2, $a.3) == ($b.1, $b.2, $b.3)]')
    text = f'''marble.program "" {{
  marble.table @vel : index ["3"] = ["1", "-1", "0"]
  marble.table @w : scalar ["3"] = ["1 / 4", "1 / 4", "1"]
  %0 = marble.comp "a", "b" (#marble.scalar<"{body}">) : {kind}
  marble.return %0 : {kind}
}}'''
    w, vel = [0.25, 0.25, 1.0], [1, -1, 0]
    matrix = np.zeros((64, 64))
    for a in itertools.product(range(3), repeat=3):
        for b in itertools.product(range(3), repeat=3):
            dot = sum(vel[a[k]] * vel[b[k]] for k in range(3))
            matrix[(a[0] << 4) | (a[1] << 2) | a[2], (b[0] << 4) | (b[1] << 2) | b[2]] = (
                w[a[0]] * w[a[1]] * w[a[2]] * (1 + 3 * dot) - (1.0 if a == b else 0.0))
    return text, matrix


def test_f1_by_compression():
    """F1's headline is the sectors' compression at σ₁ = 5.790087, its text the circuit (the sectors'
    frames, the padding and window flags by multi-controlled X, the dense 2 × 2 cores)."""
    text, matrix = f1_program()
    assert check(text, matrix) == 'compression⟨split 2+2+2+2, c = -1, σ₁⟩'


def test_compressions_of_a_low_rank_matrix():
    """A₀ = u·vᵀ on Range 24 with c = −2, and the same at c = 0 (the two-sided form), from the text."""
    n = 24
    u = [((7 * i + 3) % 5) - 2 for i in range(n)]
    v = [((11 * i + 1) % 5) - 2 for i in range(n)]
    entries = ', '.join(f'"{u[i] * v[j]}"' for i in range(n) for j in range(n))
    kind = f'!marble.matrix<["{n}"], ["{n}"]>'
    for c, scalar, dimension in ((-2, ' - 2 * [$a == $b]', 2), (0, '', 1)):  # S = span{u, v}; ran A = span{u}
        text = f'''marble.program "" {{
  marble.table @m : scalar ["{n * n}"] = [{entries}]
  %0 = marble.comp "a", "b" (#marble.scalar<"@m{{$a * {n} + $b}}{scalar}">) : {kind}
  marble.return %0 : {kind}
}}'''
        matrix = np.outer(u, v).astype(float) + c * np.eye(n)
        assert check(text, matrix) == f'compression⟨{dimension}, c = {c}, σ₁⟩', c


@pytest.mark.parametrize('rank', [2, 3])
@pytest.mark.parametrize('c', [-2, 0])
def test_compressions_at_a_certified_bound(rank, c):
    """Cores past degree 2 (A ≥ σ₁ within 2^−τ, their completions' long literals in chunks): A₀ a sum of `rank`
    random integer outer products on Range 24, c = −2 (cores of 4 and 6) and 0 (the two-sided form, 2 and 3), from the
    text; α within 2^−30 of σ₁."""
    n = 24
    rng = np.random.default_rng(45 + rank)
    us, vs = rng.integers(-2, 3, size=(rank, n)), rng.integers(-2, 3, size=(rank, n))
    a0 = sum(np.outer(us[k], vs[k]) for k in range(rank))
    entries = ', '.join(f'"{int(a0[i, j])}"' for i in range(n) for j in range(n))
    kind = f'!marble.matrix<["{n}"], ["{n}"]>'
    scalar = f' + {c} * [$a == $b]' if c else ''
    text = f'''marble.program "" {{
  marble.table @m : scalar ["{n * n}"] = [{entries}]
  %0 = marble.comp "a", "b" (#marble.scalar<"@m{{$a * {n} + $b}}{scalar}">) : {kind}
  marble.return %0 : {kind}
}}'''
    matrix = a0.astype(float) + c * np.eye(n)
    assert check(text, matrix).startswith('compression⟨')
    report, *_ = compiler.compile(text, {}, {}, False, False, False)
    alpha = float(json.loads(report)['frontier'][0]['alpha']['decimal'][0])
    sigma = np.linalg.svd(matrix, compute_uv=False)[0]
    assert sigma * (1 - 1e-9) <= alpha <= sigma * (1 + 2**-30), (alpha, sigma)
