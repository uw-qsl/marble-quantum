"""The third-order Carleman matrix of the lattice Boltzmann method: the three
programs of eval/programs at the LCU over their six blocks with every leaf at its sigma1, the same alpha at every n;
the pieces at their sigma1; D1Q3 simulated whole against the front end's denotation and eval/oracles.py; the D3Q27
program by columns against the oracle's blocks; the report's qubits those of the circuit."""
import json
import random
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import corpus_compile as C
import marble_quantum as marble
from marble_quantum import limits
from marble_quantum._native import compiler
from marble_quantum.semantics import denotation_matrix
from marble_quantum.syntax import core_mlir

EVAL = Path(__file__).resolve().parents[1] / 'eval'
sys.path.insert(0, str(EVAL))
import oracles as O  # noqa: E402  (eval/oracles.py, the hand-written references)

TAU = '3/5'
# all six blocks weighted by rows and columns (the Schur test), each leaf at its sigma1: alpha = ||M||_2 of the blocks'
# alphas, "at most + tau": the blocks' certified
# bound A within a relative 2^-30 of it (the certificate's 2^-32, twice)
WEIGHTED = {'lbm_d3q27_carleman': (162.202399, {'tau': TAU}), 'lbm_d3q27_carleman_quarter': (182.797951, {}),
            'lbm_d1q3_carleman': (23.326614, {'tau': TAU})}
MARGIN = 2.0 ** -30


def program(name):
    return marble.check_file(EVAL / 'programs' / f'{name}.mb')


def compiled(prog, n, consts, lower=False):
    report, *_ = compiler.compile(core_mlir.program(prog), {'n': [str(n)]}, consts, False, False, lower)
    return json.loads(report)


@pytest.mark.parametrize('name', list(WEIGHTED))
def test_the_six_blocks_weighted_at_their_leaves_sigma1_at_every_n(name):
    target, consts = WEIGHTED[name]
    alphas = set()
    for n in (0, 1, 2):
        head = compiled(program(name), n, consts)['frontier'][0]
        assert head['efficient'] and not head['blockers'], head['realization']
        assert head['realization'].startswith('blocks⟨Schur'), head['realization']
        alphas.add(head['alpha']['expression'])
        alpha = float(head['alpha']['decimal'][0])
        # the target to 6 decimals: ||M||_2 within half a unit of it, A within 2^-30 above ||M||_2
        assert target - 5e-7 <= alpha <= (target + 5e-7) * (1 + MARGIN), (n, head['alpha'])
    assert len(alphas) == 1, alphas  # alpha does not depend on n (the composition is N-independent)


def piece(name, expression, directory):
    text = (EVAL / 'programs' / f'{name}.mb').read_text()
    cut = text.index('# the result')
    path = directory / f'{name}.mb'
    path.write_text(text[:cut] + expression + '\n')
    return marble.check_file(path)


# L = S_in + I (x) (F1 - I): 1 + sigma1(F1 - I); f2 and f3 the copy maps (x) the per-site tensors at sigma1
PIECES = [('L', 1 + 3.7693270923), ('f2', 9 * np.sqrt(10) / 0.6), ('f3', 27 * np.sqrt(30) / 1.2)]


@pytest.mark.parametrize('expression, sigma1', PIECES, ids=[p[0] for p in PIECES])
def test_each_piece_at_its_sigma1_on_the_grid(expression, sigma1, tmp_path):
    for n in (0, 1):
        head = compiled(piece('lbm_d3q27_carleman', expression, tmp_path), n, {'tau': TAU})['frontier'][0]
        # the report's decimal has 10 significant digits
        assert abs(float(head['alpha']['decimal'][0]) - sigma1) < 1e-9 * sigma1, (expression, n, head['realization'])
        assert head['efficient'] and not head['blockers'], head['realization']


@pytest.fixture
def large_denotations(monkeypatch):
    # the front end's evaluation guard, raised for this test only (as eval/check_eval.py does): D1Q3 at n = 1 is 648 rows
    monkeypatch.setattr(limits, 'MAX_DIM', 2 ** 12)
    monkeypatch.setattr(denotation_matrix, 'MAX_DIM', 2 ** 12)


def test_d1q3_simulated_whole_against_the_denotation_and_the_oracle(large_denotations):
    prog = program('lbm_d1q3_carleman')
    point, consts = {'n': 1}, {'tau': TAU}
    text, blocks, _, _ = compiler.simulate(core_mlir.program(prog), {'n': ['1']}, consts, False, False)
    rows, cols, entries, error, _ = blocks[0]
    assert not error, error
    report = json.loads(text)
    alpha = float(report['frontier'][0]['alpha']['decimal'][0])
    block = np.array(entries, dtype=complex).reshape(rows, cols)
    assert C.compare(prog, point, {'tau': Fraction(3, 5)}, block, alpha) is None
    den = marble.evaluate_with_doubles(prog, point, {'tau': Fraction(3, 5)})
    rc = list(C.codes(den.rows, C.extents(prog.result_type.out, point)))
    cc = list(C.codes(den.columns, C.extents(prog.result_type.inp, point)))
    assert np.abs(alpha * block[np.ix_(rc, cc)] - O.carleman_embedded('d1q3', 1, 0.6)).max() < 1e-8


def test_the_reported_qubits_are_the_circuits():
    """A sum of products of parts that are not square: each branch's fresh row qubits are its own ancillas, not one
    data register, and a realization's peak is its parts' largest."""
    for name, n in (('lbm_d1q3_carleman', 0), ('lbm_d1q3_carleman', 1), ('lbm_d1q3_carleman', 2)):
        report = compiled(program(name), n, {'tau': TAU}, lower=True)
        head, circuit = report['frontier'][0], report['circuits'][0]
        lemma = int(head['qubits']['at'][0])
        # exact, the circuit's; else a bound (the weighted blocks' term register): never below the circuit
        claim = head['countsAre'][0]
        assert circuit['qubits'] == lemma if claim == 'exact' else circuit['qubits'] <= lemma, (name, n, claim)


def d3q27_columns(n, level1, count, seed=1):
    """(level, s1, s2, s3) columns in the oracle's state indices: every level-1 column (or `level1` of them,
    pseudo-random), `count` level-2 and level-3."""
    N = (2 ** n) ** 3 * 27
    rng = random.Random(seed)
    firsts = range(N) if level1 is None else sorted(rng.sample(range(N), level1))
    return ([(0, 0, 0, u) for u in firsts] + [(1, 0, rng.randrange(N), rng.randrange(N)) for _ in range(count)] +
            [(2, rng.randrange(N), rng.randrange(N), rng.randrange(N)) for _ in range(count)])


def site_blocks(lattice, n, tau):
    """L, F2 and F3 by column from eval/oracles.py's per-site blocks, each column {row: value} assembled on the
    grid of 2^n sites per axis (a state index is site * 27 + velocity, the site's (z, y, x) with z slowest, as
    oracles.carleman_grid_blocks): no matrix of the grid is made, whose F3 at n = 2 has 34 million entries."""
    c, w = O.carleman_lattice(lattice)
    q, Ns = len(w), 2 ** n
    F1x, F2x, F3x = O.carleman_site_blocks(lattice, tau)

    def L(u):  # S = inflow from the upwind site minus I, F1 per site
        k, i = divmod(u, q)
        s = (k // (Ns * Ns), (k // Ns) % Ns, k % Ns)
        v = c[i][::-1]  # (cz, cy, cx), as the site's (z, y, x)
        t = [int((s[a] + v[a]) % Ns) for a in range(3)]
        out = {}
        for row, value in [(((t[0] * Ns + t[1]) * Ns + t[2]) * q + i, 1.0), (u, -1.0)] + [
                (k * q + r, F1x[r, i]) for r in np.nonzero(F1x[:, i])[0]]:
            out[row] = out.get(row, 0) + value
        return out

    def same_site(*states):
        sites = {u // q for u in states}
        return sites.pop() if len(sites) == 1 else None

    def F2(u, v):
        k = same_site(u, v)
        column = F2x[:, (u % q) * q + v % q] if k is not None else np.zeros(q)
        return {k * q + int(r): column[r] for r in np.nonzero(column)[0]}

    def F3(u, v, x):
        k = same_site(u, v, x)
        column = F3x[:, ((u % q) * q + v % q) * q + x % q] if k is not None else np.zeros(q)
        return {k * q + int(r): column[r] for r in np.nonzero(column)[0]}
    return L, F2, F3, (Ns ** 3) * q


def carleman_column(L, F2, F3, level, u, v, w):
    """A's column at (level, u, v, w), level 1 at (0, 0, u), 2 at (0, u, v), 3 at (u, v, w), as {(level, i, k, l): value}."""
    out = {}

    def put(key, value):
        out[key] = out.get(key, 0) + value
    if level == 0:
        for i, value in L(w).items():
            put((0, 0, 0, i), value)
    elif level == 1:
        for i, value in F2(v, w).items():
            put((0, 0, 0, i), value)
        for i, value in L(v).items():
            put((1, 0, i, w), value)
        for k, value in L(w).items():
            put((1, 0, v, k), value)
    else:
        for i, value in F3(u, v, w).items():
            put((0, 0, 0, i), value)
        for k, value in F2(v, w).items():
            put((1, 0, u, k), value)
        for i, value in F2(u, v).items():
            put((1, 0, i, w), value)
        for i, value in L(u).items():
            put((2, i, v, w), value)
        for k, value in L(v).items():
            put((2, u, k, w), value)
        for m, value in L(w).items():
            put((2, u, v, m), value)
    return out


@pytest.mark.parametrize('lattice, tau', [('d3q27', 0.6), ('d3q27_quarter', 1.0)])
@pytest.mark.parametrize('n', [0, 1])
def test_the_column_reference_is_the_oracles_grid_blocks(lattice, tau, n):
    """The per-site assembly above against oracles.carleman_grid_blocks, column by column, where that is small."""
    L, F2, F3, N = site_blocks(lattice, n, tau)
    S, F1, G2, G3, M = O.carleman_grid_blocks(lattice, n, tau)
    assert N == M

    def same(got, want):  # by value over both rows (at n = 0 the shift's 1 - 1 is an explicit 0)
        return max((abs(got.get(i, 0) - want.get(i, 0)) for i in set(got) | set(want)), default=0) < 1e-12
    grid = S + F1
    for u in range(N):
        assert same(L(u), {int(i): grid[i, u] for i in np.nonzero(grid[:, u])[0]}), u
    rng = random.Random(3)
    for rows, cols, values, block, arity in ((G2[0], G2[1], G2[2], F2, 2), (G3[0], G3[1], G3[2], F3, 3)):
        # 200 columns with entries and 200 at random (mostly empty), filtered without a dict of every entry
        targets = np.array(sorted(set(rng.sample(sorted(set(cols[:20000].tolist())), 200)) |
                                  {rng.randrange(N ** arity) for _ in range(200)}), dtype=cols.dtype)
        keep = np.isin(cols, targets)
        columns = {int(j): {} for j in targets}
        for i, j, value in zip(rows[keep], cols[keep], values[keep]):
            columns[int(j)][int(i)] = value
        for j, want in columns.items():
            states = [(j // N ** (arity - 1 - a)) % N for a in range(arity)]
            assert same(block(*states), want), (arity, states)


# (program, lattice, consts, tau): both D3Q27 programs; at n = 0 and 1 every level-1 column and 50 level-2 and level-3
# at n = 2, where x + 1 and x - 1 differ mod 2^n and the adders carry, 100 and 20
D3Q27 = [('lbm_d3q27_carleman', 'd3q27', {'tau': TAU}, 0.6), ('lbm_d3q27_carleman_quarter', 'd3q27_quarter', {}, 1.0)]


@pytest.mark.parametrize('name, lattice, consts, tau', D3Q27, ids=[d[1] for d in D3Q27])
@pytest.mark.parametrize('n, level1, count', [(0, None, 50), (1, None, 50), (2, 100, 20)], ids=['n0', 'n1', 'n2'])
def test_d3q27_by_columns_against_the_oracles_blocks(name, lattice, consts, tau, n, level1, count):
    L, F2, F3, N = site_blocks(lattice, n, tau)
    bits = 3 * n + 6  # a slot: the site's 3n qubits, then three velocity digits of 2

    def slot(u):  # a state index (site * 27 + velocity) to its register code
        site, vel = divmod(u, 27)
        return (site << 6) | ((vel // 9) << 4) | (((vel // 3) % 3) << 2) | (vel % 3)

    def index(code):
        site, d = code >> 6, code & 63
        digits = ((d >> 4) & 3, (d >> 2) & 3, d & 3)
        return None if max(digits) > 2 or site >= 8 ** n else site * 27 + digits[0] * 9 + digits[1] * 3 + digits[2]

    cols = d3q27_columns(n, level1, count)
    codes = [(c[0] << 3 * bits) | (slot(c[1]) << 2 * bits) | (slot(c[2]) << bits) | slot(c[3]) for c in cols]
    text, runs, _ = compiler.simulate_columns(core_mlir.program(program(name)), {'n': [str(n)]}, consts, codes)
    _, _, nonzeros, error, _ = runs[0]
    assert not error, error
    alpha = float(json.loads(text)['frontier'][0]['alpha']['decimal'][0])
    mask = (1 << bits) - 1
    for c, nz in zip(cols, nonzeros):
        got = {}
        for r, a in nz:
            key = (r >> 3 * bits, index((r >> 2 * bits) & mask), index((r >> bits) & mask), index(r & mask))
            assert None not in key and key[0] <= 2 or abs(alpha * a) < 1e-12, (c, r, a)  # nothing at a padding row
            got[key] = alpha * a
        want = carleman_column(L, F2, F3, *c)
        assert max(abs(complex(got.get(k, 0)) - want.get(k, 0)) for k in set(got) | set(want)) < 1e-8, c


@pytest.mark.parametrize('name, consts', [('lbm_d3q27_carleman', {'tau': TAU}), ('lbm_d3q27_carleman_quarter', {}),
                                          ('lbm_d1q3_carleman', {'tau': TAU})])
def test_the_headline_shares_one_l_one_f2_one_f3(name, consts):
    """The six blocks call L six times, f2 three times and f3 once; the headline builds one of
    each at the same alpha, so its T + R is below what the pieces alone cost at those multiplicities."""
    for n in (0, 1):
        head = compiled(program(name), n, consts)['frontier'][0]
        assert head['realization'].startswith('blocks⟨Schur') and 'shared⟩' in head['realization'], head['realization']
        assert head['realization'].count('piece:') == 3, head['realization']
        assert head['realization'].count('serves') == head['realization'].count('piece:') + head['realization'].count(
            'residual:')
        used = int(head['t']['at'][0]) + int(head['r']['at'][0])
        assert used > 0 and head['efficient'] and not head['blockers']


def test_the_shared_circuit_costs_less_than_the_pieces_at_their_multiplicities(tmp_path):
    n, consts = 0, {'tau': TAU}
    alone = {}
    for expression, copies in (('L', 6), ('f2', 3), ('f3', 1)):
        head = compiled(piece('lbm_d3q27_carleman', expression, tmp_path), n, consts)['frontier'][0]
        alone[expression] = copies * (int(head['t']['at'][0]) + int(head['r']['at'][0]))
    report = compiled(program('lbm_d3q27_carleman'), n, consts, lower=True)
    circuit = report['circuits'][0]
    assert circuit['t'] + circuit['r'] < sum(alone.values()), (circuit['t'], circuit['r'], alone)


# The σ₁ certificate's lower bounds: the compression to the block (level 0, level 2)
# (level 1 for D1Q3), then its core's exact σ₁, at every n; r ≤ α/lo, tight with that constant for the quarter weights.
LOWER = {'lbm_d3q27_carleman': (45 * 30 ** 0.5 / 2, '(0, 2)', {'tau': TAU}),
         'lbm_d3q27_carleman_quarter': (243 * 30 ** 0.5 / 8, '(0, 2)', {}),
         'lbm_d1q3_carleman': (10 * 6 ** 0.5 / 3, '(0, 1)', {'tau': TAU})}


@pytest.mark.parametrize('name', list(LOWER))
def test_the_certificates_lower_bound_is_a_blocks_core(name):
    lo, block, consts = LOWER[name]
    sizes = [0, 1, 2] if name != 'lbm_d1q3_carleman' else [1, 2, 3]
    report, *_ = compiler.compile(core_mlir.program(program(name)), {'n': [str(n) for n in sizes]}, consts, False,
                                  False, False)
    head = json.loads(report)['frontier'][0]
    for k in range(len(sizes)):
        assert f'the block {block}' in head['lo']['rule'][k], (sizes[k], head['lo']['rule'])
        assert abs(float(head['lo']['decimal'][k]) - lo) <= 1e-9 * lo, (sizes[k], head['lo'])
        low, high = (float(v) for v in head['lo']['ball'][k].strip('[]').split(','))
        assert low <= lo * (1 + 1e-12) and high >= lo * (1 - 1e-12), head['lo']['ball'][k]  # it encloses the value
        assert head['verdicts']['tight']['verdict'][k] == 'yes', (sizes[k], head['verdicts'])
        assert float(head['verdicts']['tight']['constant'][k]) >= float(head['alpha']['decimal'][k]) / lo  # rounded up


@pytest.mark.parametrize('name, n', [('lbm_d3q27_carleman', 0), ('lbm_d3q27_carleman_quarter', 0),
                                     ('lbm_d1q3_carleman', 0), ('lbm_d1q3_carleman', 100)])
def test_every_angle_of_the_circuit_is_written(name, n):
    """The loader entry sqrt(P) / sqrt(2 * sqrt(P) * sqrt(P)) of a Carleman block is 1/sqrt(2), so the angle that is
    -pi/32 + (arccos + arccos)/16 is 0 by its form, so the writer decides its sign by that form (a file at every n)."""
    _, consts = WEIGHTED[name]
    report, files, *_ = compiler.compile(core_mlir.program(program(name)), {'n': [str(n)]}, consts, False, False, True)
    entries = json.loads(report)['circuits']
    assert entries and all(not c['refusal'] for c in entries), [c['refusal'] for c in entries]
    assert files
