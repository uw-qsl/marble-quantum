"""The σ₁ certificate's soundness on the corpora: every corpus program at its three smallest sizes,
and every eval program at its simulated sizes, each frontier result's lo ≤ σ₁ ≤ hi at each target where it reports
them, σ₁ the dense matrix's (the denotation's), computed here only. A matrix past the dense decomposition's size in a
test is left out (its σ₁ is checked by the eval gates)."""
import json
from pathlib import Path

import pytest

import corpus_compile as C
import marble_quantum as marble
from certificate_check import check, sigma1
from marble_quantum._native import compiler
from marble_quantum.report_certificate import certificate_at
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir
import work_measure

ROOT = Path(__file__).resolve().parent.parent

# a decimal's relative error: the report's ten digits
DIGITS = 1e-9

# The corpora's tests are marked `corpus` (left out of the faults' runs: pyproject.toml); the tempting programs, the
# witnesses and the lemmas' instances are small and are not, so that the faults of the certificate meet them.

LEDGER = json.loads((ROOT / 'eval' / 'expected.json').read_text())


@pytest.mark.corpus
@pytest.mark.parametrize('name', C.names())
def test_a_corpus_programs_bounds_hold(name):
    check(C.checked(name), C.target_points(name), C.consts(name), C.exploratory(name))


IDENTITY = '[| [i == j] | i, j : Qubits 1 |]'
LAPLACIAN = '[| [j == (i + 1) mod 2^n] - 2 * [i == j] + [j == (i - 1) mod 2^n] | i, j : Qubits n |]'
HALF = '[| 0.5 * [i == j] | i, j : Qubits 1 * Qubits 1 * Qubits n |]'
CROSS = '[| 2 * [i == j] + n * ([j == (i + 1) mod 3] - [j == (i - 1) mod 3]) | i, j : Range 3 |]'

# Programs that tempt a rule past its premises, each at small sizes: a stencil's brackets on a rectangle (no circulant),
# maps not onto, not total, or wrapping a column wider than their modulus, a projector, a sum whose reverse triangle is
# negative, and products of these.
TEMPTING = {
    'tall stencil': 'param n >= 1\n[| [j == i] + [j == (i + 1) mod 2^(n+1)] + [j == (i - 1) mod 2^(n+1)] '
                    '| i : Qubits (n + 1), j : Qubits n |]\n',
    'wide stencil': 'param n >= 1\n[| [i == j] + [i == (j + 1) mod 2^(n+1)] + [i == (j - 1) mod 2^(n+1)] '
                    '| i : Qubits n, j : Qubits (n + 1) |]\n',
    'wrapping map': 'param n >= 1\n[| [i == j mod 2^n] | i : Qubits n, j : Qubits (n + 1) |]\n',
    'shifted map': 'param n >= 1\n[| [i == (j + 1) mod 2^n] | i : Qubits n, j : Qubits (n + 1) |]\n',
    'partial map': 'param n >= 1\n[| [i == j + 1] | i, j : Range (2^n + 1) |]\n',
    'doubling map': 'param n >= 1\n[| 3 * [i == 2 * j] | i : Qubits (n + 1), j : Qubits n |]\n',
    'reflection': 'param n >= 1\n[| -2 * [i == 2^n - 1 - j] | i, j : Qubits n |]\n',
    'unit vector': 'param n >= 1\n[| [i == 0] | i : Qubits n, j : Range 1 |]\n',
    'pinned column': 'param n >= 1\n[| [j == 1] * [i == 0] | i : Qubits n, j : Range 3 |]\n',
    'stencil minus identity': 'param n >= 1\n[| [j == (i + 1) mod 2^n] + [j == (i - 1) mod 2^n] - 5 * [i == j] '
                              '| i, j : Qubits n |]\n',
    'odd modulus': 'param n >= 1\n[| [j == (i + 1) mod (2 * n + 1)] - [j == (i - 1) mod (2 * n + 1)] '
                   '| i, j : Range (2 * n + 1) |]\n',
    # an equation track that is an exclusive-or leaves the row extent: the rows hold no entry there
    'an equation track flipped out of its extent': 'param n >= 1\n[| [i == j.1 and i == j.2 xor (1 << n)] '
                                                   '| i : Qubits n, j : Qubits n * Qubits n |]\n',
    'an equation track flipped on a range of three': 'param n >= 1\n[| [i == j.1 and i == j.2 xor 1] '
                                                    '| i : Range 3, j : Range 3 * Range 3 |]\n',
    'an equation track flipped inside its extent': 'param n >= 1\n[| [i == j.1 and i == j.2 xor 1] '
                                                   '| i : Qubits n, j : Qubits n * Qubits n |]\n',
    # A @ V with V an equation track flipped on a range of three (its row 2 is empty, so it is no co-isometry): A reads row 2
    'a projector on the empty row of a flipped copy': 'param n >= 1\n[| [i == 2] * [j == 2] | i, j : Range 3 |] @ '
                                                     '[| [i == j.1 and i == j.2 xor 1] | i : Range 3, j : Range 3 * Range 3 |]\n',
    'a flip by the extent itself': 'param n >= 1\n[| 3 * [i == j xor (1 << n)] | i : Qubits n, j : Qubits n |]\n',
    # a copy into a longer range: its rows do not all reach an entry by the rule (it claims no σ₁ there)
    'copy into a longer range': 'param n >= 1\n[| [i == j.1 and i == j.2] | i : Qubits n, j : Qubits n * Qubits (n + 1) |]\n',
    # components of constant extent whose tuples number past kSmallExtent (4 × 5): the witness does not enter the push
    'twenty tuples of small components': 'param n >= 1\ntable r : Range 5 -> Value = (1, -2, 3, -1, 2)\n'
                                         '[| [i == j] * r[i.3] + [i.1 == j.1 and i.2 == (j.2 + 1) mod 4 and i.3 == j.3] '
                                         '| i, j : Qubits n * Range 4 * Range 5 |]\n',
    # an n-ary ⊗'s prefix I ⊗ I is built in the class of I ⊗ I ⊗ L, whose lo it must not take
    'scaled kron chain': f'param n >= 1\n2 * ({IDENTITY} kron {IDENTITY} kron {LAPLACIAN})\n',
    'kron chain and a half': f'param n >= 1\n{IDENTITY} kron {IDENTITY} kron {LAPLACIAN} + {HALF}\n',
    # a table's entry that reads the size has a value at each size, not the first size's at every size (a Ritz bound
    # read 3 − 2n at n = 1 and gave lo = 9 at n = 3, where σ₁ is 5; 4^(−n) at n = 2 gave lo above α at n = 3)
    'a table entry changing sign with the size': 'param n >= 1\ntable w : Range 1 -> Value = (3 - 2*n)\n'
                                                 '[| w[0] * [i == j] + 1 | i, j : Qubits n |]\n',
    'a table entry shrinking with the size': 'param n >= 1\ntable w : Range 1 -> Value = (4.0^(-n))\n'
                                             '[| w[0] * [i == j] + 1 | i, j : Qubits n |]\n',
}
# A scale's sign and phase enter a product state's expectation: s·A's is s·⟨A⟩, so a difference A − B must not read
# as A + B
# (lo 5n/4 + 5(n − 1)/4 against σ₁ = √2 at every n). At n ≥ 2, the second sum's sites.
ISING = 'sum k : Range n. Z(k) @ Z((k + 1) mod n) + X(k)'
OPEN_ISING = 'sum k : Range (n - 1). Z(k) @ Z(k + 1) + {} * X(k)'
SIGNED = {
    'a difference of two chains': f'param n >= 2\nuse pauli(Qubits n)\n({ISING}) + (-1 * ({OPEN_ISING.format(1)}))\n',
    'a difference written with minus': f'param n >= 2\nuse pauli(Qubits n)\n({ISING}) - ({OPEN_ISING.format(2)})\n',
    'a sum with a phase': f'param n >= 2\nuse pauli(Qubits n)\n({ISING}) + im * ({OPEN_ISING.format(1)})\n',
    'a sum with a negative phase': f'param n >= 2\nuse pauli(Qubits n)\n({ISING}) + -1 * im * ({OPEN_ISING.format(1)})\n',
    'a difference of halves': f'param n >= 2\nuse pauli(Qubits n)\n0.5 * ({ISING}) - 0.5 * ({OPEN_ISING.format(1)})\n',
}
# a bound chosen at one target is no bound at another: lo(A) = 2 − 2n is the best at n = 0, and its square at n = 10
# would be 324 against σ₁ = 304
SPREAD = {
    'reverse triangles squared': ('param n >= 0\n' + CROSS + ' kron ' + CROSS + '\n', [0, 10]),
}


@pytest.mark.parametrize('name', sorted(TEMPTING))
def test_a_tempting_programs_bounds_hold(name):
    check(marble.check_source(TEMPTING[name]), [{'n': n} for n in (1, 2, 3)], {})


@pytest.mark.parametrize('name', sorted(SIGNED))
def test_a_scales_sign_and_phase_hold(name):
    check(marble.check_source(SIGNED[name]), [{'n': n} for n in (2, 3, 4)], {})


@pytest.mark.parametrize('name', sorted(SPREAD))
def test_a_bound_holds_at_every_target(name):
    source, sizes = SPREAD[name]
    check(marble.check_source(source), [{'n': n} for n in sizes], {})


# The witnesses at the sizes where their premises fail: a Gram matrix singular (the tapers coincide at N = 1, 2),
# an interval empty, an offset longer than the range, a periodic wrap. Each is a bound at every size it claims or no
# bound.
DIRICHLET = '[| 2 * [i == j] - [j == i + 1] - [j == i - 1] | i, j : Range N |]'
WITNESSES = {
    'dirichlet': f'param N >= 1\n{DIRICHLET}\n',
    'second difference with ends': 'param N >= 1\n[| [j == i + 1] - 2 * [i == j] + [j == i - 1] | i, j : Range N |]\n',
    'fourth-order derivative with ends': 'param N >= 1\n[| 2/3 * ([j == i + 1] - [j == i - 1]) '
                                         '- 1/12 * ([j == i + 2] - [j == i - 2]) | i, j : Range N |]\n',
    'a long reach': 'param N >= 1\n[| 3 * [i == j] - [j == i + 5] + 2 * [j == i - 4] | i, j : Range N |]\n',
    'a queue generator': 'param b >= 0\n[| [i == j + 1] + 3/2 * [i == j - 1] - [i == j] * ([j < 2^b - 1] '
                         '+ 3/2 * [0 < j]) | i, j : Qubits b |]\n',
    'a rank-one piece minus the identity': 'param N >= 1\n[| (i + 1) - [i == j] | i, j : Range N |]\n',
    'a rank-one piece and a stencil': 'param N >= 1\n[| (i + 1) * (j + 1) + [j == i + 1] - [i == j] | i, j : Range N |]\n',
    'a weight on a stencil': 'param N >= 1\n[| (i + 1) * [j == i + 1] + (N - i) * [i == j] | i, j : Range N |]\n',
    'a bound on one side': 'param N >= 1\n[| [i == j] * [j < N - 2] + 2 * [j == i + 1] * [0 < i] | i, j : Range N |]\n',
    'a tensor product of stencils': f'param N >= 1\n{DIRICHLET} kron {DIRICHLET}\n',
    'a sum of two stencils on a product': f'param N >= 1\n{DIRICHLET} kron [| [i == j] | i, j : Range 2 |] '
                                          f'+ [| [j == i + 1] | i, j : Range N |] kron [| [i == j] | i, j : Range 2 |]\n',
    'black-scholes': 'param N >= 1\nconst sigma, r\n[| (sigma^2 * N^2 / 2 + (r - sigma^2 / 2) * N / 2) * [j == i + 1] '
                     '- (sigma^2 * N^2 + r) * [i == j] + (sigma^2 * N^2 / 2 - (r - sigma^2 / 2) * N / 2) '
                     '* [j == i - 1] | i, j : Range N |]\n',
}


@pytest.mark.parametrize('name', sorted(WITNESSES))
def test_a_witness_bound_holds_at_every_size(name):
    source = WITNESSES[name]
    prog = marble.check_source(source)
    param = 'b' if 'param b' in source else 'N'
    sizes = (0, 1, 2, 3, 4, 5, 8, 9) if param == 'b' else (1, 2, 3, 4, 5, 6, 9)
    check(prog, [{param: n} for n in sizes], {'sigma': '1/5', 'r': '1/20'} if 'sigma' in source else {})


# A component of constant extent up to 16 is pushed a value at a time (Vector.h): the witness x starts as one piece per
# value, its entry there in the coefficient, and yᴴ closes such a component with its entry, conjugated; a comprehension
# that reads only with those values given (a table at the component) is pushed where its entries do not sum whole.
# Pushing x with a profile for every component declines on a small column, so a product, or a table read at a small
# index, had no witness bound (the eval's elasticity, queues and D2Q9 time marching are such). Each case: sound at every
# size, and reached at every size (by the push where the comment says so; the others are its neighbours, which other
# rules reach).
TARGETED = ROOT / 'tests' / 'programs' / 'targeted'
K2 = 'table k : Range 2 * Range 2 -> Value = (2, -1, -1, 2)\n'
R3 = 'table r : Range 3 -> Value = (1, 2, 3)\n'
SHIFT2 = '[| [i.1 == (j.1 + 1) mod 2^n and i.2 == j.2] | i, j : Qubits n * Range 2 |]'
SMALL = {
    # by the push: Gᵀ·G on the elements' two corners, σ₁ = 2 by the uniform vector (equal to α: tight, c = 1)
    'a table offset into a shift': (TARGETED / 'S1.mb').read_text(),
    # by the push, at the largest small extent; 17 is large, its neighbour (summed whole)
    'a range of sixteen': 'param n >= 1\ndef D = [| (i.2 + 1) * [i == j] | i, j : Qubits n * Range 16 |]\nD @ D\n',
    'a range of seventeen': 'param n >= 1\ndef D = [| (i.2 + 1) * [i == j] | i, j : Qubits n * Range 17 |]\nD @ D\n',
    'a range of one': 'param n >= 1\ndef A = [| 3 * [i == j] | i, j : Qubits n * Range 1 |]\nA @ A\n',
    # by the push: a small component before a large one, and one between two large ones
    'a small component first': f'param n >= 1\n{R3}[| r[i.1] * [i == j] + [i.1 == j.1 and i.2 == (j.2 + 1) mod 2^n] '
                               f'| i, j : Range 3 * Qubits n |]\n',
    'a small component between two large ones': (TARGETED / 'S2.mb').read_text(),
    # by the push: every component small (the taper by i is 0 at 0, a piece left out), and beside a large one
    'a small product alone': f'param n >= 1\n{K2}def K = [| k[i, j] | i, j : Range 2 |]\nK @ K\n',
    'a small table squared': f'param n >= 1\n{K2}def K = [| k[i, j] | i, j : Range 2 |]\n'
                             f'[| [i == j] | i, j : Qubits n |] kron (K @ K)\n',
    # by the push: an Erlang phase chain, the left and right vectors of Ritz unlike
    'a phase chain': (TARGETED / 'S3.mb').read_text(),
    # neighbours: tables at a small index that other rules reach (a ⊗ of leaves, a compression, an isometry)
    'a table on a range of three': f'param n >= 1\n{R3}[| r[i.2] * [i == j] | i, j : Qubits n * Range 3 |]\n',
    'a product through a range of two': f'param n >= 1\n{K2}def A = [| [i.1 == j.1] * k[i.2, j.2] '
                                        f'| i, j : Qubits n * Range 2 |]\n{SHIFT2} @ A @ {SHIFT2}\'\n',
    'two small components': f'param n >= 1\n{K2}{R3}[| [i.1 == j.1] * k[i.2, j.2] * r[i.3] * [i.3 == j.3] '
                            f'| i, j : Qubits n * Range 2 * Range 3 |]\n',
    'a stencil beside a small table': f'param n >= 1\n{K2}[| [j == (i + 1) mod 2^n] + [j == (i - 1) mod 2^n] '
                                      f'| i, j : Qubits n |] kron [| k[i, j] | i, j : Range 2 |]\n',
    'a one-dimensional element assembly': f'param n >= 1\n{K2}table o : Range 2 -> Index = (0, 1)\n'
                                          'def G = [| [x == (e.1 + o[e.2]) mod 2^n] | x : Qubits n, e : Qubits n * Range 2 |]\n'
                                          'def D = [| [e.1 == f.1] * k[e.2, f.2] | e, f : Qubits n * Range 2 |]\n'
                                          "G @ D @ G'\n",
    'a box on the small component': f'param n >= 1\n{R3}def A = [| [i == j] * [i.2 < 2] * r[i.2] '
                                    f'| i, j : Qubits n * Range 3 |]\nA @ A\n',
}


def reached(prog, param: str, sizes, values: dict) -> list[dict]:
    """The frontier of one compilation at the sizes, each result's lo asserted known at every one."""
    text, _, _, _ = compiler.compile(core_mlir.program(prog), {param: [str(n) for n in sizes]}, values, False, False,
                                     False)
    frontier = json.loads(text)['frontier']
    for r in frontier:
        assert 'unknown' not in r['lo']['decimal'], (r['realization'], r['lo'], r['verdicts']['tried'])
    return frontier


@pytest.mark.parametrize('name', sorted(SMALL))
def test_a_witness_through_small_components_holds_and_is_reached(name):
    source = SMALL[name]
    prog = marble.check_source(source)
    param = 'b' if 'param b' in source else 'n'
    sizes = (1, 2, 3, 4)
    check(prog, [{param: n} for n in sizes], {})
    reached(prog, param, sizes, {})


def weighted_shifts(r1: int, r2: int, n: int) -> str:
    """A @ B with A of n × (r1, r2), entry [k.2 == i]·(k.1 + 1), and B of (r1, r2) × n, entry [k.2 == (j + k.1) mod
    n]: Σ_k (k + 1)·S^k on Z_n where r2 ≥ n, the witness pushed through B's two small row components."""
    a = f'!marble.matrix<["{n}"], ["{r1}", "{r2}"]>'
    b = f'!marble.matrix<["{r1}", "{r2}"], ["{n}"]>'
    m = f'!marble.matrix<["{n}"], ["{n}"]>'
    return f'''module {{
  marble.program "" {{
    %0 = marble.comp "i", "k" (#marble.scalar<"[$k.2 == $i] * ($k.1 + 1)">) : {a}
    %1 = marble.comp "k", "j" (#marble.scalar<"[$k.2 == ($j + $k.1) mod {n}]">) : {b}
    %2 = marble.matmul %0, %1 : ({a}, {b}) -> {m}
    marble.return %2 : {m}
  }}
}}
'''


# A push through a comprehension whose small row components number more tuples than a witness may (kSmallExtent, 16)
# is metered tuple by tuple (CertifierApply.cpp's charged), not declined: declined past 16, the products 18, 20 and 25
# lost lo, the ratio and the tight verdict with no cut and no warning, where the push gives σ₁. The neighbours at 15 and
# 16 (no product of small extents is 17: a component of 17 is large).
@pytest.mark.parametrize('r1, r2, n', [
    (3, 5, 5), (5, 3, 3), (2, 8, 8), (8, 2, 2), (4, 4, 4),  # 15 and 16 tuples
    (2, 9, 9), (9, 2, 2), (3, 6, 3), (6, 3, 6), (5, 4, 4), (5, 5, 5), (3, 6, 6),  # 18, 20 and 25 tuples
])
def test_a_push_through_small_rows_of_many_tuples_reaches_the_norm(r1, r2, n):
    import numpy as np
    left = np.zeros((n, r1 * r2))
    right = np.zeros((r1 * r2, n))
    for k1 in range(r1):
        for k2 in range(r2):
            for i in range(n):
                left[i, k1 * r2 + k2] = (k1 + 1) * (k2 == i)
                right[k1 * r2 + k2, i] = k2 == (i + k1) % n
    norm = np.linalg.norm(left @ right, 2)
    report = json.loads(compiler.compile(weighted_shifts(r1, r2, n), {}, {}, False, False, False)[0])
    assert report['frontier']
    for member in report['frontier']:
        proof = certificate_at(member, 0)
        lo = proof['lo']['decimal']
        assert lo != 'unknown', (member['realization'], proof['lo'], proof['verdicts'].get('tried'))
        assert norm * (1 - DIGITS) <= float(lo) <= norm * (1 + DIGITS), (member['realization'], lo, norm)
        assert proof['verdicts']['tight']['verdict'] == 'yes', (member['realization'], proof['verdicts']['tight'])


# The same through three index components, in the language: A of N × (a, b, N), entry [j.3 == (i + 1) mod N]·(1 + j.1
# + j.2), times B of (a, b, N) × N, entry [i.3 == j], is c·S on Z_N, c = Σ (1 + p + q) over p < a, q < b (192 for
# a, b = 4, 8), whose σ₁ is c at every N; with A's first factor the Dirichlet stencil 2[j.3 == i] − [j.3 == i + 1] −
# [i == j.3 + 1] it is c·D_N. The products 32 and 18 of small extents were declined with no cut and no warning; 16 is
# the neighbour that was not. lo is σ₁ to the report's digits, but on c·D_8, where the Ritz bound over the stencil's
# vectors stops within 10^−8 of it; the ratio's upper end is known.
def shifted_sum(a: int, b: int, stencil: bool) -> str:
    row = '(2 * [j.3 == i] - [j.3 == i + 1] - [i == j.3 + 1])' if stencil else '[j.3 == (i + 1) mod N]'
    return (f'param N\n[| {row} * (1 + j.1 + j.2) | i : Range N, j : Range {a} * Range {b} * Range N |] @ '
            f'[| [i.3 == j] | i : Range {a} * Range {b} * Range N, j : Range N |]\n')


@pytest.mark.parametrize('a, b, stencil', [
    (4, 4, False), (4, 8, False), (4, 4, True), (4, 8, True), (2, 9, True),
])
def test_a_push_through_three_components_of_many_tuples_reaches_the_norm(a, b, stencil):
    import numpy as np
    sizes = (3, 5, 8)
    weight = sum(1 + p + q for p in range(a) for q in range(b))
    text, _, _, _ = compiler.compile(core_mlir.program(marble.check_source(shifted_sum(a, b, stencil))),
                                     {'N': [str(n) for n in sizes]}, {}, False, False, False)
    report = json.loads(text)
    assert report['frontier']
    for k, n in enumerate(sizes):
        left = np.zeros((n, a * b * n))
        right = np.zeros((a * b * n, n))
        for p in range(a):
            for q in range(b):
                for col in range(n):
                    j = (p * b + q) * n + col
                    for i in range(n):
                        factor = (2 * (col == i) - (col == i + 1) - (i == col + 1)) if stencil else col == (i + 1) % n
                        left[i, j] = factor * (1 + p + q)
                    right[j, col] = 1
        norm = np.linalg.norm(left @ right, 2)
        closed = weight * ((2 + 2 * np.cos(np.pi / (n + 1))) if stencil else 1)
        assert abs(norm - closed) <= DIGITS * closed, (norm, closed)
        below = 1e-8 if stencil and n == 8 else DIGITS
        for member in report['frontier']:
            proof = certificate_at(member, k)
            lo = proof['lo']['decimal']
            assert lo != 'unknown', (n, member['realization'], proof['lo'], proof['verdicts'].get('tried'))
            assert norm * (1 - below) <= float(lo) <= norm * (1 + DIGITS), (n, member['realization'], lo, norm)
            assert proof['ratio']['high'] != 'unknown', (n, member['realization'], proof['ratio'])


# The eval's programs the push reaches at their simulated sizes: elasticity's α is σ₁ (tight, c 3/2 by the uniform
# ⊗ alternating ⊗ uniform vector), the Erlang queue tight with c 17/16, the Coxian queue and D2Q9's time marching
# bounded below; lo ≤ σ₁ at each.
EVAL_SMALL = {
    'fem_q4_elasticity_periodic': ('n', (1, 2), {}),
    'fem_q4_elasticity_periodic_inclusion': ('n', (1, 2), {}),
    'queue_erlang3': ('b', (1, 2, 4), {'lam': '4/5'}),
    'queue_coxian3': ('b', (1, 2, 4), {'lam': '4/5'}),
    'lbm_d2q9_carleman_time_marching': ('n', (1,), {'omega': '5/4', 'h': '1/2'}),
}


@pytest.mark.parametrize('name', sorted(EVAL_SMALL))
def test_an_eval_program_through_small_components_is_reached(name):
    param, sizes, values = EVAL_SMALL[name]
    prog = marble.check_file(ROOT / 'eval' / 'programs' / f'{name}.mb')
    fixed = {'nt': 2} if name.startswith('lbm') else {}
    check(prog, [{param: n} | fixed for n in sizes], values)
    text, _, _, _ = compiler.compile(core_mlir.program(prog), {param: [str(n) for n in sizes]} |
                                     {p: [str(v)] for p, v in fixed.items()}, values, False, False, False)
    head = json.loads(text)['frontier'][0]
    assert 'unknown' not in head['lo']['decimal'], (head['lo'], head['verdicts']['tried'])


# Each transfer rule at a fixed instance whose σ₁ is closed: lo is that value at every size, and
# at most dense σ₁ (the lemma's check against the oracle). L's σ₁ is 4 from n = 1 (the character at π).
REFLECTION = '[| [i == 2^n - 1 - j] | i, j : Qubits n |]'
LEMMAS = {
    'a leaf at σ₁, the map': ('param n >= 1\n[| 3 * [i == (j + 1) mod 2^n] | i, j : Qubits n |]\n', lambda n: 3.0),
    'a leaf at σ₁, rank one': ('param n >= 1\n[| j + 1 | i : Qubits n, j : Range 2 |]\n',
                               lambda n: (2 ** n * 5) ** 0.5),
    'a scale': (f'param n >= 1\n-3 * {LAPLACIAN}\n', lambda n: 12.0),
    '⊗': (f'param n >= 1\n[| 2 * [i == j] | i, j : Qubits 1 |] kron {LAPLACIAN}\n', lambda n: 8.0),
    'isometric factors': (f'param n >= 1\n{REFLECTION} @ {LAPLACIAN} @ [| [i == (j + 1) mod 2^n] | i, j : Qubits n |]\n',
                          lambda n: 4.0),
    # the copy map y = y = y: an equation between tracks, every row its entry (a co-isometry), the f2 and f3 of Carleman
    'a co-isometry, the copy map': ('param n >= 1\n[| [i == j.1 and i == j.2] | i : Qubits n, j : Qubits n * Qubits n |]\n',
                                    lambda n: 1.0),
    'a co-isometry, a copy and a rotation': ('param n >= 1\n[| [i == j.1 and j.2 == (i + 1) mod 2^n] '
                                             '| i : Qubits n, j : Qubits n * Qubits n |]\n', lambda n: 1.0),
    # nonnegative multiples of permutations: the uniform vector is an eigenvector, σ₁ = Σ c (as in the ssh chain)
    'a sum of permutations, the uniform vector': (
        'param n >= 1\n[| 3/2 * [i == j xor 1] + 1/2 * [i == (j + 1) mod 2^n] | i, j : Qubits n |]\n', lambda n: 2.0),
    'a sum of permutations with consts': (
        'param n >= 1\nconst v, w\n[| v * [i == j xor 1] + w * [i == (j + 1) mod 2^n] | i, j : Qubits n |]\n',
        lambda n: 1.5, {'v': '1', 'w': '1/2'}),
    # a negative weight and a phase: M1 = (Σ c)·1 whatever their signs
    'permutations with a negative weight': (
        'param n >= 1\n[| 3/2 * [i == j xor 1] - 1/2 * [i == (j + 1) mod 2^n] | i, j : Qubits n |]\n', lambda n: 1.0),
    'permutations of opposite signs, a const': (
        'param n >= 1\nconst w\n[| [i == j xor 1] + w * [i == (j + 1) mod 2^n] | i, j : Qubits n |]\n', lambda n: 0.5,
        {'w': '-1/2'}),
    'three permutations beside a ⊗': (
        'param n >= 1\n[| 2 * [i == j] | i, j : Qubits 1 |] kron [| [i == j xor 1] + 3 * [i == (j + 1) mod 2^n] '
        '| i, j : Qubits n |]\n', lambda n: 8.0),
    # a const's scale: c ≠ 0 is not decided when the map is matched, and σ₁ = |c| needs it not (the Carleman τ)
    'a copy map by a const': ('param n >= 1\nconst t\n[| -3 / (2 * t) * [i == j.1 and i == j.2] '
                              '| i : Qubits n, j : Qubits n * Qubits n |]\n', lambda n: 2.5, {'t': '3/5'}),
}


@pytest.mark.parametrize('name', sorted(LEMMAS))
def test_a_lemmas_instance_is_reached(name):
    source, closed, *rest = LEMMAS[name]
    values = rest[0] if rest else {}
    prog = marble.check_source(source)
    sizes = (1, 2, 3)
    check(prog, [{'n': n} for n in sizes], values)
    text, _, _, _ = compiler.compile(core_mlir.program(prog), {'n': [str(n) for n in sizes]}, values, False, False,
                                     False)
    for r in json.loads(text)['frontier']:
        for k, n in enumerate(sizes):
            assert r['lo']['decimal'][k] != 'unknown', (n, r['realization'], r['verdicts']['tried'])
            want = closed(n)
            assert abs(float(r['lo']['decimal'][k]) - want) <= DIGITS * want, (n, r['realization'], r['lo'], want)


# The lemmas whose instance is a floor (a stronger rule may beat it) or equals the dense σ₁:
# ⊕ and a select over a register: the largest block's lo, here 2 at every n; a sum's reverse triangle, lo(7I) − hi(S + Sᵀ)
# = 7 − 2 = 5 on a range with ends (σ₁ = 7 + 2cos(π/(N + 1))); and a Ritz bound decided without forming its root: the
# subspace [u, 1] of u·1ᵀ − I reduces it, so lo is σ₁ itself (the sign test of 2.6 accepts c = σ₁(1 − 10^-9)).
FLOORS = {
    'a select over a register': ('param n >= 1\ndsum a : Range 3. 2 * [| [i == (j + a) mod 2^n] | i, j : Qubits n |]\n',
                                  lambda n: 2.0, (1, 2, 3)),
    "a sum's reverse triangle": ('param N >= 3\n[| 7 * [i == j] + [j == i + 1] + [j == i - 1] | i, j : Range N |]\n',
                                  lambda n: 5.0, (3, 4, 6, 9)),
}


@pytest.mark.parametrize('name', sorted(FLOORS))
def test_a_lemmas_floor_is_reached_and_sound(name):
    source, floor, sizes = FLOORS[name]
    prog = marble.check_source(source)
    parameter = 'n' if 'param n' in source else 'N'
    check(prog, [{parameter: n} for n in sizes], {})
    text, _, _, _ = compiler.compile(core_mlir.program(prog), {parameter: [str(n) for n in sizes]}, {}, False, False,
                                     False)
    for r in json.loads(text)['frontier']:
        for k, n in enumerate(sizes):
            assert r['lo']['decimal'][k] != 'unknown', (n, r['realization'], r['verdicts']['tried'])
            assert float(r['lo']['decimal'][k]) >= floor(n) * (1 - DIGITS), (n, r['realization'], r['lo'])


@pytest.mark.parametrize('size', [2, 3, 4, 5, 8])
def test_a_ritz_bound_on_a_reducing_subspace_is_sigma1(size):
    prog = marble.check_source('param N >= 1\n[| (i + 1) - [i == j] | i, j : Range N |]\n')
    text, _, _, _ = compiler.compile(core_mlir.program(prog), {'N': [str(size)]}, {}, False, False, False)
    want = sigma1(prog, {'N': size}, {})
    got = float(json.loads(text)['frontier'][0]['lo']['decimal'][0])
    assert abs(got - want) <= DIGITS * want, (size, got, want)


# The uniform-vector rule (constant row and column sums) declines where its premises fail: rows that do not all sum
# alike, a map that is no bijection, and still the bounds hold. A negative weight does not decline it: M1 = (Σ c)·1.
UNIFORM_DECLINES = {
    'unequal row sums': 'param n >= 1\n[| [i == j xor 1] + [i == 0] | i, j : Qubits n |]\n',
    # (its sums are constant: rows 4, columns 2, so √8 would be a sound tight bound; the map leaf sets sums only for a map
    # whose rows are all reached by steps of the row's own extent, so this one has none: a missed bound, pinned here)
    'a map from a wider register, a bound missed': 'param n >= 1\n[| [i == j mod 2^n] + [i == (j + 1) mod 2^n] | i : Qubits n, j : Qubits (n + 1) |]\n',
}


@pytest.mark.parametrize('name', sorted(UNIFORM_DECLINES))
def test_the_uniform_vector_rule_declines_without_its_premises(name):
    source = UNIFORM_DECLINES[name]
    prog = marble.check_source(source)
    check(prog, [{'n': n} for n in (1, 2, 3)], {})
    text, _, _, _ = compiler.compile(core_mlir.program(prog), {'n': ['1', '2', '3']}, {}, False, False, False)
    for r in json.loads(text)['frontier']:
        rules = r['lo']['rule']  # each size's
        assert not any('uniform vector of a matrix' in (rule or '') for rule in rules), (name, rules)


def eval_cases():
    for run in LEDGER['runs']:
        for program in run['programs']:
            yield pytest.param(program['file'], program.get('simulate') or [{}], program.get('consts') or {},
                               id=f"{run['id']}-{Path(program['file']).stem}")


@pytest.mark.corpus
@pytest.mark.parametrize('file, points, values', list(eval_cases()))
def test_an_eval_programs_bounds_hold(file, points, values):
    try:
        prog = marble.check_file(ROOT / 'eval' / file)
    except MarbleError:
        return  # refused by the front end: a table that grows with n
    check(prog, [{k: int(v) for k, v in point.items()} for point in points], values)


# The trace bounds of a Toeplitz matrix with ends (CertifierTrace.cpp): the report's bound at N is exactly
# (tr((AᵀA)^k)/N)^(1/2k) of the dense matrix, from the size the line begins (2k·reach), and no bound before it.
TRACE_STENCILS = {
    'dirichlet': {-1: -1, 0: 2, 1: -1},
    'a reach of two, unequal sides': {-2: 1, 0: 3, 1: -2},
    'rational coefficients': {-1: 1 / 2, 0: -3 / 4, 2: 5 / 3},
    'a one-sided shift': {0: 1, 3: 2},
}


@pytest.mark.parametrize('name', sorted(TRACE_STENCILS))
def test_a_trace_bound_is_the_dense_traces_from_the_size_the_line_begins(name):
    import numpy as np
    from fractions import Fraction
    stencil = TRACE_STENCILS[name]
    terms = ' + '.join(f'({Fraction(c).limit_denominator(100)}) * [j == i + ({d})]' for d, c in stencil.items())
    prog = marble.check_source(f'param N >= 1\n[| {terms} | i, j : Range N |]\n')
    reach = max(abs(d) for d in stencil)
    sizes = [1, 2, 3, 4, 6, 7, 9, 13, 20, 31]
    text, _, _, _ = compiler.compile(core_mlir.program(prog), {'N': [str(n) for n in sizes]}, {}, False, False, False)
    head = json.loads(text)['frontier'][0]
    found = 0
    for index, n in enumerate(sizes):
        certificate = certificate_at(head, index)  # each size's bounds
        for bound in [certificate['lo'], *certificate['lo']['also']]:
            rule = bound['rule'] or ''
            if not rule.startswith('the trace bound, k = '):
                continue
            k = int(rule.split('k = ')[1].split(':')[0])
            value = bound['decimal']
            if n < max(1, 2 * k * reach):
                assert value == 'unknown', (name, k, n, value)
                continue
            a = np.zeros((n, n))
            for d, c in stencil.items():
                for i in range(n):
                    if 0 <= i + d < n:
                        a[i, i + d] = c
            want = (np.trace(np.linalg.matrix_power(a.T @ a, k)) / n) ** (1 / (2 * k))
            assert abs(float(value) - want) <= 1e-9 * want, (name, k, n, value, want)
            found += 1
    assert found, name
    check(prog, [{'N': n} for n in sizes], {})


# Entries along a pin: [row == f(col)] puts the support on the pin's graph, so the entries are the weight along that
# line, valued where it meets the matrix's edge and kept only where that position is proved inside the matrix. The
# shift's corners are all 0: with corners alone no entry bound met α = |c|, so the witnesses run; at b = 2^100 their
# Ritz bound's decisions must stay polylog. The neighbours by hand: offsets and scales, a pin partly
# out of range, the other side's pin, a weight 0 at the line's ends and not inside, complex weights, a pin not linear.
PINS = {
    'a shift': '[i == j + 1]',
    'a scaled pin': '[i == 2 * j + 1]',
    'the anti-diagonal': '[i == N - 1 - j]',
    'a pin partly out of range': '[i == j + 5]',
    'the column side': '[j == i + 1]',
    'a weight 0 at the ends': '[i == j] * i * (N - 1 - i)',
    'a weighted shift': '[i == j + 1] * (j + 1)',
    'a falling weighted shift': '[i == j + 1] * (N - 1 - j)',
    'a phase': 'phase(1, 3) * [i == j + 1]',
    'a complex weight on the anti-diagonal': '(2.0 - 3.0 * sqrt(-1.0)) * [j == N - 1 - i]',
    'a pin not linear': '[i == j * j]',
    'two pins summed': '[i == j] + [i == j + 1]',
    'a weight reading both sides': '[i == j + 1] * (i - j)',
    'a pin cut short': '[i == j + 1] * [j < 2]',
    # no position of the pin's proved inside the matrix: the corners hold the bound (σ₁ at N = 2)
    'a square pin weighted': '[i == j * j] * (j + 2)',
    'an exclusive-or pin weighted': '[i == (j xor 1)] * (j + 1)',
    'a pin on the column, scaled': '[j == 2 * i]',
}


@pytest.mark.parametrize('name', sorted(PINS))
def test_entries_along_a_pin_bound_sigma1_below(name):
    prog = marble.check_source(f'param N >= 1\n[| {PINS[name]} | i, j : Range N |]\n')
    check(prog, [{'N': n} for n in (1, 2, 3, 6, 9)], {})


def lo_of(source: str, sizes: dict, consts: dict | None = None) -> tuple[dict, dict]:
    text, *_ = compiler.compile(core_mlir.program(marble.check_source(source)),
                                {p: [str(v)] for p, v in sizes.items()}, consts or {}, False, False, False)
    report = json.loads(text)
    return report['frontier'][0], report


@pytest.mark.parametrize('b', [8, 2 ** 100, 2 ** 200])
def test_a_shifts_entry_is_its_alpha_at_every_size(b):
    # σ₁ = |c| (c times a partial permutation); its entry at (1, 0) is |c|, α's own node, so nothing else is asked
    head, report = lo_of('param b >= 1\nconst c\n[| c * [i == j + 1] | i, j : Range (2^b) |]\n', {'b': b}, {'c': '3/2'})
    assert head['lo']['expression'] == [head['alpha']['expression']] == ['abs(@c)']
    assert head['lo']['rule'] == ['its entry on its pin at the first column']
    assert report['work']['steps'] < 10_000, report['work']['steps']


@pytest.mark.parametrize('source, want', [
    ('[i == j + 1] * (j + 1)', lambda n: n - 1),     # the weight at the last row's entry, (N − 1, N − 2): σ₁
    ('[j == i + 1]', lambda n: 1),
    ('[i == 2 * j + 1]', lambda n: 1),
    ('[i == N - 1 - j] * 7', lambda n: 7),
])
@pytest.mark.parametrize('n', [9, 2 ** 60])
def test_an_entry_along_a_pin_is_the_lower_bound_worked_by_hand(source, want, n):
    head, _ = lo_of(f'param N >= 1\n[| {source} | i, j : Range N |]\n', {'N': n})
    assert float(head['lo']['decimal'][0]) == pytest.approx(want(n), rel=DIGITS)


@pytest.mark.parametrize('source, n, want', [
    ('[i == j * j] * (j + 2)', 2, 3),           # (1, 1): j + 2 = 3, the corner, where no point of the pin is proved inside
    ('[i == (j xor 1)] * (j + 1)', 2, 2),       # (0, 1): 2
])
def test_the_corners_stay_beside_a_pins_positions(source, n, want):
    head, _ = lo_of(f'param N >= 1\n[| {source} | i, j : Range N |]\n', {'N': n})
    assert float(head['lo']['decimal'][0]) == pytest.approx(want, rel=DIGITS)


# A corner's comparison decided under a connective, or as an if's condition, decides the connective (or leaves its other
# operand, or the if its branch): a number in a bracket's place was a formula refused, and the entry with it (e.g.
# [not 0 = N − 1] / (0 − (N − 1)), or an and of two). The largest corner entry, by hand, for N ≥ 2: a bound the
# entries give (the head's lo may be a better one). Polylog: the work at N = 2^100 is within a few times N = 5's (a
# power of N would multiply it by 2^97).
@pytest.mark.parametrize('source, want', [
    ('[0 <= i - j and i - j <= 1] * (i + 1)', lambda n: n),         # (N − 1, N − 1): N
    ('[i - j <= 1 and 0 <= i - j] * (i + 1)', lambda n: n),         # the operands the other way
    ('[not i == j] * (i + 2 * j + 1)', lambda n: 2 * n - 1),        # (0, N − 1): 2N − 1
    ('[not i == j] / (i - j)', lambda n: 1 / (n - 1)),              # (0, N − 1) and (N − 1, 0): 1 / (N − 1)
    ('[i == j or i - j == 1] * (j + 1)', lambda n: n),              # (N − 1, N − 1): N; (N − 1, 0) undecided
    ('(if i == j then 0 else i + 2 * j + 1)', lambda n: 2 * n - 1),  # (0, N − 1): its else branch
])
def test_a_corners_bracket_under_a_connective_is_decided(source, want):
    steps = {}
    for n in (2, 5, 2 ** 100):
        head, report = lo_of(f'param N >= 1\n[| {source} | i, j : Range N |]\n', {'N': n})
        certificate = certificate_at(head, 0)  # the one size n
        bounds = [certificate['lo'], *certificate['lo']['also']]
        corners = [float(b['decimal']) for b in bounds if (b['rule'] or '').startswith('its entry at the')
                   and b['decimal'] != 'unknown']
        assert max(corners) == pytest.approx(want(n), rel=DIGITS), (n, bounds)
        assert float(head['lo']['decimal'][0]) >= want(n) * (1 - DIGITS)
        steps[n] = work_measure.work(report)
    assert steps[2 ** 100] < 4 * steps[5], steps


# Clearing the denominator keeps the original fractional pin's matrix and its bound.
# The typed IR accepts the resulting equality between integer coordinates.
HALF_PIN = """!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"WEIGHT">) : !m
    marble.return %0 : !m
  }
}
"""


@pytest.mark.parametrize('weight, sigma', [
    ('[2 * $i == 2 * $j + 1] * (10 * $j + 1)', lambda n: 0.0),
    ('[2 * $j + 1 == 2 * $i] * (10 * $j + 1)', lambda n: 0.0),
    ('[2 * $i == $j]', lambda n: 1.0),  # holds at (j/2, j) for j even: one entry a row and a column at most
])
@pytest.mark.parametrize('n', [2, 3, 5])
def test_a_pin_on_no_integer_bounds_nothing(weight, sigma, n):
    text, *_ = compiler.compile(HALF_PIN.replace('WEIGHT', weight), {'N': [str(n)]})
    lo = json.loads(text)['frontier'][0]['lo']['decimal'][0]
    assert lo == 'unknown' or float(lo) <= sigma(n) * (1 + DIGITS), (weight, n, lo)


@pytest.mark.parametrize('weight', ['[$i == $j + 1 / 2]', '[$j + 1 / 2 == $i]', '[$i == $j / 2]'])
def test_the_ir_refuses_a_fraction_where_a_position_is_meant(weight):
    with pytest.raises(compiler.CompilerError, match='the promotion rule'):
        compiler.verify(HALF_PIN.replace('WEIGHT', weight))


def test_the_front_end_refuses_a_fraction_where_a_position_is_meant():
    with pytest.raises(MarbleError):
        marble.check_source('param N >= 1\n[| [i == j + 1/2] * (10 * j + 1) | i, j : Range N |]\n')


# A corner comparison decided on the domain is its value inside the bracket tree: a != b is not (a == b), so a decided
# comparison under a connective must be a bracket's value, else the formula is refused and the corner lost (lo
# and the tight verdict with it). Decided by the decider on the difference, and a side compared with itself is 1 (the
# tuples' [(0, 0) == (0, 0)] of [a == b]), each connective by its operands. The entries by hand, at the corner the bound
# reads: lo is σ₁ here (the largest entry of a diagonal), and α / lo the tight verdict's constant.
CORNER_W = 'param n >= 1\ntype D = Range 3\ntype W = Qubits n * D\n'


@pytest.mark.catches('image-stray-read')
@pytest.mark.parametrize('source, n, lo, constant', [
    # (0, 0): 1 − [1 mod 2^(n + 1) ≤ 0]·[0 ≠ 2^(n − 1)] = 1 − 0·1 = 1; α = 2
    ('[a == b] * (1 - [(a.1 + 1) mod 2^(n + 1) <= a.1 * a.1] * [a.1 != 2^(n - 1)])', 1, 1, 2),
    ('[a == b] * (1 - [(a.1 + 1) mod 2^(n + 1) <= a.1 * a.1] * [a.1 != 2^(n - 1)])', 2, 1, 2),
    # (0, 0): [1 mod 4 ≠ 2] + 2·[0 < 1 mod 4] = 3 = α
    ('[a == b] * ([(a.1 + 1) mod 2^n != 2^(n - 1)] + 2 * [b.1 * b.1 < (b.1 + 1) mod 2^n])', 2, 3, 1),
    # (0, 0): [0 ≠ 0] = 0; the last: [2^n − 1 ≠ 0]·(1 − [3 − x < 3 − x]·[⋯]) = 1·(1 − 0) = 1 = α
    ('[a == b] * [a.1 + a.2 - a.2 != 0] * (1 - [3 - a.1 < 3 - a.1] * [2 * a.1 + 1 <= a.1 xor 1])', 1, 1, 1),
])
def test_a_decided_comparison_under_a_connective_keeps_its_corner(source, n, lo, constant):
    head, _ = lo_of(f'{CORNER_W}[| {source} | a, b : W |]\n', {'n': n})
    assert float(head['lo']['decimal'][0]) == pytest.approx(lo, rel=DIGITS)
    assert head['verdicts']['tight']['verdict'] == ['yes']
    assert float(head['verdicts']['tight']['constant'][0]) == pytest.approx(constant, rel=DIGITS)


# The last corner of [a == b]·(2 − [a < 2^(n − 1) and a < 5]): [2^n − 1 < 2^(n − 1)] is 0 for every n ≥ 1 (the
# decider on 2^(n − 1) − 1 ≥ 0), so the and is 0 whatever [2^n − 1 < 5], and the entry 2 = σ₁. Polylog: the work at
# 2^100 within a few times n = 5's.
def test_an_and_decided_by_one_operand_keeps_the_last_corner_at_every_size():
    steps = {}
    for n in (2, 5, 2 ** 100):
        head, report = lo_of('param n >= 1\n[| [a == b] * (2 - [a < 2^(n - 1) and a < 5]) | a, b : Qubits n |]\n',
                             {'n': n})
        assert float(head['lo']['decimal'][0]) == pytest.approx(2, rel=DIGITS), n
        assert head['verdicts']['tight']['verdict'] == ['yes']
        steps[n] = work_measure.work(report)
    assert steps[2 ** 100] < 4 * steps[5], steps


# At the last corner, [a == b] compares the tuple (2^n − 1, 2) with itself. The entry is
# [0 ≠ 2^n] = 1, giving every member a lower bound of 1 and a tightness factor of α/1.
@pytest.mark.parametrize('n', [1, 2])
def test_a_tuple_compared_with_itself_is_one_at_a_corner(n):
    prog = marble.check_source(f'{CORNER_W}table c : D -> Index = (1, -1, 0)\n'
                               '[| [a == b] * ([c[a.2] != (a.1 + 1) mod 2^(n + 1)] + 2 * [b.1 xor 1 < 0]) '
                               '| a, b : W |]\n')
    frontier = reached(prog, 'n', [n], {})
    assert any(float(m['alpha']['decimal'][0]) == 1 for m in frontier)
    for member in frontier:
        assert float(member['lo']['decimal'][0]) == pytest.approx(1, rel=DIGITS)
        assert ' == (' not in member['lo']['expression'][0], member['lo']['expression']
        tight = member['verdicts']['tight']
        assert tight['verdict'] == ['yes']
        alpha = float(member['alpha']['decimal'][0])
        assert float(tight['constant'][0]) == pytest.approx(alpha, rel=DIGITS)  # α / lo, with lo = 1
