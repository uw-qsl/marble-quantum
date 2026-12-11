"""Rows 5-26 and 31-35, the collision operators, against references written from their papers' equations
(collision_refs.py): Kuklinski et al.'s F1 (rows 5, 6), Penuel et al.'s F2 and F3 (rows 7-10), Jennings et al.'s BGK
I + F1~ (rows 11-26) and F2~ (rows 31, 32), Xu et al.'s D2Q5 equilibrium (rows 33-35). The velocity orders: the program's
(its cx, cy, cz tables, copied here) mapped onto the paper's by matching velocity vectors, never by searching for a
matching matrix; the reference's weights come from the paper (or the standard table where it prints none), never from
the program. First, the references against counts and values the papers print, with no program involved."""
import itertools
from fractions import Fraction as F

import numpy as np

import collision_refs as ref
from program import matrix

Q = 27
# the programs' velocity tables, copied from the .mb files
PROG_VEL = {
    'd2q9': list(zip((0, 1, 0, -1, 0, 1, -1, -1, 1), (0, 0, 1, 0, -1, 1, 1, -1, -1))),
    'd3q15': list(zip((0, 1, 0, 0, -1, 0, 0, -1, -1, -1, -1, 1, 1, 1, 1),
                      (0, 0, 1, 0, 0, -1, 0, -1, -1, 1, 1, -1, -1, 1, 1),
                      (0, 0, 0, 1, 0, 0, -1, -1, 1, -1, 1, -1, 1, -1, 1))),
    'd3q19': list(zip((-1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1),
                      (-1, 0, 0, 0, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, 0, 0, 0, 1),
                      (0, -1, 0, 1, 0, -1, 0, 1, -1, 0, 1, -1, 0, 1, 0, -1, 0, 1, 0))),
    # a = (a.1, a.2, a.3) -> 9 a.1 + 3 a.2 + a.3, each component vel[digit], vel = (1, -1, 0)
    'd3q27': [tuple((1, -1, 0)[d] for d in digits) for digits in itertools.product(range(3), repeat=3)],
}
DIM = {'d2q9': 2, 'd3q15': 3, 'd3q19': 3, 'd3q27': 3}
ROWS = {'d2q9': (11, 12, 19, 20), 'd3q15': (13, 14, 21, 22), 'd3q19': (15, 16, 23, 24), 'd3q27': (17, 18, 25, 26)}
sigma1 = lambda m: np.linalg.svd(m, compute_uv=False)[0]  # noqa: E731


def references(report):
    """The references against what the papers print about them."""
    K = ref.kuklinski_F1_27()
    flat = [v for r in K for v in r]
    report.fact('5', 'reference', "Kuklinski's F1 has 722 nonzero entries and 14 distinct values, 0 among them (p. 4)",
                sum(1 for v in flat if v) == 722 and len(set(flat)) == 14)
    Kp = ref.to_np(ref.kuklinski_F1_padded())
    lat = [i for i, (_, _, p) in enumerate(ref.d3q27_padded_velocities()) if p]
    report.fact('5', 'reference', "Eq. 12's padded F1 is the 27 x 27 one embedded, zero off the lattice",
                np.array_equal(Kp[np.ix_(lat, lat)], ref.to_np(K)) and np.count_nonzero(Kp) == np.count_nonzero(K))
    report.fact('5', 'reference', "sigma1(F1)/257 is the 0.0225 of Thm E.5's proof",
                abs(sigma1(ref.to_np(K)) / 257 - 0.0225) < 5e-5)
    P1 = ref.penuel_F1_physical_27()
    flat = [v for r in P1 for v in r]
    report.fact('7', 'reference', "Penuel's physical F1 (Eq. 122, tau = 1) has 729 nonzero entries (p. 59)",
                sum(1 for v in flat if v) == 729)
    # p. 59's "only 15 unique nonzero elements" counts each shell's diagonal apart: Eq. 122a's -1 + w (1 + 3|c|^2) is
    # -19/27 for the rest (w = 8/27) and for the faces (w = 2/27, |c|^2 = 1) alike, so the values are 14 (rendered page)
    shells = {}
    for i, (c, _, _) in enumerate(ref.d3q27_table15()):
        shells.setdefault(sum(1 for v in c if v), set()).add(P1[i][i])
    off = {P1[i][j] for i in range(27) for j in range(27) if i != j}
    report.fact('7', 'reference', "p. 59's 15 unique nonzero elements are 4 shells' diagonals and 11 off-diagonal values, "
                'two diagonals equal (-19/27): 14 values', len(shells) + len(off) == 15 and len(set(flat)) == 14
                and shells[0] == shells[1] == {F(-19, 27)})
    P2 = ref.penuel_F2_physical_27()
    flat = [v for r in P2 for v in r]
    nnz = sum(1 for v in flat if v)
    report.fact('7', 'reference', "Penuel's physical F2 has 15,180 nonzero entries, 42 distinct (p. 60)",
                nnz == 15180 and len(set(v for v in flat if v)) == 42)
    report.fact('9', 'reference', "Penuel's physical F3 has 409,860 nonzero entries (p. 60)", 27 * nnz == 409860)
    vel, wts = [e for e, _ in ref.d2q9_shells()], [w for _, w in ref.d2q9_shells()]
    for tau in (F(1), F(2, 3), F(3, 4), F(2)):
        report.fact('11-12', 'reference', f'D2Q9 sigma1(I + F1~) is Eq. D51 at tau = {tau}',
                    abs(sigma1(ref.to_np(ref.jennings_I_plus_F1(vel, wts, 1 / tau))) - ref.jennings_sigma_star(2, tau)) < 1e-9)
    report.fact('31', 'reference', 'D2Q9 sigma1(F2~) is Eq. D58a at tau = 1',
                abs(sigma1(ref.to_np(ref.jennings_F2(vel, wts, F(1)))) - ref.jennings_alpha_F2(2, F(1))) < 1e-9)
    vel27 = list(itertools.product([0, 1, -1], repeat=3))
    w27 = [ref.d3q27_jennings_weights(e) for e in vel27]
    for tau in (F(1), F(2, 3)):
        report.fact('17-18', 'reference', f'D3Q27 sigma1(I + F1~) is Eq. D51 at tau = {tau}',
                    abs(sigma1(ref.to_np(ref.jennings_I_plus_F1(vel27, w27, 1 / tau))) - ref.jennings_sigma_star(3, tau)) < 1e-9)


def d3q27(report):
    K27 = ref.to_np(ref.kuklinski_F1_27())
    prog = 'lbm_d3q27_moment_collision.mb'
    ours5 = matrix(prog)
    report.compare(5, prog, 'vs Kuklinski Eqs. 10-11 (p. 4), 27 x 27', ours5, K27)
    lat = [i for i, (_, _, p) in enumerate(ref.d3q27_padded_velocities()) if p]
    emb = np.zeros((64, 64), dtype=complex)
    emb[np.ix_(lat, lat)] = ours5
    report.compare(5, prog, "embedded at Eq. 12's lattice indices vs P(W(1 + 3C) - I)P, 64 x 64", emb,
                   ref.to_np(ref.kuklinski_F1_padded()))
    prog = 'lbm_d3q27_moment_collision_lattice.mb'
    for n in (1, 2):
        report.compare(6, prog, f'n = {n} vs I (x) Kuklinski F1', matrix(prog, {'n': n}), np.kron(np.eye(2 ** n), K27))

    B2 = ref.to_np(ref.penuel_F2_bespoke_27())
    prog = 'lbm_d3q27_quadratic.mb'
    ours7 = matrix(prog)
    report.compare(7, prog, 'vs Lemma E.12 and Prop. E.13, W(-3 CC + C) (pp. 67-68), 27 x 729', ours7, B2)
    latc = [64 * k + l for k in lat for l in lat]
    emb = np.zeros((64, 4096), dtype=complex)
    emb[np.ix_(lat, latc)] = ours7
    report.compare(7, prog, "embedded vs Prop. E.13's zero-padded 64 x 4096", emb, ref.penuel_F2_bespoke_padded())
    for tau in (F(1), F(2, 3)):
        report.compare(7, prog, f'-8/(9 tau) x ours vs the physical Eq. 123 (p. 59) at tau = {tau}',
                       -float(F(8, 9) / tau) * ours7, ref.to_np(ref.penuel_F2_physical_27(tau)))
    report.compare(8, 'lbm_d3q27_quadratic_lattice.mb', 'n = 1 vs I (x) Prop. E.13\'s F2',
                   matrix('lbm_d3q27_quadratic_lattice.mb', {'n': 1}), np.kron(np.eye(2), B2))

    prog = 'lbm_d3q27_quadratic_tiled.mb'
    ours9 = matrix(prog)
    last = np.kron(B2, np.ones((1, Q)))   # F2 (x) a row of ones, the tiled index last (Prop. E.14's text)
    first = np.kron(np.ones((1, Q)), B2)  # the tiled index first (Eq. 124 with Eq. 71's column order)
    report.compare(9, prog, 'vs Prop. E.14, F2 (x) a row of ones, the row last (p. 68)', ours9, last)
    report.compare(9, prog, 'vs the row first (Eq. 71\'s order; a control)', ours9, first, expect='different')
    rotated = ours9[:, [729 * k + 27 * l + j for j in range(Q) for k in range(Q) for l in range(Q)]]
    report.compare(9, prog, "columns rotated (k, l, j) -> (j, k, l) vs the row first", rotated, first)
    for tau in (F(1), F(2, 3)):
        report.compare(9, prog, f'4/(9 tau) x ours rotated vs the physical Eq. 124 (p. 59) at tau = {tau}',
                       float(F(4, 9) / tau) * rotated,
                       -0.5 * np.kron(np.ones((1, Q)), ref.to_np(ref.penuel_F2_physical_27(tau))))
    report.compare(10, 'lbm_d3q27_quadratic_tiled_lattice.mb', 'n = 1 vs I (x) Prop. E.14\'s F3',
                   matrix('lbm_d3q27_quadratic_tiled_lattice.mb', {'n': 1}), np.kron(np.eye(2), last))


def reference_set(lat):
    """The paper's (or the standard) velocity set with its weights, shell by shell."""
    if lat == 'd2q9':
        return ref.d2q9_shells()
    if lat == 'd3q27':  # Jennings Table I's shells
        vel = sorted((e for e in itertools.product([1, -1, 0], repeat=3)), key=lambda e: sum(1 for v in e if v))
        return [(e, ref.d3q27_jennings_weights(e)) for e in vel]
    allv = sorted(itertools.product([0, 1, -1], repeat=3), key=lambda e: sum(1 for v in e if v))
    if lat == 'd3q15':
        return [(e, ref.d3q15_weight(e)) for e in allv if sum(1 for v in e if v) in (0, 1, 3)]
    return [(e, ref.d3q19_weight(e)) for e in allv if sum(1 for v in e if v) in (0, 1, 2)]


def permutation(prog_vel, ref_vel):
    """The program's velocity index -> the reference's, by the velocity vectors."""
    assert len(set(prog_vel)) == len(prog_vel) == len(ref_vel) and set(prog_vel) == set(ref_vel)
    return [ref_vel.index(v) for v in prog_vel]


def bgk(report):
    for lat in ('d2q9', 'd3q15', 'd3q19', 'd3q27'):
        rs = reference_set(lat)
        rv, rw = [e for e, _ in rs], [w for _, w in rs]
        perm = permutation(PROG_VEL[lat], rv)
        for k, omega in enumerate((F(1), F(3, 2))):
            F1 = ref.to_np(ref.jennings_F1(rv, rw, omega))[np.ix_(perm, perm)]
            IF1 = ref.to_np(ref.jennings_I_plus_F1(rv, rw, omega))[np.ix_(perm, perm)]
            prog = f'lbm_bgk_collision_{lat}.mb'
            ours = matrix(prog, {}, {'omega': omega})
            row = ROWS[lat][k]
            report.compare(row, prog, f'omega = {omega} vs I + F1~ (Eq. D49, p. 41; F1~ of Eq. 53a)', ours, IF1)
            report.compare(row, prog, f'omega = {omega} vs F1~ alone (Eq. 53a; a control)', ours, F1, expect='different')
            prog = f'lbm_bgk_collision_{lat}_lattice.mb'
            report.compare(ROWS[lat][2 + k], prog, f'omega = {omega}, n = 1 vs I (x) (I + F1~)',
                           matrix(prog, {'n': 1}, {'omega': omega}), np.kron(np.eye(2), IF1))

    rs = reference_set('d2q9')
    rv, rw = [e for e, _ in rs], [w for _, w in rs]
    perm = permutation(PROG_VEL['d2q9'], rv)
    colperm = [9 * perm[a] + perm[b] for a in range(9) for b in range(9)]
    F2 = ref.to_np(ref.jennings_F2(rv, rw, F(1)))[np.ix_(perm, colperm)]
    report.compare(31, 'lbm_quadratic_collision_d2q9.mb', 'vs Eq. 53b at tau = 1 (p. 12), 9 x 81',
                   matrix('lbm_quadratic_collision_d2q9.mb'), F2)
    report.compare(32, 'lbm_quadratic_collision_d2q9_lattice.mb', 'n = 1 vs I (x) F2~',
                   matrix('lbm_quadratic_collision_d2q9_lattice.mb', {'n': 1}), np.kron(np.eye(2), F2))


def d2q5(report):
    """Xu et al. print neither the D2Q5 weights nor c_s^2: the standard 1/3, 1/6 and 1/3."""
    xu_vel = ref.xu_d2q5_order()
    perm = [xu_vel.index(v) for v in zip((0, 1, 0, -1, 0), (0, 0, 1, 0, -1))]  # the program's cx, cy
    prog = 'lbm_advection_diffusion_equilibrium_d2q5.mb'
    lattice = 'lbm_advection_diffusion_equilibrium_d2q5_lattice.mb'
    for row, (ux, uy) in ((33, (F(0), F(0))), (34, (F(1, 10), F(-1, 5)))):
        h = np.array([[float(v)] for v in ref.xu_what(ux, uy)])
        ours = matrix(prog, {}, {'ux': ux, 'uy': uy})
        report.compare(row, prog, f'u = ({ux}, {uy}) vs w^ after Eq. 10 (p. 3), in the program\'s velocity order',
                       ours, h[perm])
        if (ux, uy) != (0, 0):  # at u = 0 the orders agree
            report.compare(row, prog, f'u = ({ux}, {uy}) vs w^ in Eq. 17\'s order, not relabelled (a control)', ours, h,
                           expect='different')
        o = matrix(lattice, {'n': 1}, {'ux': ux, 'uy': uy})
        report.compare(35, lattice, f'u = ({ux}, {uy}), n = 1 vs I (x) w^, site major', o, np.kron(np.eye(2), h[perm]))
        report.compare(35, lattice, f'u = ({ux}, {uy}), n = 1 vs w^ (x) I, velocity major (Eq. 16; a control)', o,
                       np.kron(h[perm], np.eye(2)), expect='different')


def run(report):
    references(report)
    d3q27(report)
    bgk(report)
    d2q5(report)
