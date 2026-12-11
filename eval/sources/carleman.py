"""Rows 1-4, 27-30 and 36-38, the Carleman matrices, against references written from their papers' equations:
Penuel et al. (arXiv:2406.06323v3; penuel.py), Bastida Zamora et al. (arXiv:2511.13072; zamora.py) and Ueno, Kanno and
Lee (2026; ueno.py). Each block of a Carleman program (S, f1, f2, f3) is compared alone, and D1Q3's whole matrix too."""
from fractions import Fraction as Fr

import numpy as np

import penuel as R
import ueno as U
import zamora as Z
from program import matrix

# D3Q27 in Penuel's Table 15 order (digits z, y, x; 0, 1, 2 -> +1, -1, 0), the programs' order too
VEL27 = R.d3q27_penuel_order()
TABLE15_W = {0: Fr(8, 27), 1: Fr(2, 27), 2: Fr(1, 54), 3: Fr(1, 216)}  # by |c|_1, Table 15 p. 77
W27 = [TABLE15_W[sum(abs(t) for t in c)] for c in VEL27]
WQ27 = [Fr(1, 4) ** sum(abs(t) for t in c) for c in VEL27]  # Eq. 136b / Fig. 24: w = diag(1/4, 1/4, 1)


def physical_blocks(vels, w, tau):
    return (R.to_float(R.f1_local(vels, w, tau)), R.to_float(R.f2_local(vels, w, tau)),
            R.to_float(R.f3_local(vels, w, tau)))


def quarter_blocks():
    """Penuel's block-encoded F1, F2, F3 (Sec. E.4): p. 62's F1 = W(1 + 3C) - I, Lemma E.12's matrix times W on the
    left (Fig. 24, in series), Prop. E.14's F3 = (all-ones row over the extra, first, index) (x) F2."""
    Q = 27
    F1q, F2q, F3q = np.zeros((Q, Q)), np.zeros((Q, Q * Q)), np.zeros((Q, Q ** 3))
    for i in range(Q):
        for j in range(Q):
            F1q[i, j] = float(WQ27[i] * (1 + 3 * R.dot(VEL27[i], VEL27[j])) - (1 if i == j else 0))
            for k in range(Q):
                F2q[i, j * Q + k] = float(WQ27[i] * (-R.kern(VEL27[i], VEL27[j], VEL27[k])))
        for j in range(Q):
            F3q[i, j * Q * Q:(j + 1) * Q * Q] = F2q[i, :]
    return F1q, F2q, F3q


def penuel(report):
    assert all(W27[i] == R.d3q27_weight(c) for i, c in enumerate(VEL27)) and sum(W27) == 1  # Eq. 135 = Table 15
    prog = 'lbm_d3q27_carleman.mb'
    for tau, row in ((Fr(3, 5), 1), (Fr(1), 2)):
        F1x, F2x, F3x = physical_blocks(VEL27, W27, tau)
        for n in (1, 2):
            report.compare(row, prog, f'S at n = {n} vs Eq. 74 (p. 48), periodic', matrix(prog, {'n': n}, {'tau': tau}, 'S'),
                           R.streaming(VEL27, 3, 2 ** n))
        for n in (0, 1):
            report.compare(row, prog, f'f1 at n = {n} vs Eq. 122 (p. 59)', matrix(prog, {'n': n}, {'tau': tau}, 'f1'),
                           R.full_f1(F1x, 8 ** n))
            report.compare(row, prog, f'f2 at n = {n} vs Eq. 123 (p. 59)', matrix(prog, {'n': n}, {'tau': tau}, 'f2'),
                           R.full_fr(F2x, 8 ** n, 2))
        report.compare(row, prog, 'f3 at n = 0 vs Eq. 124 (p. 59)', matrix(prog, {'n': 0}, {'tau': tau}, 'f3'),
                       R.full_fr(F3x, 1, 3))

    prog = 'lbm_d3q27_carleman_quarter.mb'
    F1q, F2q, F3q = quarter_blocks()
    for n in (1, 2):
        report.compare(3, prog, f'S at n = {n} vs Eq. 141 (p. 69)', matrix(prog, {'n': n}, {}, 'S'),
                       R.streaming(VEL27, 3, 2 ** n))
    for n in (0, 1, 2):
        report.compare(3, prog, f'f1 at n = {n} vs Eqs. 135-137 (p. 62), Thm E.5', matrix(prog, {'n': n}, {}, 'f1'),
                       R.full_f1(F1q, 8 ** n))
    for n in (0, 1):
        report.compare(3, prog, f'f2 at n = {n} vs Lemma E.12, Prop. E.13 (pp. 67-68)', matrix(prog, {'n': n}, {}, 'f2'),
                       R.full_fr(F2q, 8 ** n, 2))
    report.compare(3, prog, 'f3 at n = 0 vs Prop. E.14 (p. 68)', matrix(prog, {'n': 0}, {}, 'f3'), R.full_fr(F3q, 1, 3))
    # the program headers' statements relating the encoded blocks to the physical ones (rows 7, 9)
    F1p, F2p, F3p = physical_blocks(VEL27, W27, Fr(1))
    report.compare('7', prog, "Eq. 123's F2 at tau = 1 vs -8/9 x Prop. E.13's", F2p, -8 / 9 * F2q)
    report.compare('9', prog, "Eq. 124's F3 at tau = 1 vs 4/9 x Prop. E.14's", F3p, 4 / 9 * F3q)
    report.fact('5', prog, "Thm E.5's F1 is no multiple of Eq. 122's",
                np.linalg.matrix_rank(np.vstack([F1q.ravel(), F1p.ravel()])) == 2)

    prog = 'lbm_d1q3_carleman.mb'
    VEL3, W3, tau = [(1,), (-1,), (0,)], [Fr(1, 6), Fr(1, 6), Fr(2, 3)], Fr(3, 5)  # standard D1Q3, program order
    F1x, F2x, F3x = physical_blocks(VEL3, W3, tau)
    for n in (1, 2):
        L = 2 ** n
        S = R.streaming(VEL3, 1, L)
        F1, F2, F3 = R.full_f1(F1x, L), R.full_fr(F2x, L, 2), R.full_fr(F3x, L, 3)
        for name, ref, where in (('S', S, 'Eq. 74'), ('f1', F1, 'Eq. 122'), ('f2', F2, 'Eq. 123'), ('f3', F3, 'Eq. 124')):
            report.compare(4, prog, f'{name} at n = {n} vs {where}, D1Q3', matrix(prog, {'n': n}, {'tau': tau}, name), ref)
        A = R.carleman3(S + F1, F2, F3)  # Eq. 21 with Eqs. 22-24
        N = S.shape[0]
        D = N ** 3
        # Eq. 158's embedding: level 1 -> |0> e0 e0 phi1, level 2 -> |1> e0 phi2, level 3 -> |2> phi3
        E = np.zeros((3 * D, N + N ** 2 + N ** 3))
        for a in range(N):
            E[a, a] = 1
        for b in range(N ** 2):
            E[D + b, N + b] = 1
        for c in range(N ** 3):
            E[2 * D + c, N + N ** 2 + c] = 1
        ours = matrix(prog, {'n': n}, {'tau': tau})
        report.compare(4, prog, f'whole at n = {n} vs Eq. 21 in Eq. 158\'s embedding (pp. 19, 74)', ours, E @ A @ E.T)
        # a control: Eqs. 152-157 as printed do not keep Eq. 158's subspace (the paper's embedding is inconsistent)
        report.compare(4, prog, f'whole at n = {n} vs Eqs. 152-157 read literally (a control)', ours,
                       R.embedded_carleman3(S + F1, F2, F3), expect='different')


def penuel_alphas(report):
    """Sec. E.4's stated tuples are maxima of the encoded blocks (Def. E.2, p. 56), so the sub-normalizations of the
    un-normalized F1, F2, F3 are 257, 13312 and 106496 (the eval's reference alphas of rows 5, 7 and 9)."""
    V = VEL27
    dot = R.dot
    M = {(i, k, l): -3 * dot(V[i], V[k]) * dot(V[i], V[l]) + dot(V[k], V[l])
         for i in range(27) for k in range(27) for l in range(27)}
    maxC = max(abs(dot(a, b)) for a in V for b in V)
    maxCC = max(abs(dot(a, b) * dot(a, d)) for a in V for b in V for d in V)
    maxF2q = max(abs(WQ27[i] * v) for (i, k, l), v in M.items())
    maxF1q = max(abs(WQ27[i] * (1 + 3 * dot(V[i], V[j])) - (i == j)) for i in range(27) for j in range(27))
    lcu = Fr(1, 13) * Fr(1, 2 ** 10)
    prog = 'lbm_d3q27_carleman_quarter.mb'
    report.fact('7', prog, "Lemma E.8's C/64 has the stated maximum 3/64", Fr(maxC, 64) == Fr(3, 64))
    report.fact('7', prog, "Lemma E.9's block has the stated maximum 9/4096", Fr(maxCC, 4096) == Fr(9, 4096))
    report.fact('7', prog, "Lemma E.11's block has the stated maximum 3/1024", Fr(maxC, 1024) == Fr(3, 1024))
    report.fact('7', prog, "Eq. 139's LCU is M/13312 (Lemma E.12)",
                all(Fr(1, 13) * Fr(1, 2 ** 10) * dot(V[k], V[l])
                    - Fr(12, 13) * Fr(1, 2 ** 12) * dot(V[i], V[k]) * dot(V[i], V[l]) == lcu * v for (i, k, l), v in M.items()))
    report.fact('7', prog, "F2/13312 has Prop. E.13's stated maximum 3/13312", lcu * maxF2q == Fr(3, 13312))
    report.fact('9', prog, "F3/106496 has Prop. E.14's stated maximum 3/106496", lcu / 8 * maxF2q == Fr(3, 106496))
    report.fact('5', prog, "F1/257 has Thm E.5's stated maximum 1/257", Fr(1, 257) * maxF1q == Fr(1, 257))


def zamora(report):
    L, Qp = Z.L_mat(), Z.Q_tensor(half=False)
    quad2, cub2 = Z.feq_coefficients('2-rho')
    quad1, _ = Z.feq_coefficients('1')
    prog = 'lbm_carleman_second_order_d2q9.mb'
    # the paper's printed Q (Eq. 6) has no 1/2: Eq. 3 expanded with 1/rho ~ 2 - rho gives it, and its cubic -Q/2 is
    # the printed T; 1/rho -> 1 gives Q/2 and no cubic term
    report.fact('27-30', prog, 'Eq. 3 with 1/rho ~ 2 - rho gives the printed Q and T = -Q/2 (Eq. 6)',
                all(quad2[k] == Qp[k] for k in Qp) and all(cub2[(i, j, k, l)] == -Qp[(i, j, k)] / 2 for (i, j, k, l) in cub2))
    report.fact('27-30', prog, 'Eq. 3 with 1/rho -> 1 gives the printed Q (a control)',
                all(quad1[k] == Qp[k] for k in Qp), expect='different')
    report.fact('27-30', prog, 'Eq. 3\'s linear part is the printed L (Eq. 6)',
                all(L[i][j] == Z.W[i] * (1 + 3 * Z.dot(Z.VEL[i], Z.VEL[j])) for i in range(9) for j in range(9)))
    # the program's basis: x in Range 10 * Q, 9 x.1 + x.2; x.1 = 9 the first order at velocity x.2, else a pair
    prog_vel = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
    pi = [Z.VEL.index(v) for v in prog_vel]
    idx = lambda i, j, t: (i * 9 + j) * 2 + t  # noqa: E731  (Eq. 14's basis: c1, c2, tau)
    E = np.zeros((162, 90))
    for x1 in range(10):
        for x2 in range(9):
            E[idx(pi[x2], 0, 0) if x1 == 9 else idx(pi[x1], pi[x2], 1), 9 * x1 + x2] = 1
    for omega, row in ((Fr(1), 27), (Fr(3, 2), 28)):
        ours = matrix(prog, {}, {'omega': omega})
        printed = E.T @ np.array(Z.local_collision(omega, half=False), dtype=float) @ E
        halved = E.T @ np.array(Z.local_collision(omega, half=True), dtype=float) @ E
        report.compare(row, prog, f'omega = {omega} vs Eq. 14 with B = omega Q as printed (Eqs. 6, 9)', ours, printed)
        report.compare(row, prog, f'omega = {omega} vs Eq. 14 with Q halved (a control)', ours, halved, expect='different')
        lattice = 'lbm_carleman_second_order_d2q9_lattice.mb'
        for n in (1, 2):
            report.compare(row + 2, lattice, f'omega = {omega}, n = {n} vs I (x) Eq. 14 (Eq. 14 on every site)',
                           matrix(lattice, {'n': n}, {'omega': omega}), np.kron(np.eye(2 ** n), printed))


def ueno(report):
    prog = 'lbm_d2q9_carleman_time_marching.mb'
    prog_vel = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
    perm = [U.UV.index(v) for v in prog_vel]  # program velocity -> Table 1's position
    h = Fr(1, 2)
    for omega, row in ((Fr(1), 36), (Fr(5, 4), 37), (Fr(5, 3), 38)):
        for n, nt in ((1, 2), (1, 3), (2, 2)):
            Nx = Ny = 2 ** n
            F1, S = U.ueno_blocks(Nx, Ny, 1 / omega)
            d = F1.shape[0]
            P = np.zeros((d, d))  # the program's basis to Ueno's in one time block: n_x slowest, n_y, then q
            for nx in range(Nx):
                for ny in range(Ny):
                    for qp in range(9):
                        P[(nx * Ny + ny) * 9 + perm[qp], (nx * Ny + ny) * 9 + qp] = 1
            Pt = np.kron(np.eye(nt), P)
            ours = matrix(prog, {'n': n, 'nt': nt}, {'omega': omega, 'h': h})
            ref = U.ueno_L(F1, S, float(h), Nt=nt - 1, n_idle=0)
            report.compare(row, prog, f'omega = {omega}, (n, nt) = ({n}, {nt}) vs Eq. 2.33 without idling (pp. 13-15)',
                           ours, Pt.T @ ref @ Pt)
            Nt = nt - 1
            idle = Nt - 1  # the fewest idling rows the paper allows, W = 1: (2^W - 1) N_t - 1
            if idle >= 1:
                lead = U.ueno_L(F1, S, float(h), Nt=Nt, n_idle=idle)[:nt * d, :nt * d]
                report.compare(row, prog, f'omega = {omega}, (n, nt) = ({n}, {nt}) vs the leading blocks of Eq. 2.33 '
                               f'with {idle} idling rows', ours, Pt.T @ lead @ Pt)


def run(report):
    penuel(report)
    penuel_alphas(report)
    zamora(report)
    ueno(report)
