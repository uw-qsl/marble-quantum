"""Rows 39-53, the finite-element, finite-difference and Black-Scholes matrices, against references written from their
papers' equations: Suresh (arXiv:2609.17796v2; suresh.py), Hoelscher et al. (QST 11, 025029; holscher.py), Mahmud and
Herrman (arXiv:2607.11596; mahmud_herrman.py), Helle et al. (arXiv:2512.22163v3; helle.py), Kharazi et al. (Quantum 9,
1764) and Boutot and Dsouza (arXiv:2603.12405; laplacians.py), Sato et al. (arXiv:2511.14420; sato.py). The orders: a
program's x : Qubits n * Qubits n [* Range 2] is x1 N + x2 (first component slowest); Suresh's index is ix + N iy (+ N^2
d, the displacement component most significant), so ix = x1, iy = x2; Hoelscher's nodes and the 1D grids need none."""
from fractions import Fraction as F

import numpy as np

import helle
import holscher
import laplacians
import mahmud_herrman as mh
import sato
import suresh
from program import matrix

fl = lambda a: np.array(a, dtype=float)  # noqa: E731
NU = 0.3


def scalar_order(N):
    """P[paper index, our index] = 1, one unknown a node."""
    P = np.zeros((N * N, N * N))
    for x1 in range(N):
        for x2 in range(N):
            P[x1 + N * x2, x1 * N + x2] = 1
    return P


def elasticity_order(N):
    P = np.zeros((2 * N * N, 2 * N * N))
    for x1 in range(N):
        for x2 in range(N):
            for d in range(2):
                P[x1 + N * x2 + N * N * d, x1 * 2 * N + x2 * 2 + d] = 1
    return P


def translation(N, s, ndof):
    """The periodic translation of node (ix, iy) to (ix + s, iy + s), in the paper's order."""
    P = np.zeros((ndof * N * N, ndof * N * N))
    for ix in range(N):
        for iy in range(N):
            for d in range(ndof):
                P[(ix + s) % N + N * ((iy + s) % N) + N * N * d, ix + N * iy + N * N * d] = 1
    return P


def suresh_facts(report):
    """The reference against what Suresh prints: Eq. 35 is the element's quadrature, the assembly is Eq. 10 and Eq. 37,
    the inclusion is Eq. 30, and Table 6's ratios at m = 5 (p. 14) come out of these matrices."""
    report.fact('39', 'reference', "Eq. 35's element is the Q4 Poisson element by quadrature",
                np.abs(suresh.q4_poisson_element() - suresh.KE_POISSON).max() < 1e-12)
    for m in (2, 3, 4):
        N = 2 ** m
        ones = np.ones((N, N))
        report.fact('39', 'reference', f'the assembly is Eq. 10 at N = {N}',
                    np.abs(suresh.assemble(N, ones, suresh.KE_POISSON, 1) - suresh.poisson_homog(N)).max() < 1e-12)
        report.fact('40', 'reference', f'[N/4, 3N/4)^2 is Eq. 30 at N = {N}',
                    np.array_equal(suresh.chi_interval(N), suresh.chi_eq30(m)))
        report.fact('41', 'reference', f'the element assembly is Eqs. 14-17 at N = {N}',
                    np.abs(suresh.elasticity_two_phase(N, ones, NU) - suresh.elasticity_homog(N, 1.0, NU)).max() < 1e-12)
        Ee = suresh.moduli(suresh.chi_interval(N), 3.0, 1.0)
        report.fact('40', 'reference', f'the two-phase assembly is Eqs. 33-37 at N = {N}',
                    np.abs(suresh.assemble(N, Ee, suresh.KE_POISSON, 1) - suresh.poisson_two_phase_eqs(N, Ee)).max() < 1e-12)
    N = 32
    Ee = suresh.moduli(suresh.chi_interval(N), 3.0, 1.0)
    cells = {  # (matrix, the paper's alpha, Table 6's slack, gap and ratio)
        'scalar homogeneous': (suresh.poisson_homog(N), 16 / 3, (1.0000, 1.3333, 1.3333)),
        'scalar two-phase': (suresh.assemble(N, Ee, suresh.KE_POISSON, 1), 16, (1.0000, 1.3485, 1.3485)),
        'elasticity homogeneous': (suresh.elasticity_homog(N, 1.0, NU), (33 + NU) / (6 * (1 - NU ** 2)),
                                   (1.1935, 1.1625, 1.3875)),
        'elasticity two-phase': (suresh.elasticity_two_phase(N, Ee, NU),
                                 (0.5 * 4 * (33 + NU) + 2 * (18 + 2 * NU + 3 * abs(1 - 3 * NU))) / (6 * (1 - NU ** 2)),
                                 (1.2473, 1.1778, 1.4691)),
    }
    for name, (K, alpha, table) in cells.items():
        ninf, n2 = np.abs(K).sum(axis=1).max(), np.linalg.norm(K, 2)
        got = (round(alpha / ninf, 4), round(ninf / n2, 4), round(alpha / n2, 4))
        report.fact('39-42', 'reference', f"Table 6's {name} slack, gap and ratio {table} at m = 5", got == table)


def fem(report):
    for n in (1, 2, 3):
        N = 2 ** n
        Ps, Pe = scalar_order(N), elasticity_order(N)
        s = N // 4 if N >= 4 else 1
        prog = 'fem_q4_poisson_periodic.mb'
        report.compare(39, prog, f'n = {n} vs Eq. 10 (= Eqs. 35-38 at unit modulus)', Ps @ matrix(prog, {'n': n}) @ Ps.T,
                       suresh.poisson_homog(N))
        prog = 'fem_q4_poisson_periodic_inclusion.mb'
        ours = Ps @ matrix(prog, {'n': n}) @ Ps.T
        Kp = suresh.assemble(N, suresh.moduli(suresh.chi_interval(N), 3.0, 1.0), suresh.KE_POISSON, 1)
        T = translation(N, s, 1)
        report.compare(40, prog, f'n = {n}, translated by ({s}, {s}) vs Eqs. 35, 37-38 with the inclusion of Eq. 30',
                       T @ ours @ T.T, Kp)
        if N >= 4:  # at N = 2 the two inclusions are one element, the same
            report.compare(40, prog, f'n = {n}, not translated (a control)', ours, Kp, expect='different')
        prog = 'fem_q4_elasticity_periodic.mb'
        ours = Pe @ matrix(prog, {'n': n}) @ Pe.T
        Dg = np.diag([1.0] * N * N + [-1.0] * N * N)  # the sign of u_y flipped: y down
        report.compare(41, prog, f'n = {n} vs Eqs. 14-17 (p. 5), E = 1, nu = 3/10', ours, suresh.elasticity_homog(N, 1.0, NU))
        if N >= 4:  # on a 2 x 2 torus y down is a symmetry of the matrix
            report.compare(41, prog, f'n = {n} with y down (a control)', Dg @ ours @ Dg, suresh.elasticity_homog(N, 1.0, NU),
                           expect='different')
        prog = 'fem_q4_elasticity_periodic_inclusion.mb'
        ours = Pe @ matrix(prog, {'n': n}) @ Pe.T
        Kp = suresh.elasticity_two_phase(N, suresh.moduli(suresh.chi_interval(N), 3.0, 1.0), NU)
        T = translation(N, s, 2)
        report.compare(42, prog, f'n = {n}, translated by ({s}, {s}) vs Eqs. 41-42 with the inclusion of Eq. 30',
                       T @ ours @ T.T, Kp)
        report.compare(42, prog, f'n = {n}, translated, with y down (a control)', Dg @ T @ ours @ T.T @ Dg, Kp,
                       expect='different')

    kel = holscher.kel_A2()  # E = 1, nu = 3/10, exact
    report.fact('43', 'reference', "Hoelscher's element A2 is A9's at side 1 and at 0.37",
                all(np.abs(kel.astype(float) - holscher.kel_A9(l=l)).max() < 1e-12 for l in (1.0, 0.37)))
    report.fact('43', 'reference', "the supports' fixed degrees of freedom on 2 x 2 are Fig. 10's 1, 3, 5, 18",
                [i + 1 for i in holscher.fixed_dofs(2, 2)] == [1, 3, 5, 18])
    prog = 'fem_q4_elasticity_beam.mb'
    for m in (1, 2, 3):
        ours = matrix(prog, {'m': m})
        K, Kred, Kproj, fixed, free = holscher.mbb(m, m, kel)
        report.compare(43, prog, f'm = {m} vs Eqs. 4-7 with the fixed rows and columns zero (Eq. 30, Fig. 2)', ours,
                       Kproj.astype(float))
        report.compare(43, prog, f'm = {m} on the free degrees of freedom vs K with them removed (p. 4)',
                       ours[np.ix_(free, free)], Kred.astype(float))
        report.compare(43, prog, f'm = {m} vs K without the supports (a control)', ours, K.astype(float), expect='different')


def differences(report):
    a, b = F(4), F(1)
    for n in (1, 2, 3):
        N = 2 ** n
        prog = 'advection_diffusion_periodic.mb'
        ours = matrix(prog, {'n': n}, {'a': a, 'b': b})
        report.compare(44, prog, f'n = {n}, a = 4, b = 1 vs Eq. 49 (p. 20), unit spacing', ours, fl(mh.adv_diff_eq49(N, a, b)))
        if N >= 4:  # on two points the reflection is the same matrix
            report.compare(44, prog, f'n = {n} vs Remark VII.1 reflected (a control)', ours, fl(mh.adv_diff_reflected(N, a, b)),
                           expect='different')
        prog = 'advection_diffusion_periodic_unit_interval.mb'
        report.compare(45, prog, f'n = {n}, a = 4, b = 1 vs Eq. 49 with a/h, b/h^2, h = 1/2^n',
                       matrix(prog, {'n': n}, {'a': a, 'b': b}), fl(mh.adv_diff_eq49(N, a, b, F(1, N))))
        prog = 'second_derivative_order4_periodic.mb'
        ours = matrix(prog, {'n': n})
        eq27 = fl(mh.second_deriv_eq27(N))
        report.compare(51, prog, f'n = {n} vs 16/3 x Mahmud and Herrman\'s Eq. 27 (p. 16)', ours, 16 / 3 * eq27)
        report.compare(51, prog, f'n = {n} vs Eq. 27 unscaled (a control)', ours, eq27, expect='different')
        report.compare(51, prog, f'n = {n} vs Kharazi Eq. 44 with Eq. 9 at a = 2 (pp. 10, 18), h^2 multiplied through',
                       ours, fl(laplacians.circ_sym(N, laplacians.kharazi_r(2))))
    for a, b in ((F(1), F(0)), (F(0), F(1)), (F(-3, 7), F(5, 2))):  # the printed dependence on the consts
        for n in (2, 3):
            N = 2 ** n
            report.compare(44, 'advection_diffusion_periodic.mb', f'n = {n}, a = {a}, b = {b} vs Eq. 49',
                           matrix('advection_diffusion_periodic.mb', {'n': n}, {'a': a, 'b': b}),
                           fl(mh.adv_diff_eq49(N, a, b)))
            report.compare(45, 'advection_diffusion_periodic_unit_interval.mb', f'n = {n}, a = {a}, b = {b} vs Eq. 49',
                           matrix('advection_diffusion_periodic_unit_interval.mb', {'n': n}, {'a': a, 'b': b}),
                           fl(mh.adv_diff_eq49(N, a, b, F(1, N))))

    for row, prog, p, unit, ns in ((46, 'first_derivative_order4_periodic.mb', 2, False, (1, 2, 3)),
                                   (47, 'first_derivative_order6_periodic.mb', 3, False, (1, 2, 3)),
                                   (48, 'first_derivative_order4_unit_interval.mb', 2, True, (2, 3)),
                                   (49, 'first_derivative_order6_unit_interval.mb', 3, True, (2, 3))):
        for n in ns:
            N = 2 ** n
            dx = F(1, N) if unit else F(1)
            ours = matrix(prog, {'n': n})
            grid, ket = fl(helle.D2p_grid(N, p, dx)), fl(helle.D2p_ket(N, p, dx))
            report.compare(row, prog, f'n = {n} vs D_{2 * p} of Thm 3.1 with Eq. 3.1 (p. 5), dx = {dx}', ours, grid)
            report.compare(row, prog, f'n = {n}: their circuit\'s matrix (Eq. 4.1, Def. 4.1) vs the transpose', ket, grid.T)
            report.compare(row, prog, f'n = {n}: their circuit\'s matrix vs the negative', ket, -grid)
            if grid.any():  # at N = 2 the stencil cancels: the zero matrix, its own negative
                report.compare(row, prog, f'n = {n} vs their circuit\'s matrix (a control)', ours, ket, expect='different')

    for n in (1, 2):
        N = 2 ** n
        prog = 'laplacian_periodic_3d.mb'
        ours = matrix(prog, {'n': n})
        K = fl(laplacians.kron_sum([laplacians.lap1d(N)] * 3))
        report.compare(50, prog, f'n = {n} vs Kharazi Eq. 43 (p. 18) as a Kronecker sum (p. 20), h multiplied through',
                       ours, K)
        report.compare(50, prog, f'n = {n} vs Boutot and Dsouza Eq. 2 (p. 4) on the unit cube (a control)', ours,
                       fl(laplacians.kron_sum([laplacians.lap1d(N, F(1, N))] * 3)), expect='different')
        report.compare(50, prog, f'n = {n} vs the negative Laplacian (a control)', ours, -K, expect='different')
    for n in (1, 2, 3):
        N = 2 ** n
        prog = 'laplacian_periodic_unit_interval.mb'
        ours = matrix(prog, {'n': n})
        ref = fl(laplacians.lap1d(N, F(1, N)))
        report.compare(52, prog, f'n = {n} vs Kharazi Eqs. 5, 7 (p. 9), h = 1/N; Boutot and Dsouza\'s L_p (p. 4)', ours, ref)
        report.compare(52, prog, f'n = {n} vs Boutot and Dsouza Thm 1\'s encoded (h^2/4) L_p (a control)', ours,
                       ref / (4 * N * N), expect='different')


def black_scholes(report):
    """Sato et al. put Neumann on the right and print no closure for it: Dirichlet at both ends here, so the last row
    differs (the program's header says so) and every other row is Eq. 76's."""
    s, r = F(1, 5), F(1, 20)
    prog = 'black_scholes_log_price.mb'
    for N in (3, 5, 8):
        ours = matrix(prog, {'N': N}, {'sigma': s, 'r': r})
        h = F(1, N)
        bracket = fl(sato.generator(*sato.ops_dirichlet(N, h), s, r))
        report.compare(53, prog, f'N = {N} vs the bracket of Eq. 76 (p. 15), shifts truncated at both ends (Eqs. A1-A3)',
                       ours, bracket)
        report.compare(53, prog, f'N = {N} vs Eq. 77\'s A, the bracket\'s negative (a control)', ours, -bracket,
                       expect='different')
        for closure in ('reflect', 'copy'):
            M = fl(sato.generator(*sato.ops_dir_neu(N, h, closure), s, r))
            report.compare(53, prog, f'N = {N} vs Eq. 76 with Neumann on the right ({closure}; a control)', ours, M,
                           expect='different')
            report.compare(53, prog, f'N = {N}, every row but the last vs Eq. 76 with Neumann on the right ({closure})',
                           ours[:N - 1], M[:N - 1])


def run(report):
    suresh_facts(report)
    fem(report)
    differences(report)
    black_scholes(report)
