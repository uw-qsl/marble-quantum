"""Rows 54-74, the Hamiltonians and the Markov generators, against references written from their papers' equations
(ssh.py, schwinger.py, pairing.py, spin.py, hubbard.py, syk.py, kinetic.py) or, where no paper defines the matrix,
from the model the program's header states (spin.py's textbook models, markov.py). The layouts: a program's qubit p is
bit p of its index (bit 0 lowest); a reference's is a Kronecker product with site 0 most significant, so most need a
bit reversal, derived from both definitions. Rows 63 and 66 the language refuses (their data tables grow with the
size): each is checked as a copy of the program whose table is a definition, its operator part verbatim."""
import re
from fractions import Fraction as F

import numpy as np

import hubbard
import kinetic
import markov
import pairing
import schwinger
import spin
import ssh
import syk
from program import PROGRAMS, matrix


def bit_reversal(n):
    """Our index j -> the Kronecker index: bit k of j is the factor at position n - 1 - k."""
    return np.array([sum(((j >> k) & 1) << (n - 1 - k) for k in range(n)) for j in range(2 ** n)])


def torus_order(L):
    """Our bit x L + y -> the Kronecker position x + L y."""
    n = L * L
    return np.array([sum(((j >> (x * L + y)) & 1) << (n - 1 - (x + L * y)) for x in range(L) for y in range(L))
                     for j in range(2 ** n)])


def lattice_models(report):
    prog = 'ssh_chain_periodic.mb'
    v, w = F(1), F(1, 2)
    for n in (1, 2, 3):
        N = 2 ** n
        ours = matrix(prog, {'n': n}, {'v': v, 'w': w})
        report.compare(54, prog, f'n = {n}, v = 1, w = 1/2 vs Lee and Kanno Eq. 6 (p. 5), k1/k2 = 1/2, divided by k2',
                       ours, ssh.paper_target(N, k1=w, k2=v) * v)
        if n >= 2:  # on two sites the two bonds coincide
            report.compare(54, prog, f'n = {n} with the weak bond inside the cell (a control)', ours,
                           ssh.paper_target(N, k1=v, k2=w) * w, expect='different')

    prog = 'schwinger_hopping_links.mb'
    x, lam = F(5, 2), 2
    for N in (2, 3, 4):
        ours = matrix(prog, {'N': N}, {'x': x})
        perm = np.array([sum(((a >> r) & 1) << (N - 1 - r) for r in range(N)) * 4 ** N
                         + sum(((e // 4 ** r) % 4) * 4 ** (N - 1 - r) for r in range(N))
                         for a in range(2 ** N) for e in range(4 ** N)])
        ref = schwinger.H_I(N, float(x), lam, periodic=True)
        report.compare(55, prog, f'N = {N}, x = 5/2 vs Kan et al. Eq. 63 (p. 18) on a ring of N links, 2 Lambda = 4',
                       ours, ref[np.ix_(perm, perm)])

    prog = 'pairing_levels.mb'
    report.fact(56, 'reference', "the reference's M_J = +1/2 block is Liu et al.'s Eq. 41", pairing.eq41_check() == 0)
    for m in (1, 2, 3):
        P = bit_reversal(2 * m)
        report.compare(56, prog, f'm = {m} vs Eqs. 39-40 (pp. 16-17), mode order reversed (p. 18)', matrix(prog, {'m': m}),
                       pairing.H_pair(m)[np.ix_(P, P)])


def spin_models(report):
    prog = 'tfim_ring.mb'
    for J, h in ((F(1), F(1)), (F(1), F(3, 4))):
        for n in (3, 4, 6):
            P = bit_reversal(n)
            report.compare(57, prog, f'n = {n}, J = {J}, h = {h} vs -J sum Z Z - h sum X on a ring', matrix(prog, {'n': n},
                           {'J': J, 'h': h}), spin.tfim(n, spin.ring_bonds(n), float(J), float(h))[np.ix_(P, P)])
    prog = 'tfim_torus.mb'
    for J, h in ((F(1), F(1)), (F(1), F('3.04438'))):
        for L in (2, 3):
            P = torus_order(L)
            ours = matrix(prog, {'L': L}, {'J': J, 'h': h})
            report.compare('58-59', prog, f'L = {L}, J = {J}, h = {h} vs the torus with a bond per site in +x and +y',
                           ours, spin.tfim(L * L, spin.torus_bonds(L, spin.NN), float(J), float(h))[np.ix_(P, P)])
            if L == 2:  # there each pair has two such bonds
                report.compare('58-59', prog, f'L = 2, h = {h} vs each pair once (a control)', ours,
                               spin.tfim(4, spin.torus_bonds(2, spin.NN, True), float(J), float(h))[np.ix_(P, P)],
                               expect='different')
    prog = 'j1j2_heisenberg_torus.mb'
    for J1, J2 in ((F(1), F(1, 2)), (F(1), F(3, 10)), (F(1), F(7, 10))):
        for L in (2, 3):
            P = torus_order(L)
            ours = matrix(prog, {'L': L}, {'J1': J1, 'J2': J2})
            report.compare('60-62', prog, f'L = {L}, J2 = {J2} vs J1 sum S.S + J2 sum S.S, bonds per site, S = sigma/2',
                           ours, spin.j1j2_torus(L, float(J1), float(J2))[np.ix_(P, P)])
            if L == 2:
                report.compare('60-62', prog, f'L = 2, J2 = {J2} vs each pair once (a control)', ours,
                               spin.j1j2_torus(L, float(J1), float(J2), dedupe=True)[np.ix_(P, P)], expect='different')
            else:
                report.compare('60-62', prog, f'L = 3, J2 = {J2} vs sigma.sigma for S.S (a control)', ours,
                               spin.j1j2_torus(L, float(J1), float(J2), spin_half=False)[np.ix_(P, P)],
                               expect='different')

    # row 63: the field table as a definition, the rest of the program verbatim
    prog = 'heisenberg_random_field.mb'
    src = (PROGRAMS / prog).read_text()
    table = re.search(r'table hz : Range n -> Value = \(([^)]*)\)', src)
    values = [v.strip() for v in table.group(1).split(',')]
    text = src.replace(table.group(0), 'def hz(p) = ' + ' + '.join(f'[p == {k}] * ({v})' for k, v in enumerate(values)))
    text = text.replace('hz[p]', 'hz(p)')
    hs = [float(v) for v in values]
    for n in (3, 4, 6):
        P = bit_reversal(n)
        ours = matrix(prog, {'n': n}, text=text)
        report.compare(63, prog, f'n = {n}, its table as a definition, vs Childs et al. Eq. 1 (p. 2) on a ring', ours,
                       spin.childs_heisenberg(n, hs)[np.ix_(P, P)])
        chain = spin.heis(n, [(i, i + 1) for i in range(n - 1)], 1.0, spin_half=False) + sum(
            hs[j] * spin.op_on(n, {j: spin.SZ}) for j in range(n))
        report.compare(63, prog, f'n = {n} vs the open chain (a control)', ours, chain[np.ix_(P, P)], expect='different')


def fermions(report):
    prog = 'hubbard_torus_majorana.mb'
    L = 2
    M = 2 * L * L
    P = bit_reversal(M)
    ours_order = lambda x, y, s: s * L * L + x * L + y  # noqa: E731  (the program's mode: spin first)
    for t, u in ((F(1), F(4)), (F(1), F(8))):
        ours = matrix(prog, {'L': L}, {'t': t, 'u': u})
        ref = hubbard.H_hubbard(L, float(t), float(u), mode_map=ours_order)
        report.compare('64-65', prog, f'L = 2, t = {t}, u = {u} vs Kan and Symons Eqs. 12-13 (p. 13), +t, in the '
                       f'program\'s Jordan-Wigner order', ours, ref[np.ix_(P, P)])
        report.compare('64-65', prog, f'L = 2, u = {u} vs -t (a control)', ours,
                       hubbard.H_hubbard(L, -float(t), float(u), mode_map=ours_order)[np.ix_(P, P)], expect='different')
    # their serpentine order (spin fastest) is the same fermionic Hamiltonian: a signed permutation maps one to the other
    labels = [(x, y, s) for s in range(2) for x in range(L) for y in range(L)]
    snake = hubbard.snake_index(L)
    pos_paper = {k: hubbard.mode_of(L, x, y, s, snake) for k, (x, y, s) in enumerate(labels)}
    pos_ours = {k: ours_order(x, y, s) for k, (x, y, s) in enumerate(labels)}
    V = np.zeros((2 ** M, 2 ** M))
    for occ in range(2 ** M):
        modes = [m for m in range(M) if (occ >> m) & 1]
        a, b = sorted(modes, key=pos_paper.get), sorted(modes, key=pos_ours.get)
        order = [b.index(m) for m in a]
        inversions = sum(1 for i in range(len(order)) for j in range(i + 1, len(order)) if order[i] > order[j])
        V[sum(1 << (M - 1 - pos_ours[m]) for m in modes), sum(1 << (M - 1 - pos_paper[m]) for m in modes)] = (-1) ** inversions
    report.compare('64-65', 'reference', 'their serpentine order, reordered as fermions, vs the program\'s order',
                   V @ hubbard.H_hubbard(L, 1.0, 4.0) @ V.T, hubbard.H_hubbard(L, 1.0, 4.0, mode_map=ours_order))

    # row 66: the couplings' table as a definition, the rest of the program verbatim
    prog = 'syk_q4.mb'
    src = (PROGRAMS / prog).read_text()
    table = re.search(r'table J : [^\n]*\n', src)
    J = lambda p, q, r, s: (p < q < r < s) * (p + 2 * q + 3 * r + 5 * s + 1)  # noqa: E731
    text = src.replace(table.group(0), 'def J(p, q, r, s) = [p < q and q < r and r < s] * (p + 2 * q + 3 * r + 5 * s + 1)\n')
    text = text.replace('J[p, q, r, s]', 'J(p, q, r, s)')
    for N in (4, 5, 6):
        ours = matrix(prog, {'N': N}, text=text)
        report.compare(66, prog, f'N = {N}, its table as a definition, vs Babbush et al. Eq. 1 with Eq. 18\'s Majoranas',
                       ours, syk.eq1(N, J, syk.majoranas_eq18(N)))
        report.compare(66, prog, f'N = {N} vs Eq. 1 with Y for X in Eq. 18 (a control)', ours,
                       syk.eq1(N, J, syk.majoranas_eq18(N, top=syk.Y)), expect='different')

    prog = 'kinetic_first_quantized.mb'
    ref = np.diag(np.array(kinetic.T_diag(2, eta=2, prefactor=kinetic.prefactor_for_side('2pi')), dtype=object))
    report.compare(67, prog, 'np = 2 vs Su et al. Eqs. 21-22 (p. 9), eta = 2, box side 2 pi', matrix(prog, {'np': 2}), ref)


def generators(report):
    """The Markov generators: no paper defines them; each against the model its header states, and a generator's
    shape: every column sums to 0 and every off-diagonal entry is a rate, at least 0."""
    def check(row, prog, params, consts, states, transitions, index):
        ours = matrix(prog, params, consts)
        report.compare(row, prog, f'{params} vs the model of its header', ours,
                       np.array(markov.generator(states, transitions, index), dtype=object))
        if np.isnan(ours).any():  # a written file not read here
            return
        # exact for the denotation; a written file's entries each within its reading's tolerance, a column's sum
        # within its entries' count of them
        each = getattr(ours, 'tolerance', 0.0)
        real = np.asarray(ours).real
        report.fact(row, prog, f'{params}: every column sums to 0, every off-diagonal at least 0',
                    np.abs(ours.imag).max() <= each and np.abs(real.sum(axis=0)).max() <= max(1e-12, len(real) * each)
                    and bool(np.all(real - np.diag(np.diag(real)) >= -each)))

    lam, mu = F(1), F(3, 2)
    for b in (1, 2, 4):
        st, tr = markov.mm1(2 ** b, lam, mu)
        check(68, 'queue_mm1.mb', {'b': b}, {'lam': lam, 'mu': mu}, st, tr, lambda s: s[0])
    lam, mu1, mu2 = F(1), F(6, 5), F(9, 10)
    for b in (1, 2, 3):
        K = 2 ** b
        st, tr = markov.tandem2(K, lam, mu1, mu2)
        check(69, 'queue_tandem2_blocking.mb', {'b': b}, {'lam': lam, 'mu1': mu1, 'mu2': mu2}, st, tr,
              lambda s, K=K: s[0] * K + s[1])
    c = dict(lam=F(1), r12=F(4, 5), r13=F(2, 5), r23=F(7, 10), r3=F(1, 2), r31=F(3, 10))
    for b in (1, 2):
        K = 2 ** b
        st, tr = markov.jackson3(K, **c)
        check(70, 'queue_jackson3.mb', {'b': b}, c, st, tr, lambda s, K=K: (s[0] * K + s[1]) * K + s[2])
    lam = F(4, 5)
    for b in (1, 2, 4):
        st, tr = markov.phase_queue(2 ** b, lam, (F(3), F(3), F(3)), (F(1), F(1), F(0)), 3)
        check(71, 'queue_erlang3.mb', {'b': b}, {'lam': lam}, st, tr, lambda s: s[0] * 3 + s[1])
        st, tr = markov.phase_queue(2 ** b, lam, (F(4), F(3, 2), F(7, 10)), (F(3, 5), F(3, 10), F(0)), 3)
        check(72, 'queue_coxian3.mb', {'b': b}, {'lam': lam}, st, tr, lambda s: s[0] * 3 + s[1])
    for L in (3, 4, 6):
        st, tr = markov.tasep_ring(L, F(1))
        check(73, 'tasep_ring.mb', {'L': L}, {'p': F(1)}, st, tr, lambda s: sum(v << k for k, v in enumerate(s)))
        st, tr = markov.sis_ring(L, F(1), F(7, 10))
        check(74, 'sis_ring.mb', {'L': L}, {'delta': F(1), 'lam': F(7, 10)}, st, tr,
              lambda s: sum(v << k for k, v in enumerate(s)))


def run(report):
    lattice_models(report)
    spin_models(report)
    fermions(report)
    generators(report)
