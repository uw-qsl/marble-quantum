"""Reference matrices for the collision operators (rows 5-26, 31-35): Kuklinski et al. (arXiv:2509.19667v1) and
Penuel et al. (arXiv:2406.06323v3) for D3Q27, Jennings et al. (PRX Quantum 7, 033060) for BGK, Xu et al. (PRE 111,
045305) for D2Q5, built from the papers' equations only (no .mb content used).

Conventions (all stated in the report):
  * Kronecker order: first tensor factor = most significant index.
  * Exact entries via fractions.Fraction; numpy float arrays for comparison.
"""
from fractions import Fraction as F
import itertools
import numpy as np

# ---------------------------------------------------------------- Kuklinski / Penuel D3Q27
# Kuklinski p.4 Eqs. 13-15 and Penuel p.61 Eq. 130: x = [1,-1,0]', o = [1,1,1]';
# c_x = o(x)o(x)x, c_y = o(x)x(x)o, c_z = x(x)o(x)o; padded x -> [1,-1,0,0], o -> [1,1,1,1].
XPAD = [1, -1, 0, 0]
WPAD = [F(1, 4), F(1, 4), F(1), F(1)]          # Kuklinski p.4 / Penuel Eq. 136b, Fig. 24


def d3q27_padded_index(az, ay, ax):
    return 16 * az + 4 * ay + ax


def d3q27_padded_velocities():
    """64 entries: (c, wK, on_lattice) in padded index order i = 16 az + 4 ay + ax."""
    out = []
    for az, ay, ax in itertools.product(range(4), repeat=3):
        c = (XPAD[ax], XPAD[ay], XPAD[az])
        wK = WPAD[ax] * WPAD[ay] * WPAD[az]
        out.append((c, wK, az < 3 and ay < 3 and ax < 3))
    return out


def d3q27_table15():
    """Penuel Table 15 (p.77): i = 9 dz + 3 dy + dx, digit 0 -> +1, 1 -> -1, 2 -> 0;
    weights 8/27, 2/27, 1/54, 1/216 by number of nonzero components."""
    vals = [1, -1, 0]
    true_w = {0: F(8, 27), 1: F(2, 27), 2: F(1, 54), 3: F(1, 216)}
    out = []
    for dz, dy, dx in itertools.product(range(3), repeat=3):
        c = (vals[dx], vals[dy], vals[dz])
        k = sum(1 for v in c if v)
        out.append((c, F(1, 4) ** k, true_w[k]))
    return out


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def to_np(M):
    return np.array([[float(v) for v in row] for row in M])


def kuklinski_F1_padded():
    """Kuklinski Eq. 12: F1 = P (W (1_6 + 3C) - I_6) P, 64 x 64."""
    V = d3q27_padded_velocities()
    n = len(V)
    M = [[F(0)] * n for _ in range(n)]
    for i, (ci, wi, pi) in enumerate(V):
        if not pi:
            continue
        for j, (cj, _, pj) in enumerate(V):
            if not pj:
                continue
            M[i][j] = wi * (1 + 3 * dot(ci, cj)) - (1 if i == j else 0)
    return M


def kuklinski_F1_27():
    """Kuklinski Eqs. 10-11 on the 27 lattice vectors, Table-15 order (= padded order restricted)."""
    V = d3q27_table15()
    return [[wi * (1 + 3 * dot(ci, cj)) - (1 if i == j else 0) for j, (cj, _, _) in enumerate(V)]
            for i, (ci, wi, _) in enumerate(V)]


def penuel_F1_physical_27(tau=F(1)):
    """Penuel Eq. 122 (= Eqs. 77-80): [F1x]_ij = (w_i(1 + 3 c_i.c_j) - delta_ij)/tau, true weights."""
    V = d3q27_table15()
    return [[(wt * (1 + 3 * dot(ci, cj)) - (1 if i == j else 0)) / tau for j, (cj, _, _) in enumerate(V)]
            for i, (ci, _, wt) in enumerate(V)]


def penuel_F2_bespoke_27():
    """Penuel Lemma E.12 + Prop E.13 (Fig. 24 W in series with Fig. 32 LCU, zero-padded):
    B2[i, Q k + l] = wK_i (-3 (c_i.c_k)(c_i.c_l) + (c_k.c_l)),  Q = 27, k major."""
    V = d3q27_table15()
    Q = len(V)
    M = [[F(0)] * (Q * Q) for _ in range(Q)]
    for i, (ci, wi, _) in enumerate(V):
        for k, (ck, _, _) in enumerate(V):
            for l, (cl, _, _) in enumerate(V):
                M[i][Q * k + l] = wi * (-3 * dot(ci, ck) * dot(ci, cl) + dot(ck, cl))
    return M


def penuel_F2_bespoke_padded():
    """Same, 64 x 4096 with Z-projection (non-lattice rows/cols zero), column = 64 k + l."""
    V = d3q27_padded_velocities()
    n = len(V)
    M = np.zeros((n, n * n))
    for i, (ci, wi, pi) in enumerate(V):
        if not pi:
            continue
        for k, (ck, _, pk) in enumerate(V):
            if not pk:
                continue
            for l, (cl, _, pl) in enumerate(V):
                if not pl:
                    continue
                M[i, n * k + l] = float(wi * (-3 * dot(ci, ck) * dot(ci, cl) + dot(ck, cl)))
    return M


def penuel_F2_physical_27(tau=F(1)):
    """Penuel Eq. 123 with L2 (Eq. 69): [F2x]_{i, Q j + k} = (3(c_i.c_j)(c_i.c_k) - c_j.c_k) 3 w_i / tau."""
    V = d3q27_table15()
    Q = len(V)
    M = [[F(0)] * (Q * Q) for _ in range(Q)]
    for i, (ci, _, wt) in enumerate(V):
        for j, (cj, _, _) in enumerate(V):
            for k, (ck, _, _) in enumerate(V):
                M[i][Q * j + k] = (3 * dot(ci, cj) * dot(ci, ck) - dot(cj, ck)) * 3 * wt / tau
    return M


def tile_j(M2, Q):
    """F3[i, Q^2 j + Q k + l] = F2[i, Q k + l] for every j (Penuel Eq. 124 and L3 Eq. 71: j major)."""
    A = np.asarray(M2)
    return np.concatenate([A] * Q, axis=1)


# ---------------------------------------------------------------- Jennings BGK (Eq. 53a/53b)
def d2q9_shells():
    """Jennings Table I (p.6) shells; order inside a shell is NOT fixed by the paper."""
    return [((0, 0), F(4, 9))] + [(e, F(1, 9)) for e in [(1, 0), (-1, 0), (0, 1), (0, -1)]] + \
           [(e, F(1, 36)) for e in [(1, 1), (-1, 1), (1, -1), (-1, -1)]]


def d3q27_jennings_weights(e):
    k = sum(1 for v in e if v)
    return {0: F(8, 27), 1: F(2, 27), 2: F(1, 54), 3: F(1, 216)}[k]


def d3q15_weight(e):
    """Standard D3Q15 (Qian, d'Humieres & Lallemand 1992; Krueger et al. Table 3.3): 2/9, 1/9, 1/72."""
    k = sum(1 for v in e if v)
    return {0: F(2, 9), 1: F(1, 9), 3: F(1, 72)}[k]


def d3q19_weight(e):
    """Standard D3Q19: 1/3, 1/18, 1/36."""
    k = sum(1 for v in e if v)
    return {0: F(1, 3), 1: F(1, 18), 2: F(1, 36)}[k]


def jennings_F1(vel, wts, omega):
    """Eq. 53a: (F1~)_{m,m1} = (1/tau)(w_m + 3 w_m E_{m,m1} - delta), E = e_m . e_m1 (Eq. 46), omega = 1/tau."""
    Q = len(vel)
    return [[omega * (wts[m] + 3 * wts[m] * dot(vel[m], vel[n]) - (1 if m == n else 0)) for n in range(Q)]
            for m in range(Q)]


def jennings_I_plus_F1(vel, wts, omega):
    M = jennings_F1(vel, wts, omega)
    return [[M[i][j] + (1 if i == j else 0) for j in range(len(M))] for i in range(len(M))]


def jennings_F2(vel, wts, omega):
    """Eq. 53b: (F2~)_{m, m1 m2} = (w_m/tau)(9/2 E_{m,m1} E_{m,m2} - 3/2 E_{m1,m2}); |m1 m2> -> Q m1 + m2."""
    Q = len(vel)
    M = [[F(0)] * (Q * Q) for _ in range(Q)]
    for m in range(Q):
        for a in range(Q):
            for b in range(Q):
                M[m][Q * a + b] = omega * wts[m] * (F(9, 2) * dot(vel[m], vel[a]) * dot(vel[m], vel[b])
                                                    - F(3, 2) * dot(vel[a], vel[b]))
    return M


def jennings_sigma_star(D, tau):
    """Eq. D51 (p.42): largest singular value of I + F1~."""
    t = float(tau)
    return np.sqrt(3 ** D + 2 ** (D + 1) * (t * t - t) + np.sqrt(9 ** D + 4 * 6 ** D * (t * t - t))) / (
        np.sqrt(2 ** (D + 1)) * t)


def jennings_alpha_F2(D, tau):
    """Eq. D58a (p.42)."""
    return 2 / (3 * float(tau)) * (3 / np.sqrt(2)) ** D * np.sqrt(D + 2)


# ---------------------------------------------------------------- Xu D2Q5 (Eqs. 4, 16, B10)
def xu_d2q5_order():
    """Order from Eq. 17 (p.3): S1 = R(x)I, S2 = L(x)I, S3 = I(x)R, S4 = I(x)L, R = +1 shift (Eq. 12),
    L = -1 shift (Eq. 13); 'two along x, two along y' -> 0 rest, 1 +x, 2 -x, 3 +y, 4 -y (inferred)."""
    return [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]


def xu_what(ux, uy, w0=F(1, 3), w1=F(1, 6), cs2=F(1, 3)):
    """w^_a = w_a (1 + e_a.u / c_s^2) (p.3 after Eq. 10). Weights and c_s^2 are NOT printed in the paper."""
    out = []
    for a, e in enumerate(xu_d2q5_order()):
        w = w0 if a == 0 else w1
        out.append(w * (1 + (e[0] * ux + e[1] * uy) / cs2))
    return out
