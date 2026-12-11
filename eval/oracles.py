"""Hand-written reference matrices for the evaluation corpus, built directly from each operator's definition with
numpy (kron products, generator loops, element assembly), independently of the programs' entry formulas.

Index convention, as the front end's: a product index is flattened row-major, the first component highest; bit p of
a register is the coefficient of 2^p; a matrix acts on columns (column j is the input state)."""
import functools
import itertools
from fractions import Fraction as Fr
import numpy as np

# ---------------------------------------------------------------- Pauli strings and Jordan-Wigner
I2 = np.eye(2); X2 = np.array([[0, 1], [1, 0]], dtype=complex); Z2 = np.diag([1.0, -1.0]).astype(complex)
Y2 = np.array([[0, -1j], [1j, 0]])

def on_bits(nq, ops):
    """kron over qubits nq-1 .. 0 (bit 0 is the least significant), ops a dict bit -> 2 x 2 matrix"""
    out = np.array([[1.0 + 0j]])
    for p in reversed(range(nq)):
        out = np.kron(out, ops.get(p, I2))
    return out

def majorana(nq, p, kind):
    ops = {q: Z2 for q in range(p)}
    ops[p] = X2 if kind == 0 else Y2
    return on_bits(nq, ops)

def annihilator(nq, p):
    """Jordan-Wigner c_p: sign (-1)^(occupied modes below p), empties mode p"""
    ops = {q: Z2 for q in range(p)}
    ops[p] = np.array([[0, 1], [0, 0]], dtype=complex)   # |0><1| on mode p
    return on_bits(nq, ops)

# ---------------------------------------------------------------- lattice Boltzmann
def lattice(name):
    if name == 'd2q9':
        c = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
        w = [Fr(4, 9)] + [Fr(1, 9)] * 4 + [Fr(1, 36)] * 4
    elif name == 'd2q5':
        c = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)]; w = [Fr(1, 3)] + [Fr(1, 6)] * 4
    elif name == 'd3q15':
        c = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1)] + \
            list(itertools.product([-1, 1], repeat=3))
        w = [Fr(2, 9)] + [Fr(1, 9)] * 6 + [Fr(1, 72)] * 8
    elif name == 'd3q19':
        c = [v for v in itertools.product([-1, 0, 1], repeat=3) if sum(map(abs, v)) <= 2]
        w = [{0: Fr(1, 3), 1: Fr(1, 18), 2: Fr(1, 36)}[sum(map(abs, v))] for v in c]
    elif name == 'd3q27_digits':          # digit d -> component (1, -1, 0)[d], standard weights
        comp = (1, -1, 0); w1 = (Fr(1, 6), Fr(1, 6), Fr(2, 3))
        c = [tuple(comp[d] for d in ds) for ds in itertools.product(range(3), repeat=3)]
        w = [w1[a] * w1[b] * w1[d] for a, b, d in itertools.product(range(3), repeat=3)]
    elif name == 'd3q27_quarter':         # digit weights (1/4, 1/4, 1)
        comp = (1, -1, 0); w1 = (Fr(1, 4), Fr(1, 4), Fr(1))
        c = [tuple(comp[d] for d in ds) for ds in itertools.product(range(3), repeat=3)]
        w = [w1[a] * w1[b] * w1[d] for a, b, d in itertools.product(range(3), repeat=3)]
    c = np.array(c, dtype=float); w = np.array([float(x) for x in w])
    return c, w

def bgk(name, omega):
    c, w = lattice(name); q = len(w)
    return (1 - omega) * np.eye(q) + omega * np.diag(w) @ (np.ones((q, q)) + 3 * c @ c.T)

def quadratic(name, s, t):
    """F[a, (b, c)] = w(a) (s G_ab G_ac + t G_bc), G = c c^T"""
    c, w = lattice(name); G = c @ c.T; q = len(w)
    return np.array([w[a] * (s * np.kron(G[a], G[a]) + t * G.reshape(-1)) for a in range(q)])

def moment_collision():
    c, w = lattice('d3q27_quarter'); q = len(w)
    return np.diag(w) @ (np.ones((q, q)) + 3 * c @ c.T) - np.eye(q)

def carleman_second_order(omega):
    # B = omega Q, Q without a 1/2 (the published Eqs. 6, 9: the equilibrium's 1/rho expanded as 2 - rho)
    A = bgk('d2q9', omega); B = omega * quadratic('d2q9', 9.0, -3.0)
    R = np.block([[A, B], [np.zeros((81, 9)), np.kron(A, A)]])      # first order block first, then the pairs
    # the program's layout: x = (x1, x2), x1 = 9 the first-order block; index x1 * 9 + x2
    perm = [81 + k for k in range(9)]
    order = list(range(9, 90)) + list(range(9))    # program index p -> R index
    P = np.zeros((90, 90))
    for p, r in enumerate(order):
        P[p, r] = 1
    return P @ R @ P.T

def equilibrium_d2q5(ux, uy):
    c, w = lattice('d2q5')
    return (w * (1 + 3 * (c[:, 0] * ux + c[:, 1] * uy))).reshape(-1, 1)

def carleman_time_marching(n, nt, omega, h):
    N = 2 ** n; c, w = lattice('d2q9'); q = 9
    C = np.kron(np.eye(N * N), bgk('d2q9', omega))
    S = np.zeros((N * N * q, N * N * q))
    for x, y, k in itertools.product(range(N), range(N), range(q)):
        x2 = int((x + c[k, 0]) % N); y2 = int((y + c[k, 1]) % N)
        S[(x2 * N + y2) * q + k, (x * N + y) * q + k] = 1
    At = (1 - h) * np.eye(N * N * q) + h * S @ C
    Sub = np.eye(nt, k=-1)
    return np.eye(nt * N * N * q) - np.kron(Sub, At)

# ---------------------------------------------------------------- finite elements
Q1 = np.array([[2/3, -1/6, -1/6, -1/3], [-1/6, 2/3, -1/3, -1/6], [-1/6, -1/3, 2/3, -1/6], [-1/3, -1/6, -1/6, 2/3]])
Q1_CORNERS = [(0, 0), (1, 0), (0, 1), (1, 1)]

def q4_plane_stress(nu=0.3):
    k = np.array([1/2 - nu/6, 1/8 + nu/8, -1/4 - nu/12, -1/8 + 3*nu/8, -1/4 + nu/12, -1/8 - nu/8, nu/6, 1/8 - 3*nu/8])
    P = [[0, 1, 2, 3, 4, 5, 6, 7], [1, 0, 7, 6, 5, 4, 3, 2], [2, 7, 0, 5, 6, 3, 4, 1], [3, 6, 5, 0, 7, 2, 1, 4],
         [4, 5, 6, 7, 0, 1, 2, 3], [5, 4, 3, 2, 1, 0, 7, 6], [6, 3, 4, 1, 2, 7, 0, 5], [7, 2, 1, 4, 3, 6, 5, 0]]
    return 1 / (1 - nu ** 2) * np.array([[k[P[i][j]] for j in range(8)] for i in range(8)])
KE = q4_plane_stress()
KE_CORNERS = [(0, 0), (1, 0), (1, 1), (0, 1)]    # counter-clockwise from (0, 0), y up (Suresh, Fig. 2)

def assemble_periodic(m, K, corners, nc, modulus=lambda ex, ey: 1.0):
    N = m * m * nc; A = np.zeros((N, N))
    for ex in range(m):
        for ey in range(m):
            dof = [(((ex + cx) % m) * m + (ey + cy) % m) * nc + a for (cx, cy) in corners for a in range(nc)]
            A[np.ix_(dof, dof)] += modulus(ex, ey) * K
    return A

def inclusion(m):
    return lambda ex, ey: 3.0 if (ex < m // 2 and ey < m // 2) else 1.0

def beam(m):
    """the half-beam benchmark's stiffness on an m x m mesh, fixed dofs as zero rows and columns; dof (x, y, a) at
    index (x (m + 1) + y) 2 + a, y increasing downward"""
    nn = (m + 1) * (m + 1); A = np.zeros((2 * nn, 2 * nn))
    for ex in range(m):
        for ey in range(m):
            n1 = (m + 1) * ex + ey; n2 = (m + 1) * (ex + 1) + ey
            ed = [2*n1+2, 2*n1+3, 2*n2+2, 2*n2+3, 2*n2, 2*n2+1, 2*n1, 2*n1+1]
            A[np.ix_(ed, ed)] += KE
    fixed = set(range(0, 2 * (m + 1), 2)) | {2 * nn - 1}
    for d in fixed:
        A[d, :] = 0; A[:, d] = 0
    return A

# ---------------------------------------------------------------- stencils
def periodic_stencil(N, coeffs):
    """(A f)(x) = sum_d coeffs[d] f(x + d), periodic; overlapping offsets add"""
    A = np.zeros((N, N))
    for x in range(N):
        for d, v in coeffs.items():
            A[x, (x + d) % N] += v
    return A

def truncated_stencil(N, coeffs):
    A = np.zeros((N, N))
    for x in range(N):
        for d, v in coeffs.items():
            if 0 <= x + d < N:
                A[x, x + d] += v
    return A

def laplacian_3d(N):
    L1 = periodic_stencil(N, {-1: 1, 1: 1}); I = np.eye(N)
    return -6 * np.eye(N ** 3) + np.kron(np.kron(L1, I), I) + np.kron(np.kron(I, L1), I) + np.kron(np.kron(I, I), L1)

def ssh(n, v, w):
    N = 2 ** n; A = np.zeros((N, N))
    for k in range(0, N, 2):                       # cell (2k', 2k' + 1)
        A[k, k + 1] += v; A[k + 1, k] += v
    for k in range(1, N, 2):                       # between cells: (k, k + 1 mod N)
        A[k, (k + 1) % N] += w; A[(k + 1) % N, k] += w
    return A

# ---------------------------------------------------------------- many-body
def schwinger_hopping(N, x):
    """basis (fermion bits, link digits), index f * 4^N + e; bit r of f is site r, digit r of e is link r, which joins
    sites r and r + 1 mod N (a ring, the matrix of the published Eq. 63: the closing link's hop carries no Jordan-Wigner
    string)"""
    nl = N; D = 2 ** N * 4 ** nl; H = np.zeros((D, D))
    for f in range(2 ** N):
        b = [(f >> r) & 1 for r in range(N)]
        for e in range(4 ** nl):
            lk = [(e // 4 ** r) % 4 for r in range(nl)]
            for r in range(nl):
                s = (r + 1) % N
                if b[r] == 0 and b[s] == 1:             # c_r' c_(r+1): adjacent modes, no string left over
                    b2 = b[:]; b2[r] = 1; b2[s] = 0
                    l2 = lk[:]; l2[r] = (l2[r] + 1) % 4
                    f2 = sum(v << k for k, v in enumerate(b2)); e2 = sum(v * 4 ** k for k, v in enumerate(l2))
                    H[f2 * 4 ** nl + e2, f * 4 ** nl + e] += x
    return H + H.T

def pairing(m):
    nq = 2 * m; c = [annihilator(nq, p) for p in range(nq)]
    P = [c[2 * l + 1] @ c[2 * l] for l in range(m)]
    return sum(P[k].conj().T @ P[l] for k in range(m) for l in range(m))

def tfim_ring(n, J, h):
    H = 0
    for k in range(n):
        H = H - J * on_bits(n, {k: Z2, (k + 1) % n: Z2} if (k + 1) % n != k else {k: I2}) - h * on_bits(n, {k: X2})
    return H

def zz(nq, p, q):
    return on_bits(nq, {p: Z2, q: Z2}) if p != q else np.eye(2 ** nq)

def tfim_torus(L, J, h):
    nq = L * L; s = lambda x, y: x * L + y; H = 0
    for x in range(L):
        for y in range(L):
            H = H - J * (zz(nq, s(x, y), s((x + 1) % L, y)) + zz(nq, s(x, y), s(x, (y + 1) % L))) - h * on_bits(nq, {s(x, y): X2})
    return H

def ss(nq, p, q):
    if p == q:
        return 0.75 * np.eye(2 ** nq)
    return 0.25 * sum(on_bits(nq, {p: P_, q: P_}) for P_ in (X2, Y2, Z2))

def j1j2_torus(L, J1, J2):
    nq = L * L; s = lambda x, y: x * L + y; H = 0
    for x in range(L):
        for y in range(L):
            H = H + J1 * (ss(nq, s(x, y), s((x + 1) % L, y)) + ss(nq, s(x, y), s(x, (y + 1) % L)))
            H = H + J2 * (ss(nq, s(x, y), s((x + 1) % L, (y + 1) % L)) + ss(nq, s((x + 1) % L, y), s(x, (y + 1) % L)))
    return H

def hubbard_majorana(L, t, u):
    nq = 2 * L * L; mode = lambda s, x, y: s * L * L + x * L + y; H = 0
    g = {(p, k): majorana(nq, p, k) for p in range(nq) for k in (0, 1)}
    for s in range(2):
        for x in range(L):
            for y in range(L):
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    p = mode(s, x, y); q = mode(s, (x + dx) % L, (y + dy) % L)
                    H = H + (t / 2 * 1j) * g[(p, 0)] @ g[(q, 1)]
    for x in range(L):
        for y in range(L):
            H = H + (u / 4) * zz(nq, mode(0, x, y), mode(1, x, y))
    return H

def hubbard_column(L, t, u, c):
    """Column c of hubbard_majorana(L, t, u) as {row: entry}, for sizes where the dense matrix is too large. Same
    conventions: bit p of the basis index is qubit p; gamma0(p) is Z on bits below p and X on p; gamma1(p) the same
    with Y. Works on basis states, so it shares no code with the dense build."""
    out = {}
    mode = lambda s, x, y: s * L * L + x * L + y
    below = lambda v, p: bin(v & ((1 << p) - 1)).count('1') & 1      # parity of the bits below p
    for s in range(2):
        for x in range(L):
            for y in range(L):
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    p, q = mode(s, x, y), mode(s, (x + dx) % L, (y + dy) % L)
                    ph = 1j * (-1) ** (((c >> q) & 1) + below(c, q))           # gamma1(q): Y|b> = i (-1)^b |1 - b>
                    c1 = c ^ (1 << q)
                    ph *= (-1) ** below(c1, p)                                  # gamma0(p): X on p, Z below p
                    r = c1 ^ (1 << p)
                    out[r] = out.get(r, 0) + (t / 2 * 1j) * ph
    for x in range(L):
        for y in range(L):
            a, b = mode(0, x, y), mode(1, x, y)
            out[c] = out.get(c, 0) + (u / 4) * (-1) ** (((c >> a) & 1) + ((c >> b) & 1))
    return {r: v for r, v in out.items() if v != 0}

def kinetic(np_):
    nq = 6 * np_; d = np.zeros(2 ** nq)
    for j in range(2 ** nq):
        tot = 0
        for k in range(6):
            comp = (j >> (np_ * k)) & ((1 << np_) - 1)
            mag = comp & ((1 << (np_ - 1)) - 1)          # the top bit is the sign
            tot += mag * mag
        d[j] = 0.5 * tot
    return np.diag(d)

# ---------------------------------------------------------------- queues and particle systems
def generator(K, N, chans):
    """chans: (rate, move, predicates); predicates (k, 'gt0' | 'ltmax'); Q[y, x] = rate of x -> y, columns sum to 0"""
    shape = (N,) * K; S = N ** K; Q = np.zeros((S, S))
    for idx in range(S):
        x = np.array(np.unravel_index(idx, shape))
        for rate, nu, preds in chans:
            if all((x[i] > 0) if t == 'gt0' else (x[i] < N - 1) for i, t in preds):
                y = np.ravel_multi_index(tuple(x + np.array(nu)), shape)
                Q[y, idx] += rate; Q[idx, idx] -= rate
    return Q

def phase_queue(N, lam, rates, cont):
    P = len(rates); S = N * P; Q = np.zeros((S, S)); idx = lambda n, p: n * P + p
    for n in range(N):
        for p in range(P):
            x = idx(n, p)
            if n < N - 1:
                Q[idx(n + 1, p), x] += lam; Q[x, x] -= lam
            if n > 0:
                r = rates[p]
                if p < P - 1 and cont[p] > 0:
                    Q[idx(n, p + 1), x] += r * cont[p]; Q[x, x] -= r * cont[p]
                if cont[p] < 1:
                    Q[idx(n - 1, 0), x] += r * (1 - cont[p]); Q[x, x] -= r * (1 - cont[p])
    return Q

def flips(L, chans):
    """chans: (mask, rate function of the state); Q[x xor mask, x] += rate"""
    S = 2 ** L; Q = np.zeros((S, S))
    for x in range(S):
        for mask, rf in chans:
            a = rf(x)
            if a:
                Q[x ^ mask, x] += a; Q[x, x] -= a
    return Q

def bit(x, i, L):
    return (x >> (i % L)) & 1

def tasep(L, p):
    return flips(L, [((1 << i) | (1 << ((i + 1) % L)),
                      (lambda x, i=i: p if bit(x, i, L) == 1 and bit(x, i + 1, L) == 0 else 0.0)) for i in range(L)])

def sis(L, delta, lam):
    ch = []
    for i in range(L):
        ch.append((1 << i, lambda x, i=i: delta if bit(x, i, L) == 1 else 0.0))
        ch.append((1 << i, lambda x, i=i: lam if bit(x, i, L) == 0 and bit(x, i - 1, L) == 1 else 0.0))
        ch.append((1 << i, lambda x, i=i: lam if bit(x, i, L) == 0 and bit(x, i + 1, L) == 1 else 0.0))
    return flips(L, ch)

# ---------------------------------------------------------------- the third-order Carleman matrix of the LBM (run R00)
def carleman_lattice(name):
    """Velocities with the x component fastest (index i = dx + 3 dy + 9 dz, digit d -> component (1, -1, 0)[d])."""
    comp = (1, -1, 0)
    if name == 'd1q3':
        return np.array([[1.0], [-1.0], [0.0]]), np.array([1 / 6, 1 / 6, 2 / 3])
    w1 = {'d3q27': (1 / 6, 1 / 6, 2 / 3), 'd3q27_quarter': (1 / 4, 1 / 4, 1.0)}[name]
    c = np.array([(comp[i % 3], comp[(i // 3) % 3], comp[i // 9]) for i in range(27)], dtype=float)
    w = np.array([w1[i % 3] * w1[(i // 3) % 3] * w1[i // 9] for i in range(27)])
    return c, w

def carleman_site_blocks(name, tau=1.0):
    """The per-site collision blocks: F1 (q x q), F2 (q x q^2, column j*q + k), F3 (q x q^3, column (j*q + k)*q + l)."""
    c, w = carleman_lattice(name); q = len(w); G = c @ c.T; flat = G.reshape(-1)
    if name.endswith('quarter'):
        F1 = np.diag(w) @ (1 + 3 * G) - np.eye(q)
        F2 = np.array([w[i] * (-3 * np.kron(G[i], G[i]) + flat) for i in range(q)])
        F3 = np.kron(np.ones((1, q)), F2)
    else:
        F1 = (np.diag(w) @ (1 + 3 * G) - np.eye(q)) / tau
        F2 = np.array([3 * w[i] / tau * (3 * np.kron(G[i], G[i]) - flat) for i in range(q)])
        F3 = -0.5 * np.kron(np.ones((1, q)), F2)
    return F1, F2, F3

def carleman_grid_blocks(name, n, tau=1.0):
    """S, F1, F2, F3 on the periodic grid of 2^n sites per axis; a state index is site * q + velocity, the site's
    coordinates (z, y, x) with z slowest. Returns scipy-free COO triples for F2 and F3, dense S and F1."""
    c, w = carleman_lattice(name); q = len(w); dim = c.shape[1]; Ns = 2 ** n; sites = Ns ** dim; N = sites * q
    F1x, F2x, F3x = carleman_site_blocks(name, tau)
    coords = list(itertools.product(range(Ns), repeat=dim))          # (z, y, x) for dim 3, (x,) for dim 1
    index = {s: k for k, s in enumerate(coords)}
    Sin = np.zeros((N, N))
    for k, s in enumerate(coords):
        for i in range(q):
            v = c[i][::-1]                                            # (cz, cy, cx) to match (z, y, x)
            t = tuple(int((s[a] + v[a]) % Ns) for a in range(dim))
            Sin[index[t] * q + i, k * q + i] = 1
    S = Sin - np.eye(N)
    F1 = np.kron(np.eye(sites), F1x)
    r2, c2 = np.nonzero(F2x); v2 = F2x[r2, c2]
    r3, c3 = np.nonzero(F3x); v3 = F3x[r3, c3]
    def lift2(s):
        j, k = c2 // q, c2 % q
        return s * q + r2, (s * q + j) * N + (s * q + k), v2
    def lift3(s):
        j, k, l = c3 // (q * q), (c3 // q) % q, c3 % q
        return s * q + r3, ((s * q + j) * N + (s * q + k)) * N + (s * q + l), v3
    F2 = [np.concatenate(x) for x in zip(*[lift2(s) for s in range(sites)])]
    F3 = [np.concatenate(x) for x in zip(*[lift3(s) for s in range(sites)])]
    return S, F1, F2, F3, N

def carleman_embedded(name, n, tau=1.0, sparse=False):
    """The Carleman matrix A = [[L, F2, F3], [0, L(x)I + I(x)L, I(x)F2 + F2(x)I], [0, 0, L^[3]]], L = S + F1, built block
    by block, then placed on the level register and three slots: level 1 at (0, 0, u), level 2 at (0, u, v), level 3 at
    (u, v, w), the level register slowest. Returns J A J^T (dense, or scipy.sparse CSR with sparse=True)."""
    S, F1, F2, F3, N = carleman_grid_blocks(name, n, tau)
    if not sparse:                                    # numpy only, for the sizes the checker evaluates densely
        L = S + F1; I = np.eye(N)
        F2d = np.zeros((N, N ** 2)); F2d[F2[0], F2[1]] = F2[2]
        F3d = np.zeros((N, N ** 3)); F3d[F3[0], F3[1]] = F3[2]
        d = [N, N ** 2, N ** 3]; o = [0, N, N + N ** 2]
        A = np.zeros((sum(d), sum(d)))
        A[:N, :N] = L; A[:N, o[1]:o[2]] = F2d; A[:N, o[2]:] = F3d
        A[o[1]:o[2], o[1]:o[2]] = np.kron(L, I) + np.kron(I, L)
        A[o[1]:o[2], o[2]:] = np.kron(I, F2d) + np.kron(F2d, I)
        A[o[2]:, o[2]:] = np.kron(np.kron(L, I), I) + np.kron(np.kron(I, L), I) + np.kron(np.kron(I, I), L)
        N3 = N ** 3; J = np.zeros((3 * N3, sum(d)))
        J[np.arange(N), np.arange(N)] = 1                       # level 1 at (0, 0, u)
        J[N3 + np.arange(N ** 2), N + np.arange(N ** 2)] = 1     # level 2 at (0, u, v)
        J[2 * N3 + np.arange(N3), o[2] + np.arange(N3)] = 1      # level 3 at (u, v, w)
        return J @ A @ J.T
    import scipy.sparse as sp
    L = sp.csr_matrix(S + F1); I = sp.identity(N, format='csr')
    F2s = sp.csr_matrix((F2[2], (F2[0], F2[1])), shape=(N, N ** 2))
    F3s = sp.csr_matrix((F3[2], (F3[0], F3[1])), shape=(N, N ** 3))
    L2 = sp.kron(L, I) + sp.kron(I, L)
    L3 = sp.kron(sp.kron(L, I), I) + sp.kron(sp.kron(I, L), I) + sp.kron(sp.kron(I, I), L)
    F22 = sp.kron(I, F2s) + sp.kron(F2s, I)
    A = sp.bmat([[L, F2s, F3s], [None, L2, F22], [None, None, L3]], format='csr')
    N3 = N ** 3; d1, d2 = N, N ** 2
    rows = np.concatenate([np.arange(d1), N3 + np.arange(d2), 2 * N3 + np.arange(N3)])
    J = sp.csr_matrix((np.ones(d1 + d2 + N3), (rows, np.arange(d1 + d2 + N3))), shape=(3 * N3, d1 + d2 + N3))
    return (J @ A @ J.T).tocsr()

@functools.lru_cache(maxsize=4)
def _carleman_by_column(name, n, tau):
    """L = S + F1 (dense), and F2 and F3 as {column: [(row, entry)]}: carleman_embedded's blocks, read a column at a time."""
    S, F1, F2, F3, N = carleman_grid_blocks(name, n, tau)
    by2, by3 = {}, {}
    for r, c, v in zip(*F2):
        by2.setdefault(int(c), []).append((int(r), v))
    for r, c, v in zip(*F3):
        by3.setdefault(int(c), []).append((int(r), v))
    return S + F1, by2, by3, N

def carleman_column(name, n, tau, j):
    """Column j of carleman_embedded(name, n, tau) as {row: entry}, without the matrix (3 N^3 rows: past one for d3q27 at
    n = 1). Level 1 sits at (0, 0, u), level 2 at (0, u, v), level 3 at (u, v, w); a column at no level's place is 0."""
    L, by2, by3, N = _carleman_by_column(name, n, float(tau))
    N3 = N ** 3
    level, rest = divmod(j, N3)
    a, b, c = rest // (N * N), (rest // N) % N, rest % N
    out = {}
    def add(r, v):
        out[r] = out.get(r, 0) + v
    def lcol(u):
        return [(int(x), L[x, u]) for x in np.flatnonzero(L[:, u])]
    if level == 0 and a == 0 and b == 0:                       # L
        for x, v in lcol(c):
            add(x, v)
    elif level == 1 and a == 0:                                # F2 above, L (x) I + I (x) L
        u, v_ = b, c
        for r, v in by2.get(u * N + v_, ()):
            add(r, v)
        for x, v in lcol(u):
            add(N3 + x * N + v_, v)
        for y, v in lcol(v_):
            add(N3 + u * N + y, v)
    elif level == 2:                                           # F3 above, I (x) F2 + F2 (x) I, L^[3]
        u, v_, w = a, b, c
        for r, v in by3.get((u * N + v_) * N + w, ()):
            add(r, v)
        for y, v in by2.get(v_ * N + w, ()):
            add(N3 + u * N + y, v)
        for x, v in by2.get(u * N + v_, ()):
            add(N3 + x * N + w, v)
        for x, v in lcol(u):
            add(2 * N3 + (x * N + v_) * N + w, v)
        for y, v in lcol(v_):
            add(2 * N3 + (u * N + y) * N + w, v)
        for z, v in lcol(w):
            add(2 * N3 + (u * N + v_) * N + z, v)
    return {r: v for r, v in out.items() if v != 0}

def carleman_columns(name, n):
    """The columns of carleman_embedded(name, n) the eval checks: each level's first, middle and last states and a mixed
    one, and a place no level takes (level 1 with its second slot 1), whose column is 0."""
    c, w = carleman_lattice(name)
    N = (2 ** n) ** c.shape[1] * len(w); N3 = N ** 3; m = N // 2
    return ([0, 1, m, N - 1] + [N3 + u * N + v for u, v in ((0, 0), (1, m), (N - 1, N - 1))]
            + [2 * N3 + (u * N + v) * N + x for u, v, x in ((0, 0, 0), (1, m, N - 1), (m, 1, 0), (N - 1, N - 1, N - 1))]
            + [N * N])
