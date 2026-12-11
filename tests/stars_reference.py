"""The star route's reference model: a sparse basis-state fermion model in the eval's
layout, the stars of Hubbard's H' and the local action by rotations. A test oracle for the Majorana conventions, not the
compiler; tests/test_stars_reference.py checks it against eval/oracles.py. The reference's core.py, with the controlled
fermionic transposition (fsw) of its permutation network."""
import math, cmath, random

def pb(st, m):
    return bin(st & ((1 << m) - 1)).count('1') & 1

def gam(st, m, k):
    ph = -1 if pb(st, m) else 1
    if k == 0:
        return ph, st ^ (1 << m)
    return ph * (-1j if (st >> m) & 1 else 1j), st ^ (1 << m)

def add(d, k, v):
    d[k] = d.get(k, 0) + v

def op_g(state, m, k):
    out = {}
    for st, a in state.items():
        ph, s2 = gam(st, m, k); add(out, s2, a * ph)
    return out

def op_z(state, m):
    return {st: (-a if (st >> m) & 1 else a) for st, a in state.items()}

def lin(*pairs):
    out = {}
    for c, s in pairs:
        for k, v in s.items():
            add(out, k, c * v)
    return {k: v for k, v in out.items() if abs(v) > 1e-13}

def rot(state, theta, ka, kb):
    """exp(theta * g_a g_b) = cos + sin g_a g_b; ka, kb = (mode, type); g_b acts first."""
    t = op_g(op_g(state, *kb), *ka)
    return lin((math.cos(theta), state), (math.sin(theta), t))

def rotB(state, theta, C, Cbar, E):
    """exp(theta * B g_E), B = g_{C1} Z_{Cbar}; g_E acts first."""
    t = op_g(op_z(op_g(state, E, 1), Cbar), C, 1)
    return lin((math.cos(theta), state), (math.sin(theta), t))

class Lat:
    """layout 'blocked' (the eval's): mode = s*L*L + x*L + y. layout 'interleaved': mode = 2*(x + L*y) + s."""
    def __init__(s, L, layout='blocked'):
        s.L, s.S, s.N, s.layout = L, L * L, 2 * L * L, layout
    def mode(s, x, y, sig):
        x, y = x % s.L, y % s.L
        if s.layout == 'blocked':
            return sig * s.L * s.L + x * s.L + y
        return 2 * (x + s.L * y) + sig

def star_ref(lat, state, x, y, sig, t, u):
    lam = math.sqrt(t * t + u * u / 64)
    p, pbar = lat.mode(x, y, sig), lat.mode(x, y, 1 - sig)
    terms = [(t / 2, op_g(state, lat.mode(x + dx, y + dy, sig), 1)) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    terms.append((u / 8, op_g(op_z(state, pbar), p, 1)))
    inner = lin(*[(c / lam, s) for c, s in terms])
    return lin((-1j, op_g(inner, p, 0)))

def hprime_ref(lat, st, t, u):
    """H'|st> from creation/annihilation rules directly (independent of the Majorana identities)."""
    out = {}
    def ann(s, m):
        if not (s >> m) & 1: return None
        return (-1 if pb(s, m) else 1), s ^ (1 << m)
    def cre(s, m):
        if (s >> m) & 1: return None
        return (-1 if pb(s, m) else 1), s ^ (1 << m)
    for x in range(lat.L):
        for y in range(lat.L):
            for dx, dy in ((1, 0), (0, 1)):
                for sig in (0, 1):
                    i, j = lat.mode(x, y, sig), lat.mode(x + dx, y + dy, sig)
                    for a_, b_ in ((i, j), (j, i)):
                        r1 = ann(st, b_)
                        if r1 is None: continue
                        r2 = cre(r1[1], a_)
                        if r2 is None: continue
                        add(out, r2[1], -t * r1[0] * r2[0])
            nu, nd = (st >> lat.mode(x, y, 0)) & 1, (st >> lat.mode(x, y, 1)) & 1
            add(out, st, u * (nu - 0.5) * (nd - 0.5))
    return {k: v for k, v in out.items() if abs(v) > 1e-13}

def local_action(lat, state, t, u):
    """V_T at the star of site (1,1), spin up, by rotations: Gamma = W' g_E W'^dag, W' = Ra Rb Re Rf."""
    C, Cb = lat.mode(1, 1, 0), lat.mode(1, 1, 1)
    E, W, Nn, S = lat.mode(2, 1, 0), lat.mode(0, 1, 0), lat.mode(1, 2, 0), lat.mode(1, 0, 0)
    lam = math.sqrt(t * t + u * u / 64)
    phi = math.atan2(u / 8, t)
    q = math.pi / 8
    s = state
    # W'^dag = Rf^dag Re^dag Rb^dag Ra^dag: Ra^dag acts first
    s = rot(s, -q, (W, 1), (E, 1)); s = rot(s, -q, (S, 1), (Nn, 1)); s = rot(s, -q, (Nn, 1), (E, 1)); s = rotB(s, -phi / 2, C, Cb, E)
    s = op_g(s, E, 1)
    s = rotB(s, phi / 2, C, Cb, E); s = rot(s, q, (Nn, 1), (E, 1)); s = rot(s, q, (S, 1), (Nn, 1)); s = rot(s, q, (W, 1), (E, 1))
    return lin((-1j, op_g(s, C, 0)))

def diff(a, b):
    return max([abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)] + [0.0])


def fsw(st, i, j):
    """Fermionic transposition of modes i, j on a basis state: (sign, new state)."""
    qi, qj = (st >> i) & 1, (st >> j) & 1
    lo, hi = min(i, j), max(i, j)
    nb = bin((st >> (lo + 1)) & ((1 << (hi - lo - 1)) - 1)).count('1') if hi > lo + 1 else 0
    sign = -1 if (qi & qj) ^ ((qi ^ qj) & nb & 1) else 1
    if qi != qj:
        st ^= (1 << i) | (1 << j)
    return sign, st
