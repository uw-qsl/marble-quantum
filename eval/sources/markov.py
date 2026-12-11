"""References for rows 68-74 (Markov generators), written from the programs' header comments only.

Convention (from the headers: "column j is the state before a transition, every column sums to 0"):
  G[i, j] = rate of the transition j -> i (i != j),  G[j, j] = -(total exit rate of j); i.e. G = Q^T.
Boundaries: a transition that would push a queue past its last state (2^b - 1 customers) does not happen
(blocking for internal moves; an external arrival to a full queue is lost). Departures need >= 1 customer.
States are built here as tuples; `index` maps a tuple to the matrix index and is chosen to match each program's
register layout after reading it (stated in the row scripts).
"""
from fractions import Fraction as F
from itertools import product


def generator(states, transitions, index):
    """states: iterable of tuples; transitions(s) -> list of (rate, s'); index(s) -> int."""
    states = list(states)
    n = max(index(s) for s in states) + 1
    G = [[F(0)] * n for _ in range(n)]
    for s in states:
        j = index(s)
        for rate, s2 in transitions(s):
            if rate == 0 or s2 == s:
                continue
            i = index(s2)
            G[i][j] += rate
            G[j][j] -= rate
    return G


def mm1(K, lam, mu):
    def tr(s):
        (n,) = s
        out = []
        if n < K - 1:
            out.append((lam, (n + 1,)))
        if n >= 1:
            out.append((mu, (n - 1,)))
        return out
    return [(n,) for n in range(K)], tr


def tandem2(K, lam, mu1, mu2):
    def tr(s):
        n1, n2 = s
        out = []
        if n1 < K - 1:
            out.append((lam, (n1 + 1, n2)))
        if n1 >= 1 and n2 < K - 1:
            out.append((mu1, (n1 - 1, n2 + 1)))
        if n2 >= 1:
            out.append((mu2, (n1, n2 - 1)))
        return out
    return list(product(range(K), repeat=2)), tr


def jackson3(K, lam, r12, r13, r23, r3, r31):
    def tr(s):
        n1, n2, n3 = s
        out = []
        if n1 < K - 1:
            out.append((lam, (n1 + 1, n2, n3)))
        if n1 >= 1 and n2 < K - 1:
            out.append((r12, (n1 - 1, n2 + 1, n3)))
        if n1 >= 1 and n3 < K - 1:
            out.append((r13, (n1 - 1, n2, n3 + 1)))
        if n2 >= 1 and n3 < K - 1:
            out.append((r23, (n1, n2 - 1, n3 + 1)))
        if n3 >= 1:
            out.append((r3, (n1, n2, n3 - 1)))
        if n3 >= 1 and n1 < K - 1:
            out.append((r31, (n1 + 1, n2, n3 - 1)))
        return out
    return list(product(range(K), repeat=3)), tr


def phase_queue(K, lam, rates, cont, nphase_slots):
    """Single server, phase-type service: from phase p (busy) -> p+1 at rates[p]*cont[p], or the customer leaves
    and the next service starts in phase 0 at rates[p]*(1-cont[p]). Arrivals at lam keep the phase.
    Phase slots p >= len(rates) (unused register values) have no service transitions.
    Erlang-3: rates = (3, 3, 3), cont = (1, 1, 0)."""
    m = len(rates)

    def tr(s):
        n, p = s
        out = []
        if n < K - 1:
            out.append((lam, (n + 1, p)))
        if n >= 1 and p < m:
            if cont[p] != 0 and p + 1 < m:
                out.append((rates[p] * cont[p], (n, p + 1)))
            if cont[p] != 1:
                out.append((rates[p] * (1 - cont[p]), (n - 1, 0)))
        return out
    return list(product(range(K), range(nphase_slots))), tr


def tasep_ring(L, p):
    def tr(s):
        out = []
        for k in range(L):
            k2 = (k + 1) % L
            if s[k] == 1 and s[k2] == 0:
                t = list(s)
                t[k], t[k2] = 0, 1
                out.append((p, tuple(t)))
        return out
    return list(product((0, 1), repeat=L)), tr


def sis_ring(L, delta, lam):
    def tr(s):
        out = []
        for k in range(L):
            t = list(s)
            if s[k] == 1:
                t[k] = 0
                out.append((delta, tuple(t)))
            else:
                infected_nbrs = s[(k - 1) % L] + s[(k + 1) % L]
                if infected_nbrs:
                    t[k] = 1
                    out.append((lam * infected_nbrs, tuple(t)))
        return out
    return list(product((0, 1), repeat=L)), tr
