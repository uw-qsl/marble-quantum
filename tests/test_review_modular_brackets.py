"""marble_math decides an equality whose difference is a constant plus multiples of a divisor its other terms share
(Canonicalizer::apart_by_a_divisor). A wrong "never 0"
deletes a term of the matrix.

The property: an equality bracket's canonical form (marble_math.canonical under the scope of x and y) has, at every
point of every size in a window above the domain's minima, the value the oracle computes in Python integers; a form
decided 0 or 1 is the case the change adds. Exactly what is compared: Context.evaluate of the form against
review_oracle.ev of the bracket, with marble_math's own index conventions (a mod 0 = a, a div 0 = 0, index b^e = 0
for e < 0: INDEX_POW).

The families (fuzz_mod.py, fuzz_mod_trees.py, probe_scalar2.py):
  shapes      [(x + a) mod M1 = (x + b) mod M2] and variants: shifts of both signs and 0, shifts larger
              than the size and divisible by it, moduli N, 2^n, 3^n, 4^n, 6^n, 9^n, 2^(n + 1), 2^(n - 1), (2^n)^2,
              N^2, N^n, N·M, 2N, N + 1, N - 1, N - 2, -N, -2N, -(2^n), 3·2^n, 2^n·3^n, constants 1, 2, 4, 6, 12, n; nested
              mods, mods of different moduli on the two sides, k·s·x + c = k'·s·y with s a modulus, a variable, x div N
              or y mod 2; variables over N, 2^n, N + 1, 2N, M, 3, N·M, 2^(n + 1), 1, N^2, n + 1, 3·2^n; parameters with
              least 0 to 3 (0: no stated bound).
  trees       random index trees of depth 3 over x, y, N, 2^n and constants with + - * mod div, and scalar brackets
              [L / k + c = R / k'].
  numerator   scalar brackets [(a/b)·s·x + c = (a'/b')·s·y], s in 2^n, 3^n, N, 2^(n + 1), N^2, 6N: gap()'s path
              through the fraction's numerator, where the prime's-power branch reads exponents.
No fault was found (9,000 shapes, 2,268 decided; 7,500 trees; 4,608 numerator cases, 1,179 decided)."""
import itertools
import random

import pytest

import review_oracle as O
from review_oracle import P, V, I, text, ev
from marble_quantum._native import math as m



N, M, n = P('N'), P('M'), P('n')
X, Y = V('x'), V('y')
def pw(b, e): return ('^', b, e)
def add(a, b): return ('+', a, b)
def sub(a, b): return ('-', a, b)
def mul(a, b): return ('*', a, b)
def md(a, b): return ('mod', a, b)
def dv(a, b): return ('div', a, b)

MODULI = [N, pw(I(2), n), pw(I(3), n), mul(N, M), mul(I(2), N), add(N, I(1)), sub(N, I(1)), I(4), I(6), I(1), I(2),
          pw(I(2), add(n, I(1))), pw(I(2), sub(n, I(1))), pw(pw(I(2), n), I(2)), pw(N, I(2)), sub(I(0), N),
          mul(pw(I(2), n), I(3)), pw(I(6), n), mul(I(2), pw(I(2), n)), I(12), n, sub(N, I(2)), pw(I(4), n),
          mul(pw(I(2), n), pw(I(3), n)), pw(I(2), mul(I(2), n)), mul(N, N), pw(N, n), sub(I(0), pw(I(2), n)),
          mul(I(-2), N), pw(I(9), n), mul(pw(I(2), n), N)]
EXTENTS = [N, pw(I(2), n), add(N, I(1)), mul(I(2), N), M, I(3), mul(N, M), pw(I(2), add(n, I(1))), I(1), pw(N, I(2)),
           add(n, I(1)), mul(I(3), pw(I(2), n))]


def shapes(r):
    a, b, c = r.randint(-13, 13), r.randint(-13, 13), r.choice([r.randint(-13, 13), 0, 1, -1])
    M1, M2 = r.choice(MODULI), r.choice(MODULI)
    k1, k2 = r.choice([1, 2, 3, 4, -2, 6]), r.choice([1, 2, 3, 4, -1, 6, 8])
    s = r.choice(MODULI + [X, Y, dv(X, N), md(Y, I(2))])
    S = {
        'S1': ('eq', md(add(X, I(a)), M1), md(add(X, I(b)), M2)),
        'S1same': ('eq', md(add(X, I(a)), M1), md(add(X, I(b)), M1)),
        'S2': ('eq', md(add(X, I(a)), M1), add(X, I(b))),
        'S2r': ('eq', X, md(add(X, I(a)), M1)),
        'S3': ('eq', md(add(md(add(X, I(a)), M1), I(b)), M2), X),
        'S4': ('eq', add(mul(I(k1), mul(s, X)), I(c)), mul(I(k2), mul(s, Y))),
        'S4b': ('eq', add(mul(I(k1), mul(s, X)), I(c)), mul(I(k2), mul(s, mul(Y, Y)))),
        'S5': ('eq', md(add(X, I(a)), M1), md(add(Y, I(b)), M1)),
        'S6': ('eq', add(mul(M1, dv(add(X, I(a)), M2)), I(c)), mul(I(k1), mul(Y, M1))),
        'S7': ('eq', md(add(mul(I(k1), X), I(a)), M1), md(add(mul(I(k2), X), I(b)), M2)),
        'S8': ('eq', md(md(add(X, I(a)), M1), M2), md(add(X, I(b)), M2)),
        'S9': ('eq', add(md(add(X, I(a)), M1), I(c)), md(add(Y, I(b)), M2)),
        'S10': ('eq', mul(s, add(X, I(a))), add(mul(s, Y), I(c))),
        'S11': ('eq', add(md(add(X, I(a)), M1), md(add(Y, I(b)), M1)), I(c)),
        'S12': ('eq', md(add(X, I(a)), mul(M1, M2)), md(add(X, I(b)), M1)),
    }
    name = r.choice(sorted(S))
    return name, S[name]


def params_of(t, out):
    if t[0] == 'par':
        out.add(t[1])
    elif t[0] not in ('var', 'int', 'num'):
        for u in t[1:]:
            if isinstance(u, tuple):
                params_of(u, out)
    return out


def check(minima, scope, bracket, span=4, max_extent=20):
    O.INDEX_POW = True  # marble_math's index pow in these formulas; restored for the other tests
    try:
        return _check(minima, scope, bracket, span, max_extent)
    finally:
        O.INDEX_POW = False


def _check(minima, scope, bracket, span, max_extent):
    dom = ', '.join(f'{p} >= {k}' for p, k in sorted(minima.items()) if k > 0)
    ctx = m.Context(m.Domain(dom))
    fs = m.Formulas()
    sc = {v: [ctx.parse(text(e, False))] for v, e in scope.items()}
    f = m.parse_formula(fs, text(bracket))
    if not isinstance(f, m.Formula):
        return 'parse', str(f), []
    try:
        p = m.canonical(ctx, f, sc)
    except Exception as e:
        return 'error', repr(e), []
    if not isinstance(p, m.Poly):
        return 'error', str(p), []
    form = str(p)
    names = sorted(minima)
    bad = []
    points = 0
    for vals in itertools.product(*(range(minima[q], minima[q] + span) for q in names)):
        env = dict(zip(names, vals))
        exts = {v: ev(e, env) for v, e in scope.items()}
        if any(x > max_extent for x in exts.values()):
            continue
        at = {ctx.param(q): env[q] for q in names}
        for xs in itertools.product(*(range(max(0, exts[v])) for v in sorted(scope))):
            env2 = dict(env, **dict(zip(sorted(scope), xs)))
            want = ev(bracket, env2)
            at2 = dict(at); at2.update({ctx.var(v): env2[v] for v in sorted(scope)})
            got = ctx.evaluate(p, at2)
            points += 1
            if got != want:
                bad.append((env2, int(want), str(got)))
                if len(bad) > 3:
                    return 'FAULT', form, bad
    return ('FAULT' if bad else 'ok'), form, bad if bad else points


def rtree(r, d):
    if d == 0 or r.random() < 0.3:
        return r.choice([X, Y, X, Y, N, ('^', I(2), n), I(r.randint(-4, 6)), I(r.choice([1, 2, 3]))])
    o = r.choice(['+', '+', '-', '*', 'mod', 'mod', 'div'])
    a = rtree(r, d - 1)
    b = rtree(r, d - 1) if o not in ('mod', 'div') else r.choice([N, ('^', I(2), n), I(r.choice([2, 3, 4, 6])),
                                                                   ('*', I(2), N), ('+', N, I(1)), rtree(r, d - 1)])
    return (o, a, b)




@pytest.mark.parametrize('seed', range(6))
def test_a_modular_equality_is_decided_as_the_integers_decide_it(seed):
    r = random.Random(5000 + seed)
    faults = []
    for _ in range(300):
        name, br = shapes(r)
        minima = {q: r.choice([0, 0, 1, 2, 3]) for q in sorted(params_of(br, set()) | {'N'})}
        scope = {'x': r.choice(EXTENTS), 'y': r.choice(EXTENTS)}
        for e in scope.values():
            for q in params_of(e, set()):
                minima.setdefault(q, r.choice([0, 1, 2]))
        kind, form, info = check(minima, scope, br)
        if kind in ('FAULT', 'error'):
            faults.append((name, minima, text(br), form, str(info)[:200]))
    assert not faults, faults[:3]


@pytest.mark.parametrize('seed', range(3))
def test_a_random_equality_is_decided_as_the_integers_decide_it(seed):
    r = random.Random(5100 + seed)
    faults = []
    for _ in range(300):
        L, R = rtree(r, 3), rtree(r, 3)
        br = ('eq', ('+', ('/', L, I(r.choice([2, 3, 4]))), ('num', r.choice(['1/2', '1/3', '0', '1']))),
              ('/', R, I(r.choice([2, 3, 4])))) if r.random() < 0.25 else ('eq', L, R)
        minima = {q: r.choice([0, 0, 1, 2]) for q in sorted(params_of(br, set()) | {'N'})}
        scope = {'x': r.choice(EXTENTS[:5]), 'y': r.choice(EXTENTS[:5])}
        for e in scope.values():
            for q in params_of(e, set()):
                minima.setdefault(q, r.choice([0, 1, 2]))
        kind, form, info = check(minima, scope, br, span=4, max_extent=12)
        if kind in ('FAULT', 'error'):
            faults.append((minima, text(br), form, str(info)[:200]))
    assert not faults, faults[:3]


NUMERATOR = [(s, a, b, c, least) for s in range(6) for a in ['1/8', '1/2', '3/4', '2/3', '1/6', '1', '2', '5/2']
             for b in ['1/8', '1/2', '3/4', '2/3'] for c in ['1/4', '1/2', '1', '3/2', '2', '3', '1/3', '0']
             for least in (0, 1, 2)]


@pytest.mark.parametrize('part', range(4))
def test_a_scalar_equality_through_its_numerator_is_decided_as_the_rationals_decide_it(part):
    n, N = P('n'), P('N')
    X, Y = V('x'), V('y')
    S = [('^', I(2), n), ('^', I(3), n), N, ('^', I(2), ('+', n, I(1))), ('*', N, N), ('*', I(6), N)]
    faults = []
    for s, a, b, c, least in NUMERATOR[part::4 * 3]:
        br = ('eq', ('+', ('*', ('num', a), ('*', S[s], X)), ('num', c)), ('*', ('num', b), ('*', S[s], Y)))
        over_n = s in (0, 1, 3)
        ext = ('^', I(2), n) if over_n else N
        kind, form, info = check({'n': least} if over_n else {'N': least}, {'x': ext, 'y': ext}, br,
                                 span=4, max_extent=16)
        if kind != 'ok':
            faults.append((text(br), least, form, str(info)[:200]))
    assert not faults, faults[:3]
