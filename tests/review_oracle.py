"""An independent oracle and generated families, shared by
test_review_*.py. An entry is a tree; `text` writes it as MARBLE source, `ev` computes its value exactly in Python
(Fractions, complex where a value is irrational), with the language's conventions written out below and nothing
computed by MARBLE. `soundness_findings` runs frontier_soundness.check_at against the oracle's matrix.

Conventions (the denotation's): a div 0 = 0 and a mod 0 = a, floor division and the remainder with the divisor's
sign; s / 0 = 0; a bracket is 0 or 1; a scalar power with a negative exponent is the reciprocal (0^-k = 1/0 = 0);
INDEX_POW (marble_math's index pow, b^e = 0 for e < 0) only for the math-level families."""
import native_override  # noqa: F401  first: MARBLE_NATIVE

from fractions import Fraction
import random

INDEX_POW = False  # fuzz_mod sets it: b^e with e < 0 is 0 for an integer b (index pow)


def V(n): return ('var', n)
def P(n): return ('par', n)
def I(c): return ('int', c)
def op(o, a, b): return (o, a, b)


def text(t, dollar=True):
    k = t[0]
    if k == 'var':
        return ('$' if dollar else '') + t[1]
    if k == 'par':
        return t[1]
    if k == 'int':
        return str(t[1]) if t[1] >= 0 else f'(0 - {-t[1]})'
    if k == 'num':
        f = Fraction(t[1])
        s = str(abs(f.numerator)) if f.denominator == 1 else f'{abs(f.numerator)} / {f.denominator}'
        return f'({s})' if f >= 0 else f'(0 - {s})'
    if k in ('eq', 'lt', 'le', 'ne'):
        sym = {'eq': '==', 'lt': '<', 'le': '<=', 'ne': '!='}[k]
        return f'[{text(t[1], dollar)} {sym} {text(t[2], dollar)}]'
    if k == 'not':
        return f'[not {text(t[1], dollar)[1:-1]}]'
    if k == 'if':
        return f'(if {cond_text(t[1], dollar)} then {text(t[2], dollar)} else {text(t[3], dollar)})'
    if k == 'raw':
        return t[1]
    if k == 'sum':
        return f'(sum {t[1]} : Range ({text(t[2], dollar)}). {text(t[3], dollar)})'
    if k == 'fn':
        return f'{t[1]}({", ".join(text(u, dollar) for u in t[2:])})'
    if k in ('and', 'or'):
        return f'[{cond_text(t[1], dollar)} {k} {cond_text(t[2], dollar)}]'
    if k == 'neg':
        return f'(-{text(t[1], dollar)})'
    a, b = text(t[1], dollar), text(t[2], dollar)
    return f'({a} {k} {b})'


def cond_text(c, dollar=True):
    s = text(c, dollar)
    return s[1:-1] if s.startswith('[') and s.endswith(']') else s


def ev(t, env):
    k = t[0]
    if k in ('var', 'par'):
        return env[t[1]]
    if k == 'int':
        return t[1]
    if k == 'num':
        return Fraction(t[1])
    if k == 'raw':
        return t[2](env)
    if k == 'if':
        return ev(t[2], env) if ev(t[1], env) else ev(t[3], env)
    if k == 'not':
        return 1 - ev(t[1], env)
    if k == 'sum':
        return sum((ev(t[3], dict(env, **{t[1]: kk})) for kk in range(max(0, ev(t[2], env)))), 0)
    if k == 'neg':
        return -ev(t[1], env)
    if k == 'and':
        return int(bool(ev(t[1], env)) and bool(ev(t[2], env)))
    if k == 'or':
        return int(bool(ev(t[1], env)) or bool(ev(t[2], env)))
    if k == 'fn':
        import cmath
        args = [ev(u, env) for u in t[2:]]
        f = t[1]
        if f == 'sqrt':
            a = args[0]
            if isinstance(a, (int, Fraction)) and a >= 0:
                r = Fraction(a)
                import math
                nu, de = math.isqrt(r.numerator), math.isqrt(r.denominator)
                if nu * nu == r.numerator and de * de == r.denominator:
                    return Fraction(nu, de)
            return cmath.sqrt(complex(a))
        if f == 'conj':
            a = args[0]
            return a.conjugate() if isinstance(a, complex) else a
        if f == 'phase':
            return cmath.exp(2j * cmath.pi * float(args[0]) / float(args[1])) if args[1] != 0 else 1
        raise ValueError(f)
    a = ev(t[1], env)
    if k in ('eq', 'lt', 'le', 'ne'):
        b = ev(t[2], env)
        return int({'eq': a == b, 'lt': a < b, 'le': a <= b, 'ne': a != b}[k])
    b = ev(t[2], env)
    if k == '+': return a + b
    if k == '-': return a - b
    if k == '*': return a * b
    if k == '/':
        if b == 0:
            return Fraction(0)
        if isinstance(a, complex) or isinstance(b, complex):
            return complex(a) / complex(b)
        return Fraction(a) / Fraction(b)
    if k == 'mod':
        assert isinstance(a, int) and isinstance(b, int)
        return a if b == 0 else a % b
    if k == 'div':
        return 0 if b == 0 else a // b
    if k == '^':
        if b < 0:
            if INDEX_POW and isinstance(a, int):
                return 0  # marble_math's index pow
            if a == 0:
                return Fraction(0)  # 1 / 0 = 0
            return Fraction(a) ** b if not isinstance(a, complex) else a ** b
        return a ** b
    raise ValueError(k)


# ---------------------------------------------------------------- the generated entry families (gen_compile.py)

N, M, n = P('N'), P('M'), P('n')
i, j, k = V('i'), V('j'), V('k')
IM = ('raw', 'im', lambda env: 1j)
def add(a, b): return ('+', a, b)
def sub(a, b): return ('-', a, b)
def mul(a, b): return ('*', a, b)
def md(a, b): return ('mod', a, b)
def eq(a, b): return ('eq', a, b)
def num(s): return ('num', s)


def shape(r):
    """(rows, cols, minima, points): square on Range N / Range 2^n, or unequal extents."""
    c = r.choice(['N', 'N', 'N', '2^n', 'N x N+1', 'N x M', 'N x 2N', 'N+1 x N'])
    least = r.choice([1, 1, 2, 3])
    if c == 'N':
        return N, N, {'N': least}, [{'N': v} for v in range(least, 6)], N
    if c == '2^n':
        lo = r.choice([0, 1, 2])
        return ('^', I(2), n), ('^', I(2), n), {'n': lo}, [{'n': v} for v in range(lo, 4)], ('^', I(2), n)
    if c == 'N x N+1':
        return N, add(N, I(1)), {'N': least}, [{'N': v} for v in range(least, 6)], N
    if c == 'N+1 x N':
        return add(N, I(1)), N, {'N': least}, [{'N': v} for v in range(least, 6)], N
    if c == 'N x 2N':
        return N, mul(I(2), N), {'N': least}, [{'N': v} for v in range(least, 5)], N
    return N, M, {'N': least, 'M': 1}, [{'N': a, 'M': b} for a in range(least, 5) for b in (1, 2, 3, 5)], N


def weight(r):
    return r.choice([I(1), I(2), num('1/2'), num('3/4'), I(-1), I(3), ('fn', 'sqrt', I(2)), IM,
                     ('fn', 'phase', I(1), I(3))])


def pin(r, S):
    c = r.randint(-3, 3)
    side = r.random() < 0.75
    x, y = (i, j) if side else (j, i)
    opts = [eq(x, y), eq(x, md(add(y, I(c)), S)), eq(x, add(y, I(c))), eq(x, I(abs(c))), eq(x, sub(sub(S, I(1)), y)),
            eq(x, md(mul(I(2), y), S)), eq(x, ('div', y, I(2))), eq(y, x), eq(add(x, y), I(abs(c) + 1)),
            eq(x, add(x, y)), eq(x, S), eq(mul(I(2), x), y), eq(md(add(x, I(c)), S), y)]
    return r.choice(opts)


def factor(r, S):
    c, c2 = r.randint(-3, 3), r.randint(0, 3)
    opts = [('ne', i, md(add(j, I(c)), S)), ('lt', i, j), ('le', i, j), ('lt', i, add(j, I(c))),
            eq(i, md(add(j, I(c)), S)), add(sub(i, j), I(c)), add(add(i, j), I(1)), ('/', I(1), sub(i, j)),
            ('/', sub(i, j), add(sub(i, j), I(c))), ('/', I(1), add(sub(i, j), I(c))), ('lt', i, S), ('lt', i, I(c2)),
            md(i, I(2)), md(add(i, I(1)), S), ('sum', 'k', S, eq(k, i)), ('sum', 'k', S, ('lt', k, i)),
            ('sum', 'i', I(2), add(i, j)), ('sum', 'j', I(2), add(i, j)), ('fn', 'sqrt', add(i, I(1))),
            ('fn', 'conj', add(mul(IM, i), I(1))), ('if', eq(i, j), I(3), I(5)), sub(mul(i, i), mul(j, j)),
            ('not', eq(i, j)), ('/', add(i, I(1)), add(j, I(1))), ('ne', j, md(add(i, I(c)), S)), ('lt', j, i),
            ('/', I(1), sub(j, i)), eq(md(add(j, I(c)), S), i), ('^', num('1/2'), sub(i, j)),
            ('/', I(1), sub(i, md(add(j, I(1)), S))), mul(('lt', i, j), ('lt', j, add(i, I(2)))),
            ('if', ('lt', j, I(c2)), i, add(j, I(2)))]
    return r.choice(opts)


def cond(r, S, depth=0):
    c, c2 = r.randint(-3, 3), r.randint(0, 3)
    opts = [('lt', i, j), eq(i, j), eq(i, md(add(j, I(c)), S)), ('lt', add(i, j), S), ('lt', j, I(2)), ('lt', i, S),
            ('lt', S, I(3)), ('le', S, I(c2)), eq(md(i, I(2)), I(0)), ('and', ('lt', i, j), ('lt', j, I(c2 + 1))),
            ('or', eq(i, j), eq(i, md(add(j, I(1)), S))), ('not', eq(i, j)), eq(add(i, j), sub(S, I(1))),
            ('le', i, add(j, I(c))), eq(i, add(j, I(c)))]
    return r.choice(opts)


def value(r, S, depth=0):
    opts = [weight(r), weight(r), i, add(j, I(1)), mul(weight(r), ('lt', i, j)), mul(I(2), eq(i, j))]
    if depth < 2 and r.random() < 0.35:
        return ('if', cond(r, S), value(r, S, depth + 1), value(r, S, depth + 1))
    return r.choice(opts)


def conditional(r, S):
    a, b = value(r, S, 1), value(r, S, 1)
    if r.random() < 0.15:
        a, b = r.choice([(a, I(0)), (I(0), b), (a, b)])
    base = ('if', cond(r, S), a, b)
    wrap = r.choice(['none', 'none', 'conj', 'square', 'mod', 'div', 'quot', 'inv', 'pinned', 'plus', 'sumk', 'neg',
                     'pinimage', 'index'])
    if wrap == 'conj':
        return ('fn', 'conj', base)
    if wrap == 'square':
        return ('^', base, I(2))
    if wrap == 'mod':
        return md(('if', cond(r, S), add(i, I(1)), j), S)
    if wrap == 'div':
        return ('div', ('if', cond(r, S), add(i, j), j), I(2))
    if wrap == 'quot':
        return ('/', base, add(i, I(1)))
    if wrap == 'inv':
        return ('/', I(1), base)
    if wrap == 'pinned':
        return mul(base, eq(i, j))
    if wrap == 'plus':
        return add(base, ('if', cond(r, S), value(r, S, 1), value(r, S, 1)))
    if wrap == 'sumk':
        return ('sum', 'k', S, mul(('if', ('lt', k, i), I(1), num('1/2')), eq(k, j)))
    if wrap == 'neg':
        return ('neg', base)
    if wrap == 'pinimage':
        return eq(i, ('if', cond(r, S), md(add(j, I(1)), S), j))
    if wrap == 'index':
        return mul(weight(r), eq(i, md(('if', cond(r, S), add(j, I(1)), add(j, I(2))), S)))
    return base


def case(family, r):
    rows, cols, minima, points, S = shape(r)
    if family == 'pin':
        e = mul(weight(r), mul(pin(r, S), factor(r, S)))
        x = r.random()
        if x < 0.15:
            e = mul(e, factor(r, S))
        elif x < 0.25:
            e = mul(mul(weight(r), pin(r, S)), mul(pin(r, S), factor(r, S)))
        elif x < 0.35:
            e = add(e, mul(weight(r), factor(r, S)))
        elif x < 0.42:
            e = mul(weight(r), mul(('not', pin(r, S)), factor(r, S)))
        elif x < 0.50:
            e = ('if', cond(r, S), e, mul(weight(r), factor(r, S)))
    elif family == 'cond':
        e = conditional(r, S)
    else:
        e = add(mul(pin(r, S), conditional(r, S)), mul(weight(r), factor(r, S))) if r.random() < 0.5 else \
            mul(pin(r, S), ('if', cond(r, S), factor(r, S), mul(weight(r), factor(r, S))))
    return e, rows, cols, minima, points




# ---------------------------------------------------------------- checking a program against the oracle
import numpy as np

# The kinds that are a false statement: a circuit that is not the program's matrix, alpha below sigma1, a lower bound
# above it, a front end whose matrix is not the oracle's, an internal error, a circuit the simulator stops on.
SOUNDNESS = ('circuit differs', 'alpha below sigma1', 'lower bound above sigma1',
             'denotation differs from the matrix derived by hand', 'internal error', 'simulation stopped',
             'malformed number', 'circuit counts differ')


def oracle_matrix(entry, R, C, env):
    M = np.zeros((R, C), dtype=complex)
    for a in range(R):
        for b in range(C):
            M[a, b] = complex(ev(entry, dict(env, i=a, j=b)))
    return M


def program_text(entry, rows, cols, minima):
    head = ''.join(f'param {p} >= {k}\n' for p, k in sorted(minima.items()))
    return head + f'[| {text(entry, False)} | i : Range ({text(rows, False)}), j : Range ({text(cols, False)}) |]\n'


def soundness_findings(src, points, hand, max_cells=64 * 64, counts=False, budget=None):
    """(findings of the SOUNDNESS kinds, sizes compiled): every member of the frontier at each point against
    hand(point), the oracle's matrix. A front end that refuses the program gives ([], 0). `budget`: a
    marble_quantum._native.math.Budget (an exploration cut short is still sound, and bounds the work of a tree that blows up)."""
    import marble_quantum as marble
    from marble_quantum.diagnostics import MarbleError
    from frontier_soundness import check_at
    try:
        prog = marble.check_source(src)
    except MarbleError:
        return [], 0
    found, compiled = [], 0
    for point in points:
        want = hand(point)
        if want.size == 0 or want.size > max_cells:
            continue
        seen = check_at(prog, point, {}, want, budget=budget, check_counts=counts)
        compiled += seen.status == 'compiled'
        found += [(src, point, f.kind, f.member, f.detail) for f in seen.findings if f.kind in SOUNDNESS]
    return found, compiled


def entry_case_findings(entry, rows, cols, minima, points, counts=False):
    src = program_text(entry, rows, cols, minima)

    def hand(point):
        return oracle_matrix(entry, ev(rows, point), ev(cols, point), point)
    ok_points = [p for p in points if ev(rows, p) > 0 and ev(cols, p) > 0]
    return soundness_findings(src, ok_points, hand, counts=counts)


def budget(**knobs):
    """A Budget with the knobs given (budget_knobs() names them), the rest at their defaults."""
    from marble_quantum._native import math
    b = math.Budget()
    for name, value in knobs.items():
        setattr(b, name, value)
    return b
