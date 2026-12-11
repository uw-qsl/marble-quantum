"""Program families for the rules, as generators. Each is a function of a random.Random
that returns a program's source, so a program is determined by its seed.

    static     static factors next to var components, under each clause
    multilink  conditionals and Value sums on const components that read as several links
    tables     tables through contractions, chains, adjoints and transposes
    labels     sum a. P(a) kron S(a), S reading the label on the row, the column, both or neither
    shears     bijection forms with bare components, in both orders
    params     programs whose sizes use parameters, run with --param values
    powers     brackets with high-degree polynomials (degree up to 1000)
    axes       fixed and parametric axes in one type, and fixed sizes written with parameters
    lattice    I_G kron F and F kron I_G for each static F, with shifts, products and dsum over sites
    sizes      sizes that are several parameters (Range (a - b), Range (m * n - 3)): irregular domain constraints, which a
               witness of the obligations (4.3) must satisfy
"""
from __future__ import annotations

import random
import re

from fuzzing.family_sizes import sizes

V_DECLS = 'type V = Range 3\ntable vel : V -> Index = (1, -1, 0)\ntable w : V -> Value = (1/4, 1/4, 1)'
K_DECL = ('table k : Range 4 * Range 4 -> Value = (4/6, -1/6, -2/6, -1/6, -1/6, 4/6, -1/6, -2/6, -2/6, -1/6, 4/6, '
          '-1/6, -1/6, -2/6, -1/6, 4/6)')

# (row type, column type, body in i and j, declarations): static bodies; the last ones read as one link
STATIC = [
    ('Range 2', 'Range 3', 'if i < j then [2 <= j] else pi / 4', ''),
    ('Range 2', 'Range 2', 'if i == 1 and j == 1 then -1 else 1', ''),
    ('Range 2', 'Range 3', 'if i < j then (if i == 0 then 1 else [j == 2]) else 2', ''),
    ('Range 3', 'Range 3', 'sum k : Range 2. [i == k] * [j == 2 - k] + [i == j]', ''),
    ('V * V * V', 'V * V * V', 'w[i.1] * w[i.2] * w[i.3] * (1 + 3 * (vel[i.1] * vel[j.1] + vel[i.2] * vel[j.2] + '
     'vel[i.3] * vel[j.3])) - [i == j]', V_DECLS),
    ('V * V', 'V * V', 'w[i.1] * w[i.2] * (1 + 3 * (vel[i.1] * vel[j.1] + vel[i.2] * vel[j.2])) - [i == j]', V_DECLS),
    ('Range 2', 'Range 3', 'if i < j then [2 <= j] else 1 / (N + 1)', ''),
    ('Range 3', 'Range 2', '[not (i == 1 and j == 0)]', ''),
    ('Range 2 * Range 2', 'Range 2 * Range 2', 'if i.1 == j.2 then [i.2 < j.1] else 0.5', ''),
    ('Range 4', 'Range 4', 'if i == j then 2/3 else (if (i + j) mod 2 == 1 then -1/6 else -1/3)', ''),
    ('Range 3', 'Range 3', '[not (i < j)]', ''),
    ('Range 3', 'Range 3', '[i == j or i + j == 2]', ''),
    ('Range 3', 'Range 3', '[i == (j + 1) mod 3]', ''),
    ('Range 4', 'Range 4', 'k[i, j]', K_DECL),
    ('Range 2', 'Range 2', 'phase(i * j, 2) / sqrt(2)', ''),
]

# (row type, column type, body): var matrices to put next to a static factor
VAR = [
    ('Qubits n', 'Qubits n', '[i == j]'),
    ('Qubits n', 'Qubits n', '[i == (j + 1) mod 2^n]'),
    ('Range (N + 1)', 'Range 3', '(-1)^bit(j, 0)'),
    ('Range N', 'Range N', '[i == j]'),
    ('Qubits n', 'Qubits n', '(-1)^bit(j, 0) * [i == j]'),
    ('Range N', 'Range N', 'phase(i * j, N) / sqrt(N)'),
    ('Range N', 'Range N', '[i < j]'),
]

DECLS = 'param N >= 2\nparam n >= 1'


def comp(row: str, col: str, body: str) -> str:
    return f'[| {body} | i : {row}, j : {col} |]'


def ident(t: str) -> str:
    return comp(t, t, '[i == j]')


def at(body: str, k: int) -> str:
    """A body in i and j, read on the k-th components of i and j."""
    return re.sub(r'\b([ij])\b', rf'\1.{k}', body)


def paren(t: str) -> str:
    return f'({t})' if '*' in t else t


def program(decls: list, result: str) -> str:
    return '\n'.join(d for d in [DECLS] + decls if d) + '\n' + result + '\n'


def pick_static(r: random.Random, several: bool = False):
    return r.choice(STATIC[:10] if several else STATIC)


def static(r: random.Random) -> str:
    """A static factor F alone, or next to a var component V, under one of the clauses."""
    row, col, body, decl = pick_static(r)
    vr, vc, vbody = r.choice(VAR)
    f, v = comp(row, col, body), comp(vr, vc, vbody)
    contexts = [
        f, f'{f} kron {v}', f'{v} kron {f}', f"({f} kron {v})'", f'transpose({v} kron {f})', f'dsum t : Range N. {f}',
        f'sum a : Range 3. {comp("Range 3", "Range 3", "[i == a] * [j == a]")} kron {f}',
        f"({f})'", f"(({f})')'", f'transpose(transpose({f}))', f'{f} kron {f}',
        comp(f'{vr} * {paren(row)}', f'{vc} * {paren(col)}', f'[i.1 == j.1] * ({at(body, 2)})')
        if vbody == '[i == j]' else f'{f} kron {v}',
        f'({ident(vr)} kron {f}) @ ({comp(vr, vr, "[i == (j + 1) mod 2^n]" if vr == "Qubits n" else "[i == j]")} '
        f'kron {ident(col)})',
    ]
    return program([decl], r.choice(contexts))


def multilink(r: random.Random) -> str:
    """Conditionals, Value sums and logical brackets on const components, alone or tensored."""
    row, col = r.choice([('Range 2', 'Range 3'), ('Range 3', 'Range 3'), ('Range 2', 'Range 2'), ('Qubits 1', 'Range 3'),
                         ('Range 2 * Range 2', 'Range 3')])
    li = ['i.1', 'i.2'] if '*' in row else ['i']
    lj = ['j']

    def cond():
        a, b = r.choice(li), r.choice(lj)
        return r.choice([f'{a} < {b}', f'{a} == {b}', f'{a} == 1 and {b} == 1', f'{a} + {b} == 2', f'{b} <= {a}',
                         f'not ({a} < {b})', f'{a} == 0 or {b} == 2'])

    def value(depth):
        a, b = r.choice(li), r.choice(lj)
        leaf = r.choice(['1', '-1', '2', 'pi / 4', f'[{cond()}]', f'phase({a} * {b}, 3)', f'(-1)^({a} + {b})', '0.5'])
        if depth <= 0:
            return leaf
        kind = r.choice(['if', 'if', 'sum', 'add', 'leaf', 'vsum'])
        if kind == 'if':
            return f'(if {cond()} then {value(depth - 1)} else {value(depth - 1)})'
        if kind == 'add':
            return f'({value(depth - 1)} + {value(depth - 1)})'
        if kind == 'vsum':
            return f'(sum k : Range 2. [{a} == k] * [{b} == k + 1] + {value(depth - 1)})'
        return f'[{cond()}] * {value(depth - 1)}' if kind == 'sum' else leaf
    f = comp(row, col, value(r.randint(1, 3)))
    grow, gcol, gbody, decl = pick_static(r, several=True)
    g = comp(grow, gcol, gbody)
    return program([decl], r.choice([f, f'{f} kron {g}', f"({f} kron {f})'", f'{g} kron {f}']))


def tables(r: random.Random) -> str:
    """A table T through contractions, chains, adjoints and transposes."""
    row, col, body, decl = pick_static(r, several=True)
    f = comp(row, col, body)
    shift = comp(col, col, '[i == (j + 1) mod 3]') if col == 'Range 3' else ident(col)
    fam = comp(col, col, '[i == (j + c) mod 3]') if col == 'Range 3' else ident(col)
    vr, vc, vbody = r.choice(VAR[:2])
    lat = f'({ident(vr)} kron {f})'
    contexts = [f"{f} @ {shift} @ ({f})'", f"({f} @ {shift})'", f'transpose({f} @ {shift})',
                f'{f} @ (sum c : Range 2. {fam})', f"(sum c : Range 2. {f} @ {fam})'", f"{lat} @ {lat}'",
                f'({comp(vr, vc, vbody)} kron {f}) @ ({ident(vc)} kron {shift})',
                f'{f} @ {f} @ {f}' if row == col else f'{f} @ {shift} @ {shift}', f"({f} kron {f})'"]
    return program([decl], r.choice(contexts))


def labels(r: random.Random) -> str:
    """sum a : tau. P(a) kron S(a), P(a) the projector on a; the oracle compares it with dsum a : tau. S(a)."""
    tau = r.choice(['Range 3', 'Range 2', 'Range N'])
    t = r.choice(['Qubits n', 'Range N', 'Range 3'])
    m = '2^n' if t == 'Qubits n' else 'N' if t == 'Range N' else '3'
    parts = {
        'row': ['phase(i * a, 3)', 'exp(-1.0 * a * i)', '[i != a]', 'w[a] * [i < 2]'],
        'column': ['phase(j * a, 3)', '[j < a + 1]', 'exp(-0.5 * a * j)'],
        'both': [f'[i == (j + a) mod {m}]', f'[i != (j + vel[a]) mod {m}]', 'phase(a * i * j, 4)',
                 f'[i == (j + vel[a]) mod {m}]', f'[(i - a) mod {m} == j]'],
        'neither': ['(a + 1)', 'w[a]', '[a == 0]'],
        'key': ['[i == j]', f'[i == (j + 1) mod {m}]', '[i == j xor 1]' if t == 'Qubits n' else '[i == j]'],
    }
    chosen = [r.choice(parts['key'])] + [r.choice(parts[s]) for s in r.sample(['row', 'column', 'both', 'neither'],
                                                                              r.randint(1, 3))]
    s = ' * '.join(chosen)
    proj = comp(tau, tau, '[i == a] * [j == a]')
    decls = ['table vel : Range 3 -> Index = (1, -1, 0)', 'table w : Range 3 -> Value = (1/4, 1/4, 1)']
    return program(decls, f'sum a : {tau}. {proj} kron {comp(t, t, s)}')


def shears(r: random.Random) -> str:
    """Keys that are bijection forms with a bare component and a modified one, written on either side, in either
    order, with + or xor and one or two controls."""
    first = r.choice(['Range 3', 'Qubits 2', 'Range N'])
    second = 'Qubits n'
    t = f'{first} * {second}'
    op = r.choice(['+', 'xor'])
    mod = lambda e: f'({e}) mod 2^n' if op == '+' else e  # noqa: E731
    col_side = f'[i.2 == {mod(f"j.1 {op} j.2")}]'
    row_side = f'[{mod(f"i.2 - i.1") if op == "+" else "i.2 xor i.1"} == j.2]'
    bare = '[i.1 == j.1]'
    key = r.choice([col_side, row_side])
    body = ' * '.join(r.sample([bare, key], 2))
    if r.random() < 0.3:
        body += r.choice([' * phase(j.2, 2^n)', ' * [i.1 < 2]', ' * exp(-1.0 * i.2)'])
    m = comp(t, t, body)
    return program([], r.choice([m, f"({m})'", f'{m} @ {m}', f'transpose({m})', f"{m} @ ({m})'"]))


def params(r: random.Random) -> str:
    """Programs whose sizes use their parameters in several ways; the oracle runs them with --param values."""
    n = r.choice(['n', 'n + 2', '2 * n', 'n * n + 1'])
    choices = [
        comp(f'Range ({n})', f'Range ({n} + 1)', 'if i < j then [2 <= j] else pi / 4'),
        comp('Range N', 'Range N', 'phase(i * j, N) / sqrt(N)'),
        comp('Qubits n', 'Qubits n', '[i == (j + 1) mod 2^n] * phase(i, 2^n)'),
        f'dsum a : Range 3. {comp("Qubits n", "Qubits n", "[i == (j + vel[a]) mod 2^n]")}',
        comp(f'Range ({n}) * Range 2', f'Range ({n}) * Range 3', '[i.1 == j.1] * (if i.2 < j.2 then 1 else 2)'),
        f"({comp('Range N', 'Range N', '[(i - j) mod N == 1]')})'",
    ]
    return program(['table vel : Range 3 -> Index = (1, -1, 0)'], r.choice(choices))


def powers(r: random.Random) -> str:
    """Brackets with polynomials of high degree, which the decider must read by their coefficients: (i + c)^d up to
    d = 120, which sympy's sign search makes slow in `check`, and degrees up to 1000 in forms whose normal forms stay
    small (sympy's expansion makes the others slow to normalize)."""
    d = r.choice([2, 10, 60, 120])
    big = r.choice([200, 500, 1000])
    body = r.choice([f'[(i + {r.randint(1, 3)})^{d} == j]', f'[(i + j + 1)^{min(d, 60)} == 7]', f'[i^{big} <= j]',
                     f'[i^{big} < j * j]', f'[(i - j)^{min(d, 60)} < N]'])
    return program([], comp('Range n', 'Range n', body))


def axes(r: random.Random) -> str:
    """Types that mix fixed and parametric axes, and fixed sizes written with a parameter."""
    c = r.choice(['Range 3', 'Range (n - n + 3)', 'Qubits (n - n + 1)', 'Range (N * 0 + 2)'])
    v = r.choice(['Qubits n', 'Range N', 'Range (N + 1)'])
    t = r.choice([f'{c} * {v}', f'{v} * {c}', c])
    k = 1 if t.startswith(c) and '*' in t else 2
    o = 3 - k
    if '*' not in t:
        body = r.choice(['if i < j then [2 <= j] else pi / 4', '[i == j or i + j == 2]', '[i == j]'])
    else:
        body = r.choice([f'[i.{o} == j.{o}] * [i.{k} < j.{k}] * (if i.{k} == 0 then 1 else 2)',
                         f'[i.{o} == j.{o}] * (if i.{k} < j.{k} then [1 <= j.{k}] else pi / 4)',
                         f'(if i.{k} < j.{k} then phase(i.{o}, 4) else 2) * [i.{o} == j.{o}]',
                         f'[i.{k} == j.{k}] * [i.{o} == (j.{o} + 1) mod {"2^n" if "Qubits" in v else "N"}]'])
    m = comp(t, t, body)
    return program([], r.choice([m, f"({m})'", f'{m} @ {m}', f'{ident(t)} kron {m}' if '*' not in t else m]))


def lattice(r: random.Random) -> str:
    """I_G kron F and F kron I_G for a static F, with a shift on G, a product of two, and dsum over sites."""
    row, col, body, decl = pick_static(r)
    g = r.choice(['Qubits n', 'Range N', 'Qubits n * Range N'])
    f = comp(row, col, body)
    ig = ident(g)
    shift = comp(g, g, '[i == (j + 1) mod 2^n]') if g == 'Qubits n' else ident(g)
    contexts = [f'{ig} kron {f}', f'{f} kron {ig}', f"({ig} kron {f}) @ ({ig} kron {f})'" if row == col else
                f"({ig} kron {f})'", f'({shift} kron {ident(row)}) @ ({ig} kron {f})', f'dsum s : Range N. {f}',
                f'{ig} kron {f} kron {ig}', f"transpose({f} kron {ig})"]
    return program([decl], r.choice(contexts))


FAMILIES = {'static': static, 'multilink': multilink, 'tables': tables, 'labels': labels, 'shears': shears,
            'params': params, 'powers': powers, 'axes': axes, 'lattice': lattice, 'sizes': sizes}
