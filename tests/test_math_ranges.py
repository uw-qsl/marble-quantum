"""Range analysis against the front end's: on every index expression of the programs in
tests/programs/, marble_math's interval equals the front end's (analysis/ranges.py) as values, or is narrower and
sound. A difference fails the test: a text the reader does not read, a known front-end range that marble_math leaves
unknown, or a range that is neither equal nor narrower."""
from __future__ import annotations

import itertools
from pathlib import Path


from marble_quantum._native import math
from marble_quantum.analysis.ranges import Interval, range_of
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core as C
from marble_quantum.syntax.formula_text import extents, text as formula_text
from marble_quantum.types import rtypes as R
from marble_quantum.types.sizes import size_text
from marble_quantum import check_file

PROGRAMS = sorted((Path(__file__).parent / 'programs').rglob('*.mb'))


def index_expressions(checked):
    """Each index expression of a checked program, with the register types of the variables around it."""
    out, seen = [], set()

    def walk(n, env):
        if isinstance(n.ty, C.IndexT) and n.ty.shape == 'scalar':
            key = (n, tuple(sorted((v, str(t)) for v, t in env.items() if v in C.free_vars(n))))
            if key not in seen:
                seen.add(key)
                out.append((n, {v: t for v, t in env.items() if v in C.free_vars(n)}))
        inner = dict(env)
        for v, t in C.bound_vars(n):
            inner[v] = R.base(t)
        for c in C.children(n):
            walk(c, inner)

    walk(checked.result, {})
    return out


def marble_context(checked, formulas):
    """A Context on the program's domain, with its tables declared."""
    dom = checked.domain()
    ctx = math.Context(math.Domain(', '.join(f'{p} >= {k}' for p, k in sorted(dom.minima.items()) if k > 0)))
    for t in checked.tables:
        shape = [ctx.parse(size_text(e)) for e in extents(t.index_type)]
        if t.kind == 'Index':
            entries = [math.canonical(ctx, math.parse_formula(formulas, formula_text(e))) for e in t.entries]
            math.declare_table(ctx, t.name, 'index', shape, entries)
        else:
            math.declare_table(ctx, t.name, 'scalar', shape)
    return ctx


def samples(dom, symbols):
    names = sorted(symbols)
    for combo in itertools.product(*(range(dom.minima.get(n, 0), dom.minima.get(n, 0) + 3) for n in names)):
        yield dict(zip(names, combo))


def compare(front, ours, ctx, dom):
    """'equal', 'narrower' (sound, inside the front end's), 'unknown both', 'unknown here' (the front end's known), or
    'different'. The ends are compared as values at the domain's least points and the two after them."""
    if not isinstance(front, Interval):
        return 'unknown both' if ours is None else 'narrower'
    if ours is None:
        return 'unknown here'
    lo, hi = ours
    ends = front.lower, front.upper
    symbols = ends[0].free_parameters() | ends[1].free_parameters() | set(dom.minima)
    equal, inside = True, True
    for values in samples(dom, symbols):
        f_lo, f_hi = ends[0].value_at(values), ends[1].value_at(values)
        at = {ctx.param(k): v for k, v in values.items()}
        m_lo, m_hi = ctx.evaluate(lo, at), ctx.evaluate(hi, at)
        equal = equal and m_lo == f_lo and m_hi == f_hi
        inside = inside and f_lo <= m_lo and m_hi <= f_hi
    return 'equal' if equal else 'narrower' if inside else 'different'


def agreement():
    counts, differences = {}, []
    for path in PROGRAMS:
        try:
            checked = check_file(path, lib_dirs=(path.parent,))
        except MarbleError:
            continue
        formulas = math.Formulas()
        ctx = marble_context(checked, formulas)
        dom = checked.domain()
        tables = {t.name: t for t in checked.tables}
        for e, env in index_expressions(checked):
            front = range_of(e, env, dom, tables)
            scope = {v: [ctx.parse(size_text(s)) for s in extents(t)] for v, t in env.items()}
            text = formula_text(e, env)
            f = math.parse_formula(formulas, text)
            if not isinstance(f, math.Formula):
                kind = 'unread'
                differences.append((path.name, text, str(f)))
            else:
                ours = math.interval(ctx, f, scope)
                kind = compare(front, ours, ctx, dom)
                if kind in ('unknown here', 'different'):
                    differences.append((path.name, text, kind, str(front), None if ours is None else tuple(map(str, ours))))
            counts[kind] = counts.get(kind, 0) + 1
    return counts, differences


def test_ranges_agree_with_the_front_end():
    counts, differences = agreement()
    assert counts.get('equal', 0) > 0
    assert not differences, (counts, differences[:10])
