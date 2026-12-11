"""The written forms of interval ends, on the corpus: for every index expression of every program in
tests/programs/ that marble_math takes an interval of (the ones tests/test_math_ranges.py compares with the front end's), each
end's form, canonicalized, is the end's polynomial. The forms are the compiler's way to write a size without its expansion;
a form that drifts from its polynomial would be a wrong shape."""
from __future__ import annotations

from marble_quantum._native import math
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax.formula_text import extents, text as formula_text
from marble_quantum.types.sizes import size_text
from marble_quantum import check_file

from test_math_ranges import PROGRAMS, index_expressions, marble_context


def corpus_forms():
    """(program, text, lo, hi, lo_form, hi_form, scope, ctx) for each interval of the corpus that is known."""
    for path in PROGRAMS:
        try:
            checked = check_file(path, lib_dirs=(path.parent,))
        except MarbleError:
            continue
        formulas = math.Formulas()
        ctx = marble_context(checked, formulas)
        for e, env in index_expressions(checked):
            scope = {v: [ctx.parse(size_text(s)) for s in extents(t)] for v, t in env.items()}
            text = formula_text(e, env)
            f = math.parse_formula(formulas, text)
            if not isinstance(f, math.Formula):
                continue
            ours = math.interval(ctx, f, scope)
            forms = math.interval_forms(ctx, f, scope)
            if ours is not None and forms is not None:
                yield path.name, text, ours, forms, scope, ctx


def test_every_form_of_the_corpus_is_its_polynomial():
    seen = 0
    for name, text, (lo, hi), (lo_form, hi_form), scope, ctx in corpus_forms():
        for end, poly, form in (('lo', lo, lo_form), ('hi', hi, hi_form)):
            if form is None:  # an end made another way (a mod, a shift, a lookup) keeps no form
                continue
            assert not isinstance(form, math.Error), (name, text, end, form)
            assert math.canonical(ctx, form, scope) == poly, (name, text, end, str(form), str(poly))
            seen += 1
    assert seen > 500, seen  # the corpus has hundreds of intervals


def test_a_power_of_a_sum_is_a_power_in_the_corpus_of_one():
    ctx = math.Context(math.Domain('n >= 1, N >= 1'))
    formulas = math.Formulas()
    f = math.parse_formula(formulas, '(n - 1) ^ 200 * $x')
    scope = {'x': [ctx.parse('N')]}
    lo, hi = math.interval_forms(ctx, f, scope)
    assert str(hi) == '(n - 1) ^ 200 * (N - 1)' and len(str(hi)) < 40
