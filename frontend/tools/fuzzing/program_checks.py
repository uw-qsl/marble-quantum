"""The oracles that read the program alone, at small parameter values: the printer, range soundness, and
warning[never] against the denotation."""
from __future__ import annotations

import numpy as np

from fuzzing.oracles import Finding, Report
from marble_quantum.analysis.ranges import Interval, range_of
from marble_quantum.diagnostics import MarbleError, Sources
from marble_quantum.expand.defs import expand
from marble_quantum.semantics.denotation import Evaluator
from marble_quantum.semantics.exact import leaves
from marble_quantum.syntax import core as C
from marble_quantum.syntax import core_text, printer
from marble_quantum.syntax.parser import parse_program
from marble_quantum.syntax.traversal import Visits


def printing(ast, report: Report) -> None:
    report.hit('printing')
    text = printer.program(ast)
    again = parse_program(text, '<printed>')
    if again != ast or printer.program(again) != text:
        raise Finding('printing', 'the printed program does not parse back to itself')
    try:
        ex = expand(ast, Sources(), None)
    except MarbleError:
        return
    text = printer.program(ex.program)
    ex2 = expand(parse_program(text, '<expanded>'), Sources(), None)
    if printer.program(ex2.program) != text:
        raise Finding('printing', 'the expanded program does not expand to itself')


def never(prog, params, consts, warnings, report: Report) -> None:
    """warning[never] says a factor is 0 for every parameter value: so it is at these."""
    if not warnings:
        return
    ev = Evaluator(prog, params, consts)
    try:
        ev.setup()
    except MarbleError:
        return
    envs = {id(n): env for n, env in subexpressions(prog.result, {})}
    for w in warnings:
        env = envs.get(id(w.node))
        if env is None:                          # in a table entry
            continue
        try:
            values = ev.grid(w.node, env)
        except (MarbleError, KeyError):
            continue
        report.hit('never')
        vs = list(leaves(values)) if isinstance(values, tuple) else [values]
        if any(np.any(np.abs(np.asarray(v, dtype=complex)) > 1e-12) for v in vs):
            raise Finding('never', 'the factor that warning[never] says is 0 everywhere is not 0', f'at {params}')


def ranges(prog, params, consts, report: Report) -> None:
    """Every Index subexpression's values lie in its range."""
    ev = Evaluator(prog, params, consts)
    try:
        ev.setup()
    except MarbleError:
        return
    for node, env in subexpressions(prog.result, {}):
        if not isinstance(node.ty, C.IndexT):
            continue
        try:
            values = ev.grid(node, env)
        except (MarbleError, KeyError):
            continue
        r = range_of(node, env, prog.domain(), prog.tables)
        report.hit('ranges')
        rs = list(leaves(r)) if isinstance(r, tuple) else [r]
        vs = list(leaves(values)) if isinstance(values, tuple) else [values]
        for rr, vv in zip(rs, vs):
            if not isinstance(rr, Interval):
                continue
            lo, hi = rr.at_parameters(params).lower, rr.at_parameters(params).upper
            if not all(lo <= int(v) <= hi for v in np.asarray(vv, dtype=object).ravel()):
                raise Finding('ranges', 'an Index subexpression has values outside its range',
                              f'`{core_text.text(node, canonical=False)}` outside [{lo}, {hi}] at {params}')


def subexpressions(node, env):
    """Every node of the result, with the types of the variables bound around it."""
    def children(node, scope):
        bindings = C.bound_vars(node)
        inner = scope | dict(bindings) if bindings else scope
        for child in C.children(node):
            yield child, inner

    pending = Visits(((node, env),))
    for node, env in pending:
        yield node, env
        pending.visit(children(node, env))
