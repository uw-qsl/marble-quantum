"""What the decorator reads when the function is decorated (import time), before any name of its body is resolved:
the inputs and their kinds, read from the source's annotations (also as strings, or under `from __future__ import
annotations`); their defaults, read exactly from the source; the `marble.require` statements, which state a literal
minimum on a size; and the Python subset itself, as far as syntax shows it.
"""
from __future__ import annotations

import ast
import fractions
import functools
from dataclasses import dataclass
from decimal import Decimal

from marble_quantum.diagnostics import error_at
from marble_quantum.expand.scope import FreshNames
from marble_quantum.python import advice
from marble_quantum.python import exact as X
from marble_quantum.python import names as N
from marble_quantum.python.defaults import read_default
from marble_quantum.python.scopes import enclosing_names, evaluated_annotations, resolve
from marble_quantum.syntax.lexer import KEYWORDS


@dataclass(frozen=True)
class Input:
    name: str                  # the Python name
    marble: str                # its MARBLE name (an ASCII one for `α`)
    kind: N.Kind
    span: object
    default: object = None     # an int, Fraction, Decimal or Exact; None when absent
    has_default: bool = False


@dataclass(frozen=True)
class Signature:
    inputs: tuple
    minima: dict               # a size's Python name -> (its least value, the span of the statement that states it)
    requires: frozenset        # the indices of the body's statements that state minima

    @functools.cached_property
    def _by_name(self) -> dict:
        return {i.name: i for i in self.inputs}

    def input(self, name: str) -> Input | None:
        return self._by_name.get(name)



def _kind(source, fn, arg, evaluated: dict, hidden: frozenset) -> N.Kind:
    obj = evaluated.get(arg.arg)
    if obj is None or isinstance(obj, str) or type(obj).__name__ == 'ForwardRef':  # read from the source instead
        annotation = arg.annotation
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            try:
                annotation = ast.parse(annotation.value.strip(), mode='eval').body
            except SyntaxError:
                annotation = None
        obj = resolve(annotation, fn, hidden) if annotation is not None else None
    kind = N.kind_of(obj)
    if kind is not None:
        return kind
    if obj in (float, complex, fractions.Fraction, Decimal, X.Exact):
        advice = f'write `{arg.arg}: marble.Number`'
    else:
        advice = f'write `{arg.arg}: marble.Size` or `{arg.arg}: marble.Integer`'
    what = 'has no annotation' if arg.annotation is None else f'is annotated `{source.segment(arg.annotation)}`'
    raise error_at('type', f'the input `{arg.arg}` {what}, but every input of a program is a Size, an Integer or a '
                           f'Number: {advice}', source.span(arg))


# ---------------------------------------------------------------- require

def written_int(node) -> int | None:
    """A whole number written in Python's syntax (`3`, `-1`), or None."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) \
            and type(node.operand.value) is int:
        return -node.operand.value
    return None


_AT_LEAST = {ast.GtE: 0, ast.Gt: 1}   # n >= k, n > k: at least k, k + 1
_FLIPPED = {ast.LtE: ast.GtE, ast.Lt: ast.Gt, ast.GtE: ast.LtE, ast.Gt: ast.Lt}
_NEGATED = {ast.Lt: ast.GtE, ast.LtE: ast.Gt}


def _minima(source, test, kind_by_name, raised: bool, statement):
    """The minima a require's condition (or, `raised`, an `if c: raise` idiom's) states: (name, least value)."""
    refusal = error_at('domain', 'MARBLE can only require a size to be at least a number, as `marble.require(n >= 2)`',
                       source.span(test))
    joined = ast.Or if raised else ast.And
    parts = test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, joined) else [test]
    out = []
    for part in parts:
        if not (isinstance(part, ast.Compare) and len(part.ops) == 1):
            raise refusal
        left, op, right = part.left, type(part.ops[0]), part.comparators[0]
        if isinstance(right, ast.Name) and written_int(left) is not None:
            left, right, op = right, left, _FLIPPED.get(op)
        if raised:
            op = _NEGATED.get(op)
        k = written_int(right)
        if not isinstance(left, ast.Name) or k is None or op not in _AT_LEAST:
            raise refusal
        if kind_by_name.get(left.id) is not N.SIZE:
            raise refusal
        out.append((left.id, k + _AT_LEAST[op]))
    return out


# ---------------------------------------------------------------- the signature

def _guard(source, fn, stmt, kind_by_name, hidden):
    """The minima a statement at the top of the body states, as `marble.require(n >= 2)` or `if n < 2: raise ...`; None
    for any other statement (the guards end there). `hidden`: the function's locals, which shadow `marble.require`."""
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and \
            resolve(stmt.value.func, fn, hidden) is N.require:
        call = stmt.value
        if len(call.args) != 1 or call.keywords:
            raise error_at('domain', '`marble.require` takes one condition, as `marble.require(n >= 2)`',
                           source.span(call))
        return _minima(source, call.args[0], kind_by_name, False, stmt)
    if isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Raise):
        return _minima(source, stmt.test, kind_by_name, True, stmt)
    return None


def read_signature(source, fdef, fn, limit_names=frozenset()) -> Signature:
    a = fdef.args
    if a.vararg or a.kwarg:
        star = a.vararg or a.kwarg
        raise error_at('type', 'a program takes named inputs, not `*args` or `**kwargs`', source.span(star))
    args = [*a.posonlyargs, *a.args, *a.kwonlyargs]
    fresh = FreshNames({x.arg for x in args} | set(KEYWORDS), source.index().names)  # for an input MARBLE cannot spell
    positional = [*a.posonlyargs, *a.args]
    defaults = dict(zip([x.arg for x in positional[len(positional) - len(a.defaults):]], a.defaults))
    defaults.update({x.arg: d for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None})
    values = dict(zip([x.arg for x in positional[len(positional) - len(fn.__defaults__ or ()):]],
                      fn.__defaults__ or ()))
    values.update(fn.__kwdefaults__ or {})
    from marble_quantum.python.translate import marble_name_ok
    from marble_quantum.python.translate_statements import _assigned_names, _docstring
    evaluated = evaluated_annotations(fn)
    outer = enclosing_names(source, fdef)       # where the annotations and defaults are evaluated
    inputs = []
    for arg in args:
        kind = _kind(source, fn, arg, evaluated, outer)
        if arg.arg in limit_names:
            raise error_at('type', f'the input `{arg.arg}` is named like a limit of `compile`: give it another name',
                           source.span(arg))
        marble = arg.arg if marble_name_ok(arg.arg) else fresh.fresh('name')
        node = defaults.get(arg.arg)
        default = read_default(source, fn, arg, node, values.get(arg.arg), kind, outer) if node is not None else None
        inputs.append(Input(arg.arg, marble, kind, source.span(arg), default, node is not None))
    kind_by_name = {i.name: i.kind for i in inputs}
    locals_ = frozenset(x.arg for x in args) | _assigned_names(fdef.body)
    minima, requires = {}, set()
    for k, stmt in enumerate(fdef.body):
        if k == 0 and _docstring(stmt):
            continue
        found = _guard(source, fn, stmt, kind_by_name, locals_)
        if found is None:
            break
        requires.add(k)
        for name, least in found:
            if name not in minima or least > minima[name][0]:
                minima[name] = (least, source.span(stmt))
    return Signature(tuple(inputs), minima, frozenset(requires))


# ---------------------------------------------------------------- the subset, as far as syntax shows it

_NEVER = (ast.While, ast.Break, ast.Continue, ast.NamedExpr, ast.Global, ast.Nonlocal, ast.Try, ast.With,
          ast.AsyncWith, ast.Delete, ast.Match, ast.Yield, ast.YieldFrom, ast.Await, ast.AsyncFunctionDef,
          ast.AsyncFor, ast.ClassDef, ast.Starred, ast.SetComp, ast.Set, ast.DictComp, ast.Dict, ast.JoinedStr)
if hasattr(ast, 'TryStar'):
    _NEVER += (ast.TryStar,)


def check_syntax(source, fdef) -> None:
    """Refuse what a program can never be: the statements and expressions outside the subset, and a comprehension
    whose shape depends on a loop variable (`[[... for j in range(i)] for i in range(N)]`)."""
    for node in ast.walk(fdef):
        if node is fdef:
            continue
        if isinstance(node, _NEVER) or (isinstance(node, ast.FunctionDef) and node.decorator_list):
            text = source.segment(node).splitlines()[0] if source.segment(node) else type(node).__name__
            raise advice.not_read(f'`{text}`', advice.instead(node, source.segment), source.span(node))
        if isinstance(node, ast.ListComp):
            outer = set()
            for gen in node.generators:
                used = {n.id for n in ast.walk(gen.iter) if isinstance(n, ast.Name)}
                if used & outer:
                    raise error_at('type', 'the size of a loop here depends on an earlier loop variable, and a shape is '
                                           'fixed: loop over the whole range and write a bracket, `(j < i) * ...`',
                                   source.span(gen.iter))
                if isinstance(gen.target, ast.Name):
                    outer.add(gen.target.id)
            elt = node.elt
            if isinstance(elt, ast.ListComp):
                inner_used = {n.id for g in elt.generators for n in ast.walk(g.iter) if isinstance(n, ast.Name)}
                if inner_used & outer:
                    gen = next(g for g in elt.generators
                               if {n.id for n in ast.walk(g.iter) if isinstance(n, ast.Name)} & outer)
                    raise error_at('type', 'the size of a loop here depends on an earlier loop variable, and a shape is '
                                           'fixed: loop over the whole range and write a bracket, `(j < i) * ...`',
                                   source.span(gen.iter))
