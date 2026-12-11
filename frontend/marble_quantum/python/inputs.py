"""The values given to `compile` (and `matrix`), and their substitution where the inputs are used.

By name only. A Size takes an exact integer or a list of them, read position by position (a single value applies to
every position); an Integer an exact integer; a Number an exact integer, a Fraction, a finite Decimal or an exact
marble.* value. A value that depends on sizes or other inputs is a function of their names (`lambda L, n, hopping:
8 * hopping / (L * n)`), called with symbols for them, so that its arithmetic builds an exact expression. Every value
enters through value_entry (measured on its graph, refused past value_size). An Integer's value is written where the
Integer is used, in the order the values depend on each other; a Number stays the compiler's const, given its value at
each position (as a number, a Value, never an integer).
"""
from __future__ import annotations

import contextlib
import inspect
import operator
from dataclasses import dataclass
from fractions import Fraction

from marble_quantum.diagnostics import MarbleError
from marble_quantum.expand.scope import FreshNames
from marble_quantum.python import exact as X
from marble_quantum.python import names as N
from marble_quantum.python.exact_expressions import literal
from marble_quantum.python.substitution import closed_text, in_dependency_order, substituted
from marble_quantum.python.value_entry import entered
from marble_quantum.python.value_forms import Forms, exactly_at_least_zero
from marble_quantum.python.values import exact_rational, inexact_refusal, not_an_integer
from marble_quantum.syntax import ast as A


@dataclass
class InputValues:
    program: object
    sizes: dict          # a Size's Python name -> its values, one per position
    listed: bool         # whether a Size was given a list (then the result is a list)
    values: dict         # an Integer's or a Number's Python name -> the expression written where it is used
    limits: dict         # compile's limits (marble_math's budget knobs), by name

    def positions(self) -> list[dict]:
        count = max((len(v) for v in self.sizes.values()), default=1)
        return [{name: v[k] for name, v in self.sizes.items()} for k in range(count)]

    def budget(self):
        return _budget(self.program, self.limits)

    def apply(self, translation, signature, fresh: FreshNames) -> A.Program:
        """The program with each Integer's value written where the Integer is used, a name bound around a use renamed
        from `fresh` where a value mentions it: Sizes stay parameters and Numbers consts, whose values const_nodes and
        const_values give at each position."""
        decls = []
        for i in signature.inputs:
            if i.kind is N.SIZE:
                least = signature.minima.get(i.name)
                decls.append(A.ParamDecl((i.marble,), least[0] if least else None, span=least[1] if least else i.span))
            elif i.kind is N.NUMBER:
                decls.append(A.ConstDecl((i.marble,), span=i.span))
        mapping = {signature.input(name).marble: node for name, node in self.values.items()
                   if signature.input(name).kind is N.INTEGER}
        return substituted(A.Program(tuple(decls) + tuple(translation.decls), translation.result,
                                     span=self.program._source.span(self.program._node)), mapping, fresh)

    def const_nodes(self, point: dict, signature) -> dict:
        """Each Number's value at one position of the sizes: a closed number expression (the denotation's const)."""
        sizes = {signature.input(name).marble: literal(Fraction(v)) for name, v in point.items()}
        return {signature.input(name).marble: substituted(node, sizes)
                for name, node in self.values.items() if signature.input(name).kind is N.NUMBER}

    def const_values(self, point: dict, signature) -> dict:
        """Each Number's value at one position of the sizes, as the compiler reads a const: a closed number written as
        a program writes it."""
        budget = self.budget()
        return {name: closed_text(node, budget) for name, node in self.const_nodes(point, signature).items()}


def _budget(program, limits: dict):
    """compile's limits (marble_math's budget knobs, by name) as a Budget."""
    from marble_quantum._native.math import Budget, _set_budget_option
    made = Budget()
    for name, value in limits.items():
        try:
            _set_budget_option(made, name, str(operator.index(value)))
        except (TypeError, ValueError) as err:
            raise MarbleError('usage', f'the limit `{name}` takes a nonnegative integer: {err}',
                              program._source.span(program._node)) from None
    return made


def _refuse(message: str, span=None) -> MarbleError:
    return MarbleError('usage', message, span)


@contextlib.contextmanager
def _anchored(span):
    """A refusal raised for an input, located at the input's declaration where it has no place of its own (a value
    given to `compile` is written in the caller's code, which the program's diagnostics do not show)."""
    try:
        yield
    except MarbleError as err:
        if err.span is None:
            err.span = span
        raise


def _integer(value, where: str, budget, span) -> int:
    """A Size's value: Python's int or anything Python accepts as one (as `range` does), never a number of another
    type, whatever its value."""
    refusal = inexact_refusal(value, where, integer='a Size')
    if refusal is not None:
        raise refusal
    try:
        return operator.index(value)
    except TypeError:
        raise not_an_integer(value, where, 'a Size', budget, span) from None


def _sizes(i, v, budget) -> list:
    """A Size's values: one integer, or a list of them; each at least 0."""
    if callable(v) and not isinstance(v, X.Exact):
        raise _refuse(f'the Size `{i.name}` is given a function: a Size takes an integer, or a list of integers')
    if isinstance(v, list) and not v:
        raise _refuse(f'the list for `{i.name}` is empty: give at least one size')
    where = f'in the list for `{i.name}`' if isinstance(v, list) else f'for `{i.name}`'
    out = [_integer(x, where, budget, i.span) for x in (v if isinstance(v, list) else [v])]
    for n in out:
        exact_rational(n, budget, i.span)
        if n < 0:
            raise _refuse(f'the Size `{i.name}` is given {n}: a Size is at least 0')
    return out


def read_values(program, values: dict) -> InputValues:
    from marble_quantum.python.program import _limit_names
    sig = program._signature
    name = program._function.__name__
    limit_names = _limit_names()
    known = [i.name for i in sig.inputs]
    listing = ', '.join(f'`{n}`' for n in known) or 'none'
    where = program._source.span(program._node)   # the program's `def`
    for key in values:
        if key not in known and key not in limit_names:
            raise _refuse(f'`{name}` has no input `{key}`; its inputs are {listing}', where)
    limits = {k: v for k, v in values.items() if k in limit_names}
    budget = _budget(program, limits)        # before any value is read: every exact decision below is within it
    missing = [i for i in sig.inputs if i.name not in values and not i.has_default]
    if missing:
        raise _refuse(f'`{name}` needs a value for {", ".join(f"`{m.name}`" for m in missing)}; its inputs are '
                      f'{listing}', missing[0].span)
    raw = {i.name: values.get(i.name, i.default) for i in sig.inputs}
    sizes, lists = {}, {}           # every Size's values; the Sizes given a list, with its length
    for i in sig.inputs:
        if i.kind is N.SIZE:
            with _anchored(i.span):
                sizes[i.name] = _sizes(i, raw[i.name], budget)
            if isinstance(raw[i.name], list):
                lists[i.name] = len(sizes[i.name])
    if len(set(lists.values())) > 1:
        shown = ', '.join(f'{k} for `{n}`' for n, k in lists.items())
        raise _refuse(f'the lists of sizes have different lengths ({shown}): they are read position by position',
                      where)
    count = max(lists.values(), default=1)
    sizes = {n: v if n in lists else v * count for n, v in sizes.items()}
    exprs = {}
    for i in sig.inputs:
        if i.kind is N.SIZE:
            continue
        with _anchored(i.span):
            if isinstance(raw[i.name], list):
                raise _refuse(f'`{i.name}` takes one value per compile: compile once per value')
            exprs[i.name] = _expression(program, i, raw[i.name], budget)
    points = [{sig.input(name).marble: literal(Fraction(v[k])) for name, v in sizes.items()} for k in range(count)]
    def at_least_zero(exponent, form) -> bool:  # Python's int power at every position of the sizes given
        return all(exactly_at_least_zero(substituted(exponent, at) if at else exponent, budget)
                   for at in ([{}] if form.closed else points))
    forms = Forms(frozenset(i.marble for i in sig.inputs if i.kind is N.NUMBER),
                  frozenset(i.marble for i in sig.inputs if i.kind is N.SIZE), at_least_zero)
    out = {}
    by_marble = {sig.input(n).marble: n for n in exprs}

    def cycle(path):
        return _refuse(f'the values given for {", ".join(f"`{c}`" for c in dict.fromkeys(path))} depend on each other '
                       f'({" -> ".join(path)}): give one of them as a number', sig.input(path[-1]).span)
    for n, node in in_dependency_order(exprs, by_marble, cycle).items():
        with _anchored(sig.input(n).span):  # a decision cut by the budget refused at the input
            form = forms.of(node)
        if sig.input(n).kind is N.INTEGER:
            if not form.integer:
                raise _refuse(f'the value given for the Integer `{n}` is not an integer: an Integer is an integer, and '
                              f'a Number never becomes one', sig.input(n).span)
            out[n] = node
        elif form.value:
            out[n] = node
        else:  # a whole-number value, written as a number (never computed here: the program's budget reads it)
            out[n] = A.BinOp('*', A.Dec(Fraction(1)), node)
    return InputValues(program, sizes, bool(lists), out, limits)


def _expression(program, i, v, budget) -> A.Expr:
    """An Integer's or a Number's value as an expression: of literals, or of other inputs' names (a function's),
    entered as every Python value is (value_entry)."""
    sig = program._signature
    where = f'for `{i.name}`'
    if callable(v) and not isinstance(v, X.Exact):
        try:
            params = inspect.signature(v).parameters
        except (TypeError, ValueError):
            raise _refuse(f'the function given {where} has no signature to read its inputs from') from None
        positional, symbols = [], {}
        for p in params.values():
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or sig.input(p.name) is None:
                listing = ', '.join(f'`{x.name}`' for x in sig.inputs)
                raise _refuse(f'the function given {where} takes `{p.name}`, which is not an input of '
                              f'`{program._function.__name__}`: its arguments are inputs, named as they are ({listing})')
            symbol = X.Exact(A.Name(sig.input(p.name).marble), free=frozenset({p.name}))
            if p.kind is p.POSITIONAL_ONLY:   # passed as the function takes it
                positional.append(symbol)
            else:
                symbols[p.name] = symbol
        try:
            v = v(*positional, **symbols)
        except MarbleError:
            raise
        except TypeError:
            names = frozenset(symbols) | frozenset(p.name for p in params.values() if p.kind is p.POSITIONAL_ONLY)
            raise X.symbol_refusal(X.Exact(A.Name(i.marble), free=names or frozenset({i.name}))) from None
        if isinstance(v, X.Exact) and i.kind is N.INTEGER and v.free & {x.name for x in sig.inputs
                                                                         if x.kind is N.NUMBER}:
            raise _refuse(f'the value given for the Integer `{i.name}` depends on a Number, and a Number never becomes '
                          f'an integer')
    if not isinstance(v, X.Exact):
        refusal = inexact_refusal(v, where, integer='an Integer' if i.kind is N.INTEGER else None)
        if refusal is not None:
            raise refusal
        q = exact_rational(v, budget, i.span)
        if q is None:
            raise _refuse(f'`{v!r}` {where} is a {type(v).__name__}, not an exact number: give an int, a Fraction, a '
                          f'finite Decimal or a marble.* value')
        if i.kind is N.INTEGER and q.denominator != 1:
            raise _refuse(f'`{v!r}` {where} is not an integer, but `{i.name}` is an Integer')
        v = q
    return entered(v, f'given {where}', budget, i.span, index=i.kind is N.INTEGER)
