"""A default of a program's input, read exactly: the value Python bound, and where that is a float or a complex, the
exact value its source writes, its names read where Python evaluated it. The text must be verified when the float
does not preserve the written value. Evaluated as Python evaluates it with its names as they are now, it
must give the value Python bound (a name rebound since is refused)."""
from __future__ import annotations

import ast
import fractions
import operator
from decimal import Decimal

from marble_quantum.diagnostics import MarbleError, error_at, refusal
from marble_quantum.python import exact as X
from marble_quantum.python import names as N
from marble_quantum.python.scopes import resolve
from marble_quantum.python.values import inexact_refusal, is_complex, is_float


_EXACT = {X.sqrt, X.exp, X.log, X.conjugate}


_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
              ast.Pow: operator.pow}


def _arithmetic(op, a, b):
    """a op b exactly: rationals stay rationals under + - * / (their size adds up), and a power is an exact power, never
    computed here (marble_math keeps it, or refuses it, within its bits budget); anything else is an Exact."""
    rational = all(isinstance(x, (int, fractions.Fraction)) for x in (a, b))
    if op is ast.Div:
        return fractions.Fraction(a, b) if rational else X.Exact.of(a) / b
    if op is ast.Pow:
        return X.Exact.of(a) ** b
    return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b}[op]()


class _NotPython(Exception):
    """Python's own evaluation of a default's source fails here."""


_FAILS = object()   # Python's own evaluation of a default's source fails as it reads now


def _python(op, a, b, at, arg: str):
    """a op b as Python computes it. A power of exact numbers is computed only within the bits budget: past it, refused
    naming number_bits at `at`, before any of it is computed."""
    if op is ast.Pow and isinstance(b, int) and isinstance(a, (int, fractions.Fraction)):
        from marble_quantum._native.math import Budget
        size = max(1, int(fractions.Fraction(a).numerator).bit_length(), fractions.Fraction(a).denominator.bit_length())
        limit = Budget().number_bits
        if abs(b) * size > limit:
            raise refusal('py.default-bits', 'number_bits', abs(b) * size, limit,
                          f'the default of `{arg}`: to check it is what its source computes, Python would compute a '
                          f'power of about {abs(b) * size} bits, past the number_bits limit ({limit}): give the input '
                          f'its exact value, as `Fraction(...)` or `marble.sqrt(...)`', at)
    try:
        return _OPERATORS[op](a, b)
    except (ArithmeticError, ValueError, TypeError, MarbleError) as err:
        raise _NotPython from err


def _literal(source, fn, node, hidden: frozenset, arg: str):
    """A default written as a literal expression: (its exact value, the value Python computes from the same source
    with its names as they are now), numbers, + - * / **, the marble.* functions and constants and Fraction(...), its
    names read where the default is evaluated (`hidden` names unknown there); None when it is anything else. Python's
    / is exact here, as inside a program."""
    stack, done = [(node, False)], []
    while stack:
        n, ready = stack.pop()
        if isinstance(n, ast.Constant) and type(n.value) in (int, float, complex):
            text = source.segment(n).replace('_', '')
            if type(n.value) is int:
                done.append((n.value, n.value))
            elif type(n.value) is float:
                done.append((source.decimal(text, source.span(n)), n.value))
            else:
                done.append((source.decimal(text[:-1], source.span(n)) * X.i, n.value))
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            if not ready:
                stack += [(n, True), (n.operand, False)]
            else:
                x, y = done.pop()
                done.append((-x, -y) if isinstance(n.op, ast.USub) else (x, y))
        elif isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            if not ready:
                stack += [(n, True), (n.right, False), (n.left, False)]
            else:
                (b, pb), (a, pa) = done.pop(), done.pop()
                python = _python(type(n.op), pa, pb, source.span(n), arg)  # before the exact side builds anything
                done.append((_arithmetic(type(n.op), a, b), python))
        elif isinstance(n, (ast.Name, ast.Attribute)):
            obj = resolve(n, fn, hidden)
            if obj is X.pi or obj is X.i:
                done.append((obj, obj))
            else:
                return None
        elif isinstance(n, ast.Call) and not n.keywords and isinstance(n.func, (ast.Name, ast.Attribute)):
            fobj = resolve(n.func, fn, hidden)
            if not ready:
                if fobj not in _EXACT and fobj is not X.root_of_unity and fobj is not fractions.Fraction:
                    return None
                stack.append((n, True))
                stack += [(a, False) for a in reversed(n.args)]
            else:
                pairs = [done.pop() for _ in n.args][::-1]
                args, python = [a for a, _ in pairs], [p for _, p in pairs]
                try:
                    computed = fobj(*python)
                except (ArithmeticError, ValueError, TypeError, MarbleError) as err:
                    raise _NotPython from err
                if fobj is fractions.Fraction:
                    if not all(isinstance(a, (int, fractions.Fraction)) for a in args):
                        return None
                    done.append((fractions.Fraction(*args), computed))
                else:
                    done.append((fobj(*args), computed))
        else:
            return None
    return done[0]


def _held_by_float(exact, value) -> bool:
    """Whether the exact value agrees with the runtime float's round-trip decimal, component by component."""
    try:
        if isinstance(value, complex):
            return exact == (fractions.Fraction(repr(value.real)) + X.i * fractions.Fraction(repr(value.imag)))
        return exact == fractions.Fraction(repr(value))
    except (ValueError, MarbleError):
        return False


def read_default(source, fn, arg, node, value, kind, hidden: frozenset):
    """A default's exact value: the value Python bound; where that is a float or a complex, the exact value its
    source writes, read where Python evaluated it (`hidden`: the enclosing functions' names)."""
    if isinstance(node, ast.Lambda):
        raise error_at('type', f'the default of `{arg.arg}` is a function: a value that depends on the sizes is given '
                               f'to `compile`, as `compile({arg.arg}=lambda N: 1 / N)`', source.span(node))
    if kind is not N.NUMBER and not isinstance(value, bool):  # a Size's or an Integer's default is an int in Python
        try:
            return operator.index(value)
        except TypeError:
            raise error_at('type', f'the default of `{arg.arg}` is not an integer, but {kind!r} is one',
                           source.span(node)) from None
    exact = value
    if is_float(value) or is_complex(value):
        if source.default_owner_changed:
            raise error_at('type', f'the code that bound the default of `{arg.arg}` differs from its source. Write '
                                   'the default as `Fraction("...")` or give the exact value to `compile`.',
                           source.span(node))
        try:
            written = _literal(source, fn, node, hidden, arg.arg)
        except (ZeroDivisionError, ValueError) as err:
            raise error_at('type', f'the default of `{arg.arg}` has no value: {err}', source.span(node)) from None
        except _NotPython:
            written = (None, _FAILS)
        if written is not None:
            if written[1] is _FAILS or type(written[1]) is not type(value) or written[1] != value:  # not what ran
                raise error_at('type', f'the default of `{arg.arg}` is the {type(value).__name__} {value!r}, which its '
                                       f'source does not compute as it reads now (a name in it is bound to something '
                                       f'else, or the source changed since it ran): give the input its exact value, as '
                                       f'`Fraction(...)` or `marble.sqrt(...)`', source.span(node))
            exact = written[0]
            if not source.verified and not _held_by_float(exact, value):
                raise error_at('type', f'the float default of `{arg.arg}` needs the source that ran to recover its '
                                       'exact value: write it as `Fraction("...")` (or give the exact value to '
                                       '`compile`)', source.span(node))
    refusal = inexact_refusal(exact, f'(the default of `{arg.arg}`)')
    if refusal is not None:
        refusal.span = source.span(node)
        raise refusal
    # Keep the default as given until a call supplies the budget under which it is read.
    if isinstance(exact, (X.Exact, Decimal, fractions.Fraction)):
        return exact
    try:
        return operator.index(exact)
    except TypeError:
        raise error_at('type', f'the default of `{arg.arg}` is a {type(exact).__name__}, not a number',
                       source.span(node)) from None
