"""Exact values outside a program: `marble.sqrt(2) / 3`, `Fraction(1, 10) + 2 * marble.i`, `marble.pi`, ...

An Exact is an exact complex number: a MARBLE number expression that Python arithmetic builds from the marble.*
functions, constants and exact numbers, whose leaves may be values the compiler or the denotation gave (a matrix
entry, an alpha), each held as marble_math's exact expression in the arena that made it. Its `node` is the surface AST
that compiling with it as an input writes where the input is used, each held leaf spelled as its expression is
written. Every decision (==, <, a zero divisor, float()) is marble_math's, on the value made for that decision in an
arena of its own, a held leaf copied into it node by node; that arena goes when the decision is made. So a decision
that runs past its budget refuses that decision alone, a held value's own arena is never charged, and no value keeps
native memory past the objects that hold it.

Outside a program the arithmetic is Python's: where Python raises, an Exact raises too (`marble.sqrt(2) / 0` raises
ZeroDivisionError, `marble.log(0)` ValueError); MARBLE's total conventions (x / 0 = 0, log 0 = 0) hold only inside a
program. A float or a Python complex never enters an Exact: it is refused with the exact spelling to write instead.

The same type stands for an input inside a function given to `compile` (`lambda L, n: 8 / (L * n)`): there its node
names inputs (`free`), its arithmetic builds the expression, and every decision is refused, since a symbol stands for
every value of its input.
"""
from __future__ import annotations

from marble_quantum.diagnostics import MarbleError, refuse_undecided
from marble_quantum.python import exact_expressions
from marble_quantum.python.exact_expressions import (Held, decided, literal, natives_of, parts_of, power_of, real_of,
                                                     spelled)
from marble_quantum.python.values import exact_rational, inexact_refusal, python_budget_messages
from marble_quantum.syntax import ast as A

_UNREAD = object()   # an expression with held leaves whose MARBLE spelling was not looked for yet


def _natives(*values):
    """The values' exact expressions, made for one decision in an arena of its own (the default budget): its work
    allowance and its refusal are that decision's alone. A held value is copied into it node by node, each shared node
    once; its own arena is never asked anything."""
    return natives_of([v._node for v in values], exact_expressions.new_arena())


class Exact:
    """An exact complex number, as Python arithmetic builds it from the marble.* functions and constants, or as the
    compiler or the denotation gives it."""

    __slots__ = ('_node', '_spelling', 'free')
    __hash__ = None  # == is exact, and two spellings of one value would hash apart

    def __init__(self, node: A.Expr | None, value=None, free: frozenset = frozenset()):
        self._node = node if node is not None else Held(value)   # a value given as marble_math's is a held leaf
        self._spelling = _UNREAD
        self.free = free                               # the inputs a symbol inside a compile function names

    @property
    def node(self) -> A.Expr | None:
        """The value as a MARBLE number expression, each held part spelled as its expression is written (shared parts
        shared); None where a held part has no MARBLE spelling."""
        if self._spelling is _UNREAD:
            self._spelling = spelled(self._node)
        return self._spelling

    @property
    def value(self):
        """marble_math's exact expression of the value: the one held, or one made from its expression in an arena of
        its own."""
        if self.free:
            raise symbol_refusal(self)
        if isinstance(self._node, Held):
            return self._node.value
        return _natives(self)[0]

    def _written(self) -> A.Expr:
        node = self.node
        if node is None:
            raise MarbleError('usage', f'`{self!r}` has no MARBLE spelling to write in an expression of inputs')
        return node

    # ------------------------------------------------------------ building

    @staticmethod
    def of(operand) -> 'Exact | None':
        """An operand as an Exact: an Exact itself, an exact int, Fraction or finite Decimal; refused for a float, a
        complex, a string, a bool or an infinite Decimal; None for any other type (Python then tries the other side)."""
        if isinstance(operand, Exact):
            return operand
        refusal = inexact_refusal(operand)
        if refusal is not None:
            raise refusal
        with python_budget_messages():
            q = exact_rational(operand)
        return None if q is None else Exact(literal(q))

    def _join(self, other, op: str, reflected: bool = False):
        right = Exact.of(other)
        if right is None:
            return NotImplemented
        a, b = (right, self) if reflected else (self, right)
        if a.free or b.free:
            return Exact(A.BinOp(op, a._written(), b._written()), free=a.free | b.free)
        # the expression grows; decided only where Python decides (a zero divisor, a power of 0)
        if op == '/' and decided(_natives(b)[0].is_zero(), 'the divisor is 0'):
            raise ZeroDivisionError('division by zero')
        if op == '^':
            power_of(*_natives(a, b))
        return Exact(A.BinOp(op, a._node, b._node))

    def __add__(self, other):
        return self._join(other, '+')

    def __radd__(self, other):
        return self._join(other, '+', True)

    def __sub__(self, other):
        return self._join(other, '-')

    def __rsub__(self, other):
        return self._join(other, '-', True)

    def __mul__(self, other):
        return self._join(other, '*')

    def __rmul__(self, other):
        return self._join(other, '*', True)

    def __truediv__(self, other):
        return self._join(other, '/')

    def __rtruediv__(self, other):
        return self._join(other, '/', True)

    def __pow__(self, other, modulo=None):
        if modulo is not None:
            return NotImplemented
        return self._join(other, '^')

    def __rpow__(self, other):
        return self._join(other, '^', True)

    def __neg__(self):
        if self.free:
            return Exact(A.Neg(self._written()), free=self.free)
        return Exact(A.Neg(self._node))

    def __pos__(self):
        return self

    def __abs__(self):
        """The modulus, sqrt(z * conjugate(z)), as inside a program."""
        return sqrt(self * conjugate(self))

    # ------------------------------------------------------------ decisions

    def _compared(self, other):
        right = Exact.of(other)
        if right is None:
            return None
        if self.free or right.free:
            raise symbol_refusal(self if self.free else right)
        return right

    def __eq__(self, other):
        right = self._compared(other)
        if right is None:
            return NotImplemented
        x, y = _natives(self, right)
        return decided(x.equals(y), 'the two values are equal')

    def __ne__(self, other):
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    def _less(self, other, strict: bool, swap: bool = False):
        right = self._compared(other)
        if right is None:
            return NotImplemented
        a, b = _natives(*((right, self) if swap else (self, right)))
        x, y = real_of(a, 'the left value'), real_of(b, 'the right value')
        if strict:
            return decided(x.real_less(y), 'the left value is below the right one')
        return not decided(y.real_less(x), 'the right value is below the left one')

    def __lt__(self, other):
        return self._less(other, True)

    def __le__(self, other):
        return self._less(other, False)

    def __gt__(self, other):
        return self._less(other, True, swap=True)

    def __ge__(self, other):
        return self._less(other, False, swap=True)

    def _native(self):
        """The value's exact expression for one decision (an arena of its own)."""
        if self.free:
            raise symbol_refusal(self)
        return _natives(self)[0]

    def __bool__(self):
        return not decided(self._native().is_zero(), 'the value is 0')

    def parts(self):
        """The real and the imaginary part, as marble_math's exact expressions."""
        return parts_of(self._native())

    def __complex__(self):
        """The nearest complex number: the nearest float of the real part and of the imaginary part."""
        nearest = []
        for part, what in zip(self.parts(), ('real', 'imaginary')):
            near = part.nearest()
            if near is None:
                raise refuse_undecided('py.undecided', f'the nearest float of the {what} part is not decided exactly: '
                                                       'it is past a float\'s range, or too close to the middle of two '
                                                       'floats')
            nearest.append(near)
        return complex(*nearest)

    def __float__(self):
        """The nearest float, correctly rounded (marble_math's nearest double)."""
        x = self._native()
        near = x.nearest()
        if near is None:
            real_of(x, 'the value')
            raise refuse_undecided('py.undecided', 'the nearest float of this value is not decided exactly: it is past '
                                                   'a float\'s range, or too close to the middle of two floats')
        return near

    def __repr__(self):
        from marble_quantum._native.math import EvaluationError

        try:
            if any(isinstance(n, Held) for n in A.walk(self._node)):
                return self.value.text()
            from marble_quantum.python.printer import number_text
            return number_text(self._node)
        except (MarbleError, EvaluationError) as error:
            detail = error.args[0] if isinstance(error, EvaluationError) else error
            knob = getattr(detail, 'resource', None)
            return f'<an exact value past {knob}>' if knob else '<an exact value whose text is unavailable>'


def symbol_refusal(symbol: Exact) -> MarbleError:
    names = ', '.join(f'`{n}`' for n in sorted(symbol.free))
    return MarbleError('usage', f'inside a function given to `compile`, {names} stands for every value of its input, so '
                                f'nothing can be decided about it: write the value as one expression of arithmetic and '
                                f'`marble.*` functions, as `1 / L`; a float, an `if` on an input, `math.*`, `range(...)` '
                                f'and `Fraction(1, L)` cannot take it')


def _operand(fn: str, x, what: str = 'an exact number') -> Exact:
    operand = Exact.of(x)
    if operand is None:
        raise MarbleError('usage', f'`marble.{fn}` takes {what}: an int, a Fraction, a finite Decimal or a marble.* '
                                   f'value, not a {type(x).__name__}')
    return operand


def _unary(fn: str, python: str, x) -> Exact:
    operand = _operand(python, x)
    if operand.free:
        return Exact(A.Builtin(fn, (operand._written(),)), free=operand.free)
    if fn == 'log' and decided(operand._native().is_zero(), 'the logarithm\'s argument is 0'):
        raise ValueError('math domain error: marble.log(0) has no value outside a program')
    return Exact(A.Builtin(fn, (operand._node,)))


def sqrt(x) -> Exact:
    """The principal square root: marble.sqrt(-1) is i."""
    return _unary('sqrt', 'sqrt', x)


def exp(x) -> Exact:
    """e^x. A phase written as an exponential, e^(2 pi i x / m), is read by its value: it is the same entry as
    marble.root_of_unity(x, m) and compiles to the same circuit."""
    return _unary('exp', 'exp', x)


def log(x) -> Exact:
    """The principal logarithm; marble.log(0) raises ValueError outside a program."""
    return _unary('log', 'log', x)


def conjugate(z) -> Exact:
    return _unary('conj', 'conjugate', z)


def root_of_unity(x, m) -> Exact:
    """e^(2 pi i x / m), exactly: a phase, the form MARBLE builds its phase and Fourier circuits from (an exponential
    with the same value is read as it). m = 0 raises ZeroDivisionError outside a program."""
    turns, modulus = _operand('root_of_unity', x, 'exact numbers'), _operand('root_of_unity', m, 'exact numbers')
    if turns.free or modulus.free:
        return Exact(A.Builtin('phase', (turns._written(), modulus._written())), free=turns.free | modulus.free)
    if decided(modulus._native().is_zero(), 'the modulus is 0'):
        raise ZeroDivisionError('marble.root_of_unity(x, 0) has no value outside a program')
    return Exact(A.Builtin('phase', (turns._node, modulus._node)))


pi = Exact(A.PiLit())
i = Exact(A.ImLit())
