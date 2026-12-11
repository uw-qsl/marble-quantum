"""What a translated Python expression is: one class for each Python type a program holds, each saying what Python's
operators mean on it.

The translator reads `a + b` as Python runs it: it translates both operands, then asks the left one's class for `+` with
the right one (`operate`), and where that class does not define it, the right one's (`operate_reflected`), as Python
asks `a.__add__(b)` and then `b.__radd__(a)`. Each returns NotImplemented for an operand it does not take; where both
do, the operation is refused. A new type (a numpy array, marble_quantum/python/arrays.py) is a new class, and no handler
of the syntax changes. Python's own operators are not overloaded on these classes, since the translator compares and
hashes them as values.
"""
from __future__ import annotations

from dataclasses import dataclass

from marble_quantum.diagnostics import MarbleError, error_at
from marble_quantum.syntax import ast as A

# Python's binary operators, by their symbol, and the MARBLE operator each is
MARBLE_OPS = {'+': '+', '-': '-', '*': '*', '/': '/', '//': 'div', '%': 'mod', '@': '@', '^': 'xor', '&': '&',
              '>>': '>>', '<<': '<<', '**': '^'}


@dataclass(frozen=True)
class Translated:
    """A translated expression: its form (what the program holds: 'number', 'condition', 'matrix', 'list', 'tuple',
    'array', or a name's 'indexset', 'table', 'library', 'helper', 'object', 'self') and its MARBLE node (a value's
    expression, an index set's type), or the object it stands for (a table, a library use, a helper, a Python
    object)."""
    form: str
    node: object = None
    obj: object = None

    def operate(self, op: str, other: 'Translated', at: 'Site'):
        """`self op other`, or NotImplemented where this type does not define `op` with `other`."""
        return NotImplemented

    def operate_reflected(self, op: str, other: 'Translated', at: 'Site'):
        """`other op self`, asked when `other`'s type does not define it, or NotImplemented."""
        return NotImplemented


class Site:
    """Where an operation is written: the translator, and the Python syntax node it reads."""

    def __init__(self, translator, node):
        self.translator, self.node = translator, node

    @property
    def span(self):
        return self.translator.span(self.node)

    @property
    def text(self) -> str:
        return self.translator.text(self.node)

    def refused(self, message: str, code: str = 'type') -> MarbleError:
        return error_at(code, message, self.span)

    def fresh(self, base: str) -> str:
        """A fresh name for a bound variable."""
        name = self.translator.fresh_name(base)
        self.translator.bound.add(name)
        return name

    def binder(self, base: str, avoid: set) -> str:
        """A comprehension's variable: `base` itself, as a Python comprehension names its own, unless a name in `avoid`
        (those its body reads) or a declaration takes it."""
        return self.fresh(base) if base in avoid else self.translator.bound_name(base)


def binary(a: Translated, op: str, b: Translated, at: Site) -> Translated:
    """Python's binary-operator protocol on translated values."""
    out = a.operate(op, b, at)
    if out is NotImplemented:
        out = b.operate_reflected(op, a, at)
    if out is NotImplemented:
        raise at.refused(f'`{at.text}` applies `{op}` to {described(a)} and {described(b)}, which Python does not '
                         f'define')
    return out


def described(t: Translated) -> str:
    """A value named by its Python type."""
    return {'number': 'a number', 'condition': 'a condition', 'tuple': 'a tuple', 'list': 'a list of rows',
            'matrix': 'a marble.Matrix', 'array': 'a numpy array'}.get(
        t.form, t.form)


def _bit_or(a, b, span) -> A.Expr:
    """On integers a | b is a + b - (a & b), which MARBLE writes."""
    both = A.BinOp('&', a, b, span=span)
    return A.BinOp('-', A.BinOp('+', a, b, span=span), both, span=span)


def _bit_or_of_matrices(at: Site) -> MarbleError:
    return at.refused(f'`{at.text}` applies `|` to a matrix: `|` is read on integers')


@dataclass(frozen=True)
class TranslatedNumber(Translated):
    """A number: its expression. A condition read as a number is its bracket, `[c]`."""

    def operate(self, op, other, at):
        if not isinstance(other, (TranslatedNumber, TranslatedTuple)):
            return NotImplemented
        if op == '|':
            return number(_bit_or(self.node, other.node, at.span))
        return number(A.BinOp(MARBLE_OPS[op], self.node, other.node, span=at.span))


@dataclass(frozen=True)
class TranslatedTuple(TranslatedNumber):
    """A tuple of numbers, or a loop variable, which may be one: in arithmetic it is read as a number is."""


@dataclass(frozen=True)
class TranslatedCondition(Translated):
    """A condition: a comparison, `and`, `or`, `not`. Where a number is read it is its bracket (as_value)."""


@dataclass(frozen=True)
class TranslatedMatrix(Translated):
    """A marble.Matrix: matrix arithmetic, and a number times a matrix; `A / c` is `(1 / c) * A`. What it does not
    have (a sum with a number, a power, an entrywise product, `@` with a number) is refused saying what to write."""

    def operate(self, op, other, at):
        if not isinstance(other, (TranslatedNumber, TranslatedMatrix)):
            return NotImplemented
        if op == '|':
            raise _bit_or_of_matrices(at)
        _refused_by_a_matrix(op, isinstance(other, TranslatedMatrix), at, matrix_first=True)
        if op == '/' and isinstance(other, TranslatedNumber):
            reciprocal = A.BinOp('/', A.Num(1, span=at.span), other.node, span=at.span)
            return matrix(A.BinOp('*', reciprocal, self.node, span=at.span))
        return matrix(A.BinOp(MARBLE_OPS[op], self.node, other.node, span=at.span))

    def operate_reflected(self, op, other, at):
        if not isinstance(other, TranslatedNumber):
            return NotImplemented
        if op == '|':
            raise _bit_or_of_matrices(at)
        _refused_by_a_matrix(op, False, at, matrix_first=False)
        return matrix(A.BinOp(MARBLE_OPS[op], other.node, self.node, span=at.span))


def _refused_by_a_matrix(op: str, both: bool, at: Site, matrix_first: bool) -> None:
    """A marble.Matrix has matrix arithmetic only: `+` and `-` of two matrices, `@` of two, `*` and `/` by a number."""
    node = at.node
    left, right = (at.translator.text(node.left), at.translator.text(node.right)) if hasattr(node, 'left') else \
        ('M', 'c')
    matrix_text, other = (left, right) if matrix_first else (right, left)
    if op in ('+', '-') and not both:
        raise at.refused(f'`{at.text}` {"adds" if op == "+" else "subtracts"} a number and a marble.Matrix, which has '
                         f'matrix arithmetic only: write `{other} * np.eye(N)` for the number times the identity (N '
                         f'the matrix\'s rows), or `np.array({matrix_text})` for numpy\'s '
                         f'{"sum" if op == "+" else "difference"} with each entry')
    if op == '**':
        raise at.refused(f'`{at.text}` raises a marble.Matrix to a power: write `{matrix_text} @ {matrix_text}` for '
                         f'its matrix power, or `np.array({matrix_text}) ** {other}` for numpy\'s power of each entry')
    if op == '*' and both:
        raise at.refused(f'`{at.text}` multiplies two marble.Matrix values with `*`: write `{left} @ {right}` for '
                         f'the matrix product, or `np.array({left}) * np.array({right})` for numpy\'s product of each '
                         f'entry')
    if op == '@' and not both:
        raise at.refused(f'`{at.text}` applies `@` to a number, which numpy refuses (ValueError: matmul: an operand '
                         f'has too few dimensions): write `*`')


@dataclass(frozen=True)
class TranslatedRows(Translated):
    """A list of rows: Python's `+` would join two lists and `*` repeat one, so arithmetic on it is refused, with the
    advice to wrap it in marble.Matrix; with a numpy array it is numpy's (the array's class reads it)."""

    def operate(self, op, other, at):
        if other.form == 'array':
            return NotImplemented
        raise self._refused(op, other, at)

    def operate_reflected(self, op, other, at):
        if other.form == 'array':
            return NotImplemented
        raise self._refused(op, other, at)

    @staticmethod
    def _refused(op, other, at) -> MarbleError:
        """Python's meaning, said: `+` of two lists joins them, `*` of a list and a whole number repeats it, and
        Python refuses the rest (TypeError)."""
        if op == '|':
            return _bit_or_of_matrices(at)
        matrices = 'for matrix arithmetic of a list of rows, wrap them in `marble.Matrix(...)`'
        whole = ('write the whole list at once, as `[f(k) for k in range(n)]` (such as `[1 if k == 0 else 0 for k in '
                 'range(n)]`)')
        if op == '*' and isinstance(other, TranslatedNumber) and not _inexact(at, other.node):
            return at.refused(f'`{at.text}` repeats a list, as Python\'s `*` of a list and a whole number does, '
                              f'which a program does not read: {whole}; {matrices}')
        if op == '+' and isinstance(other, TranslatedRows):
            return at.refused(f'`{at.text}` joins two lists, as Python\'s `+` of lists does, which a program does not '
                              f'read: {whole}; {matrices}')
        if op == '*' and isinstance(other, TranslatedNumber):
            return at.refused(f'`{at.text}` multiplies a list by a number that is not whole, which Python refuses '
                              f'(TypeError: can\'t multiply sequence by non-int): {matrices}')
        return at.refused(f'`{at.text}` applies `{op}` to a list of rows, which Python reads as a list operation or '
                          f'refuses: {matrices}')


def _inexact(at, node) -> bool:
    """Whether a number may be one Python does not hold as an int: written with a decimal, a quotient, pi, the
    imaginary unit or a function whose value is not whole."""
    for x in A.walk(node):
        if isinstance(x, (A.Dec, A.PiLit, A.ImLit)) or isinstance(x, A.BinOp) and x.op == '/' or \
                isinstance(x, A.Builtin) and x.fn in ('sqrt', 'exp', 'log', 'phase'):
            return True
    return False


_CLASSES = {'number': TranslatedNumber, 'tuple': TranslatedTuple, 'condition': TranslatedCondition,
            'matrix': TranslatedMatrix, 'list': TranslatedRows}


def translated(form: str, node=None, obj=None) -> Translated:
    """The translated value of this form: its class's instance. An array is never rebuilt from its form (it is more
    than a node): a binding holds the array itself."""
    if form == 'array':
        raise MarbleError('type', 'a numpy array is read here as a MARBLE value: wrap it in `marble.Matrix(...)`')
    return _CLASSES.get(form, Translated)(form, node, obj)


def number(node) -> TranslatedNumber:
    return TranslatedNumber('number', node)


def matrix(node) -> TranslatedMatrix:
    return TranslatedMatrix('matrix', node)
