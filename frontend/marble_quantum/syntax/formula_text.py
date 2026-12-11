"""Index and scalar core expressions as formula text: the program syntax that
marble_math's formula reader takes, with variables as `$x` and their axes as `$x.2`, consts as `@a`, and lookups as
`@t[...]` into an index table and `@u{...}` into a scalar one.

Shapes are flat lists of axes: a variable of a product type is written by its axes, `($x.1, $x.2)` where
the expression uses it whole, and a nested product's axes are numbered in order. A variable a binder of the formula
binds is named by the binder's depth, `$1` the outermost, as marble_math prints it, so that a long name is not written
at each use. The conversion from Index to Value is invisible (the embedding lemma), except for a number power's base:
marble_math reads `b ^ e` of two integers as the integer power, so the number power of an integer base and an integer
exponent (2^(-k)) writes its base as a number, `2.0 ^ (-k)` or `(1.0 * b) ^ e`.
"""
from __future__ import annotations

from fractions import Fraction

from marble_quantum._native import math
from marble_quantum.syntax import core as C
from marble_quantum.syntax.formula_shapes import extents, select
from marble_quantum.syntax.printer import decimal_places
from marble_quantum.syntax.text_parts import render_text, separated
from marble_quantum.syntax.traversal import Stack, call, iterative, visit_all
from marble_quantum.types import rtypes as R
from marble_quantum.types.sizes import size_text

ATOM = math.formula_precedence('integer')
POWER = math.formula_precedence('pow')
UNARY = math.formula_precedence('neg')
SUM = math.formula_precedence('add')
PRODUCT = math.formula_precedence('mul')
XOR = math.formula_precedence('bit_xor')
BINDER = math.formula_precedence('conditional')
_SCALAR_BINDERS = (C.ISum, C.IProd, C.VSum, C.VProd)
_INDEX_OPS = {symbol: math.formula_precedence(operation) for symbol, operation in [
    ('+', 'add'), ('-', 'sub'), ('*', 'mul'), ('div', 'div'), ('mod', 'mod'), ('<<', 'shl'), ('>>', 'shr'),
    ('&', 'bit_and'), ('xor', 'bit_xor')]}


class Printer:
    """`var_types` gives the register type of each free variable (a product is written by its axes)."""

    def __init__(self, var_types: dict):
        self.types = dict(var_types)
        self.bound: dict[str, int] = {}  # each variable's innermost binder's depth
        self.depth = 0

    def _var(self, name: str) -> str:
        """A variable's name in the text: its binder's depth where a binder of the formula binds it."""
        return f'${self.bound.get(name, name)}'

    def text(self, e: C.Core) -> str:
        return render_text(self._text(e))

    @iterative
    def _text(self, e: C.Core, allowed: int = BINDER, summand: bool = False):
        """e where levels up to `allowed` stand bare; an operand of + or - (`summand`) also needs parentheses around a
        chain of * / div mod that holds a div or a mod, which makes an error there."""
        out, own = yield self._go(e)
        return ('(', out, ')') if own > allowed or (summand and self._divides(e)) else out

    @staticmethod
    def _divides(e) -> bool:
        while isinstance(e, (C.IBin, C.VBin)) and e.op in ('*', '/', 'div', 'mod'):
            if e.op in ('div', 'mod'):
                return True
            e = e.left
        return False

    def _go(self, e: C.Core):
        # Conversions and binders over Unit add no text.
        while True:
            if isinstance(e, C.Conv):
                e = e.operand
            elif isinstance(e, _SCALAR_BINDERS) and not extents(e.rtype):
                e = e.body
            else:
                break
        handler = getattr(self, '_' + type(e).__name__, None)
        if handler is None:
            raise TypeError(f'no formula text for {type(e).__name__}')
        return call(handler, e)

    # ------------------------------------------------------------ index

    @iterative
    def _components(self, e):
        """A tuple-valued expression as its components, nested as its type: a list for a product, else a leaf, its text
        and its level. marble_math's tuples are flat, so a projection selects its component here, and a
        variable of a product type is written by its axes, numbered in order."""
        match e:
            case C.Var(variable):
                t = R.base(self.types[variable]) if variable in self.types else None
                if not isinstance(t, R.Product):
                    return self._var(variable), ATOM
                name, count = self._var(variable), len(R.axes(t))
                axis = iter(range(1, count + 1))  # one axis is the variable whole, as marble_math reads it

                def components(c):
                    c = R.base(c)
                    if isinstance(c, R.Product):
                        return (yield from visit_all(components, c.components))
                    return f'{name}.{next(axis)}' if count > 1 else name, ATOM
                return components(t)
            case C.Tuple(items):
                return visit_all(self._components, items)
            case C.Proj(operand, index):
                part, left = select(operand, index)
                return self._project_components(part, left)
            case _:  # Every other expression contributes one leaf.
                return self._go(e)

    def _project_components(self, part, left):
        whole = yield call(self._components, part)
        while left:
            if not isinstance(whole, list):
                raise TypeError(f'a projection of {type(part).__name__}, which is not a tuple')
            whole = whole[left.pop() - 1]
        return whole

    @staticmethod
    def _leaves(tree) -> list:
        leaves = []
        pending = Stack([tree])
        while pending:
            part = pending.pop()
            if isinstance(part, list):
                pending.visit(part)
            else:
                leaves.append(part)
        return leaves

    @iterative
    def _tuple(self, e):
        """A variable, a tuple or a projection: one axis as itself, several as a flat tuple of them."""
        leaves = self._leaves((yield call(self._components, e)))
        if len(leaves) == 1:
            return leaves[0]
        return ('(', separated(', ', (text for text, _ in leaves)), ')'), ATOM

    _Var = _tuple
    _Proj = _tuple
    _Tuple = _tuple

    def _IntLit(self, e):
        return str(e.value), UNARY if e.value < 0 else ATOM

    def _Param(self, e):
        return e.name, ATOM

    @iterative
    def _IBin(self, e):
        own = _INDEX_OPS[e.op]
        return ((yield call(self._text, e.left, own, own == SUM)), f' {e.op} ', (yield call(self._text, e.right, own - 1, own == SUM))), own

    @iterative
    def _INeg(self, e):
        return ('-', (yield call(self._text, e.operand, UNARY))), UNARY

    @iterative
    def _IPow(self, e):
        return ((yield call(self._text, e.base, ATOM)), ' ^ ', (yield call(self._text, e.exp, UNARY))), POWER

    @iterative
    def _Parity(self, e):
        return ('parity(', (yield call(self._text, e.operand)), ')'), ATOM

    @iterative
    def _lookup(self, e):
        """A lookup's index as its flat axes, one argument each (a table over a product reads one per axis)."""
        leaves = self._leaves((yield call(self._components, e.index)))
        args = separated(', ', (text for text, _ in leaves))
        opening, closing = ('[', ']') if isinstance(e, C.ILookup) else ('{', '}')
        return (f'@{e.table}{opening}', args, closing), ATOM

    _ILookup = _lookup
    _VLookup = _lookup

    @iterative
    def _binder(self, e, word):
        shape = ' * '.join(f'Range {self._size(s)}' for s in extents(e.rtype))
        saved = self.types.get(e.var)
        self.types[e.var] = e.rtype
        self.depth += 1
        outer = self.bound.get(e.var)
        self.bound[e.var] = self.depth
        body = yield call(self._text, e.body)
        self.depth -= 1
        if outer is None:
            del self.bound[e.var]
        else:
            self.bound[e.var] = outer
        if saved is None:
            del self.types[e.var]
        else:
            self.types[e.var] = saved
        return (f'{word} ${self.depth + 1} : {shape}. ', body), BINDER

    def _ISum(self, e):
        return call(self._binder, e, 'sum')

    def _IProd(self, e):
        return call(self._binder, e, 'prod')

    _VSum = _ISum
    _VProd = _IProd

    def _size(self, size) -> str:
        text = size_text(size)
        return text if text.isidentifier() or text.isdigit() else f'({text})'

    # ------------------------------------------------------------ brackets and conditions

    @iterative
    def _Bracket(self, e):
        return ('[', (yield call(self._condition, e.cond)), ']'), ATOM

    def condition(self, b) -> str:
        return render_text(self._condition(b))

    @iterative
    def _condition(self, b):
        """A bracket's contents follow the reader's Boolean grammar: comparisons, not, and, then or."""
        @iterative
        def operand(child, wrapped):
            text = yield call(self._condition, child)
            return ('(', text, ')') if wrapped else text

        match b:
            case C.Eq(left, right) | C.Lt(left, right) | C.Le(left, right):
                op = {C.Eq: '==', C.Lt: '<', C.Le: '<='}[type(b)]
                return (yield call(self._text, left, XOR)), f' {op} ', (yield call(self._text, right, XOR))
            case C.Not(child):
                return 'not ', (yield call(operand, child, isinstance(child, (C.And, C.Or))))
            case C.And(left, right):
                return (yield call(operand, left, isinstance(left, C.Or))), ' and ', (yield call(operand, right, isinstance(right, (C.And, C.Or))))
            case C.Or(left, right):
                return (yield call(self._condition, left)), ' or ', (yield call(operand, right, isinstance(right, C.Or)))
            case _:
                raise TypeError(f'not a condition: {type(b).__name__}')

    # ------------------------------------------------------------ scalar

    def _Const(self, e):
        return f'@{e.name}', ATOM

    def _Im(self, e):
        return 'im', ATOM

    def _Pi(self, e):
        return 'pi', ATOM

    def _DecLit(self, e):
        f = Fraction(e.value)
        if decimal_places(f) is None:
            return f'{f.numerator} / {f.denominator}', PRODUCT
        places = decimal_places(f) or 1
        whole = abs(f.numerator) * 10 ** places // f.denominator
        digits = str(whole).rjust(places + 1, '0')
        text = f'{digits[:-places]}.{digits[-places:]}'
        return ('-' + text, UNARY) if f < 0 else (text, ATOM)

    @iterative
    def _VBin(self, e):
        own = SUM if e.op in ('+', '-') else PRODUCT
        return ((yield call(self._text, e.left, own, own == SUM)), f' {e.op} ', (yield call(self._text, e.right, own - 1, own == SUM))), own

    @iterative
    def _VNeg(self, e):
        return ('-', (yield call(self._text, e.operand, UNARY))), UNARY

    @iterative
    def _VPow(self, e):
        base = e.base.operand if isinstance(e.base, C.Conv) else None
        # an exponent with a bracket or an `if` is a number's only by its form: where it folds, at one row, the power
        # would be read as an Index's, so its base says it is a number
        folds = any(isinstance(x, (C.Bracket, C.If)) for x in C.walk(e.exp))
        if base is None or not (isinstance(e.exp.ty, C.IndexT) or folds):
            return ((yield call(self._text, e.base, ATOM)), ' ^ ', (yield call(self._text, e.exp, UNARY))), POWER
        if isinstance(base, C.IntLit):  # a literal base as the decimal, 2.0
            number = self._DecLit(C.DecLit(base.value, ty=C.VALUE))[0]
            return (number if base.value >= 0 else f'({number})', ' ^ ', (yield call(self._text, e.exp, UNARY))), POWER
        return ('(1.0 * ', (yield call(self._text, base, ATOM)), ') ^ ', (yield call(self._text, e.exp, UNARY))), POWER

    @iterative
    def _call(self, name, *args):
        parts = yield from visit_all(self._text, args)
        return (f'{name}(', separated(', ', parts), ')'), ATOM

    def _Sqrt(self, e):
        return call(self._call, 'sqrt', e.operand)

    def _Exp(self, e):
        return call(self._call, 'exp', e.operand)

    def _Log(self, e):
        return call(self._call, 'log', e.operand)

    def _Conj(self, e):
        return call(self._call, 'conj', e.operand)

    def _Phase(self, e):
        return call(self._call, 'phase', e.e, e.m)

    @iterative
    def _If(self, e):
        return ('if ', (yield call(self._condition, e.cond)), ' then ', (yield call(self._text, e.then)), ' else ', (yield call(self._text, e.else_))), BINDER


def text(e: C.Core, var_types: dict | None = None) -> str:
    """An index or scalar core expression as formula text."""
    return Printer(var_types or {}).text(e)
