"""Core expressions as MARBLE text, with canonical names for bound variables.

The core AST is turned back into the surface AST and printed by marble.syntax.printer, so the text uses the program
syntax and its precedence rules. A variable bound inside the expression (by sum, prod, dsum or a comprehension) is
printed as k1, k2, ... in binding order, so two alpha-equivalent expressions print the same. Names that are free in
the expression are printed as they are.
"""
from __future__ import annotations

from fractions import Fraction

from marble_quantum.syntax import ast as A
from marble_quantum.syntax import tree
from marble_quantum.syntax import core as C
from marble_quantum.syntax.parser import parse_expr
from marble_quantum.syntax.printer import decimal_places, expr as print_expr
from marble_quantum.syntax.traversal import call, iterative, visit_all
from marble_quantum.types import rtypes as R
from marble_quantum.types.sizes import size_text


@iterative
def type_surface(t) -> A.Type:
    match R.base(t):
        case R.Range() as axis:
            return A.TRange(parse_expr(size_text(R.printed_size(axis))))
        case R.Product(components=()):
            return A.TUnit()
        case R.Product(components):
            return A.TProduct(tuple((yield from visit_all(type_surface, components))))
        case _:
            raise TypeError(f'not a register type: {type(t).__name__}')


def _num(v: int) -> A.Expr:
    return A.Num(v) if v >= 0 else A.Neg(A.Num(-v))


def _dec(f: Fraction) -> A.Expr:
    """A rational as a decimal literal, in its shortest spelling (the printer's), when it has a finite decimal
    expansion, however long; otherwise p / q. Negative values are negated literals, since literals are
    nonnegative. The printer decides which rationals have a decimal spelling (decimal_places)."""
    f = Fraction(f)
    out = A.Dec(abs(f)) if decimal_places(f) is not None else A.BinOp('/', A.Num(abs(f.numerator)), A.Num(f.denominator))
    return A.Neg(out) if f < 0 else out


# Core nodes by the surface form they print as. Children are visited in field order, which is binding order.
_BINARY = {C.IPow: '^', C.VPow: '^', C.MAdd: '+', C.Scale: '*', C.MatMul: '@'}
_COMPARE = {C.Eq: '==', C.Lt: '<', C.Le: '<='}
_BUILTIN = {C.Parity: 'parity', C.Sqrt: 'sqrt', C.Exp: 'exp', C.Log: 'log', C.Conj: 'conj', C.Phase: 'phase',
            C.Transpose: 'transpose'}
_WRAP = {C.INeg: A.Neg, C.VNeg: A.Neg, C.Not: A.Not, C.Adjoint: A.Adjoint, C.Bracket: A.Bracket}
_JOIN = {C.And: A.And, C.Or: A.Or}
_BINDER = {C.ISum: A.SumE, C.VSum: A.SumE, C.MSum: A.SumE, C.IProd: A.ProdE, C.VProd: A.ProdE}


class _Surface:
    def __init__(self, canonical: bool):
        self.canonical = canonical
        self.count = 0

    def bind(self, name: str, ren: dict) -> tuple[str, dict]:
        if not self.canonical:
            return name, ren
        self.count += 1
        new = f'k{self.count}'
        return new, {**ren, name: new}

    @iterative
    def go(self, n, ren: dict):
        cls = type(n)

        def parts():
            return visit_all(self.go, C.children(n), ren)
        if cls in _BINARY:
            return A.BinOp(_BINARY[cls], *(yield from parts()))
        if cls in _COMPARE:
            return A.Compare(_COMPARE[cls], *(yield from parts()))
        if cls in _BUILTIN:
            return A.Builtin(_BUILTIN[cls], tuple((yield from parts())))
        if cls in _WRAP:
            return _WRAP[cls](*(yield from parts()))
        if cls in _JOIN:
            return _JOIN[cls](*(yield from parts()))
        if cls in _BINDER:
            name, inner = self.bind(n.var, ren)
            return _BINDER[cls]((A.Binder(name, type_surface(n.rtype)),), (yield call(self.go, n.body, inner)))
        match n:
            case C.IBin(op) | C.VBin(op):
                return A.BinOp(op, *(yield from parts()))
            case C.Var(name):
                return A.Name(ren.get(name, name))
            case C.Param(name) | C.Const(name):
                return A.Name(name)
            case C.IntLit(value):
                return _num(value)
            case C.DecLit(value):
                return _dec(value)
            case C.Im():
                return A.ImLit()
            case C.Pi():
                return A.PiLit()
            case C.Conv(operand):
                return (yield call(self.go, operand, ren))
            case C.Tuple():
                return A.Tuple(tuple((yield from parts())))
            case C.Proj(operand, index):
                return A.Proj((yield call(self.go, operand, ren)), index)
            case C.ILookup(table, index) | C.VLookup(table, index):
                indices = index.items if isinstance(index, C.Tuple) else (index,)
                return A.Lookup(table, tuple((yield from visit_all(self.go, indices, ren))))
            case C.If():
                return A.If(*(yield from parts()))
            case C.DSum(var, rtype, body):
                name, inner = self.bind(var, ren)
                return A.DSumE(A.Binder(name, type_surface(rtype)), (yield call(self.go, body, inner)))
            case C.Comp(body, row, row_type, col, col_type):
                r, inner = self.bind(row, ren)
                c, inner = self.bind(col, inner)
                return A.Comprehension((yield call(self.go, body, inner)), A.Binder(r, type_surface(row_type)),
                                       A.Binder(c, type_surface(col_type)))
            case C.Kron():
                return A.Kron(tuple((yield from parts())))
            case _:
                raise TypeError(f'no text for {cls.__name__}')


def surface(n: C.Core, canonical: bool = True) -> A.Expr:
    return _Surface(canonical).go(n, {})


def text(n: C.Core, canonical: bool = True) -> str:
    """The expression as MARBLE text; bound variables are renamed k1, k2, ... when `canonical`."""
    return canonical_text(n) if canonical else written_text(n)


@tree.on_node
def canonical_text(n: C.Core) -> str:
    return print_expr(surface(n, True))


@tree.on_node
def written_text(n: C.Core) -> str:
    return print_expr(surface(n, False))


def type_text(t) -> str:
    return R.show(t)
