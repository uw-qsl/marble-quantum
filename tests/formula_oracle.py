"""The oracle of formulas: a marble_math formula, read through the bindings, as a front-end core
expression, evaluated by the front end's evaluator of the denotation. Nothing computed in C++ decides a value."""
from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import numpy as np

from marble_quantum.semantics import partly_exact as P
from marble_quantum.semantics.denotation import Evaluator
from marble_quantum.semantics.exact import Env
from marble_quantum.syntax import core as C
from marble_quantum.types import rtypes as R
from marble_quantum.types.size import Size
from marble_quantum.types.size_world import World

_COMPARISONS = {'eq', 'lt', 'le', 'ne', 'gt', 'ge', 'logical_not', 'logical_and', 'logical_or'}
_INDEX_BINARY = {'add': '+', 'sub': '-', 'mul': '*', 'div': 'div', 'mod': 'mod', 'bit_and': '&', 'bit_xor': 'xor',
                 'shl': '<<', 'shr': '>>'}


def size(extent) -> Size:
    """A binder's extent (a Formula in parameters) as the front end's size, which its evaluator reads."""
    world = World()
    return world.size(world.polynomial(str(extent)))


class ToCore:
    """A Formula (marble_quantum._native.math) as a core expression; bound variables become k1, k2, ... by depth."""

    def __init__(self):
        self.depth = 0

    def core(self, f) -> C.Core:
        op, a = f.op, f.args
        if op == 'variable':
            name = f'k{self.depth - f.bound + 1}' if f.bound > 0 else f.name
            out: C.Core = C.Var(name)
            for p in f.path:
                out = C.Proj(out, p)
            return out
        if op == 'integer':
            return C.IntLit(int(f.number))
        if op == 'rational':
            return C.DecLit(Fraction(f.number))
        if op == 'param':
            return C.Param(f.name)
        if op == 'constant':
            return C.Const(f.name)
        if op == 'im':
            return C.Im()
        if op == 'pi':
            return C.Pi()
        if op in _COMPARISONS:
            return C.Bracket(self.condition(f))
        if op in ('add', 'mul', 'sub'):
            symbol = _INDEX_BINARY[op]
            if f.sort == 'index':
                out = self.core(a[0])
                for x in a[1:]:
                    out = C.IBin(symbol, out, self.core(x))
                return out
            out = self.value(a[0])
            for x in a[1:]:
                out = C.VBin(symbol, out, self.value(x))
            return out
        if op == 'mod' and f.sort != 'index':  # of numbers: a - m (a div m)
            return C.VBin('mod', self.value(a[0]), self.value(a[1]))
        if op in _INDEX_BINARY:
            return C.IBin(_INDEX_BINARY[op], self.core(a[0]), self.core(a[1]))
        if op == 'neg':
            return C.INeg(self.core(a[0])) if f.sort == 'index' else C.VNeg(self.value(a[0]))
        if op == 'pow':
            if f.sort == 'index':
                return C.IPow(self.core(a[0]), self.core(a[1]))
            return C.VPow(self.value(a[0]), self.core(a[1]) if a[1].sort == 'index' else self.value(a[1]))
        if op == 'parity':
            return C.Parity(self.core(a[0]))
        if op == 'tuple':
            return C.Tuple(tuple(self.core(x) for x in a))
        if op == 'project':
            return C.Proj(self.core(a[0]), f.path[0])
        if op in ('lookup', 'scalar_lookup'):
            index = C.Tuple(tuple(self.core(x) for x in a)) if len(a) > 1 else self.core(a[0])
            return C.ILookup(f.name, index) if op == 'lookup' else C.VLookup(f.name, index)
        if op in ('sum', 'prod'):
            sizes = [size(s) for s in f.shape]
            rtype = R.Range(sizes[0]) if len(sizes) == 1 else R.Product(tuple(R.Range(s) for s in sizes))
            self.depth += 1
            var = f'k{self.depth}'
            body = self.core(a[0]) if f.sort == 'index' else self.value(a[0])
            self.depth -= 1
            if f.sort == 'index':
                return (C.ISum if op == 'sum' else C.IProd)(var, rtype, body)
            return (C.VSum if op == 'sum' else C.VProd)(var, rtype, body)
        if op == 'quotient':
            return C.VBin('/', self.value(a[0]), self.value(a[1]))
        if op in ('exp', 'log', 'sqrt', 'conj'):
            return {'exp': C.Exp, 'log': C.Log, 'sqrt': C.Sqrt, 'conj': C.Conj}[op](self.value(a[0]))
        if op == 'phase':
            return C.Phase(self.core(a[0]), self.core(a[1]))
        if op == 'conditional':
            return C.If(self.condition(a[0]), self.value(a[1]), self.value(a[2]))
        raise TypeError(f'no core expression for {op}')

    def value(self, f) -> C.Core:
        return C.Conv(self.core(f)) if f.sort == 'index' else self.core(f)

    def condition(self, f) -> C.Core:
        op, a = f.op, f.args
        if op == 'eq':
            return C.Eq(self.core(a[0]), self.core(a[1]))
        if op == 'ne':
            return C.Not(C.Eq(self.core(a[0]), self.core(a[1])))
        if op == 'lt':
            return C.Lt(self.core(a[0]), self.core(a[1]))
        if op == 'le':
            return C.Le(self.core(a[0]), self.core(a[1]))
        if op == 'gt':
            return C.Lt(self.core(a[1]), self.core(a[0]))
        if op == 'ge':
            return C.Le(self.core(a[1]), self.core(a[0]))
        if op == 'logical_not':
            return C.Not(self.condition(a[0]))
        if op == 'logical_and':
            return C.And(self.condition(a[0]), self.condition(a[1]))
        if op == 'logical_or':
            return C.Or(self.condition(a[0]), self.condition(a[1]))
        raise TypeError(f'{op} is not a bracket')


def evaluate(f, params: dict, values: dict, consts: dict | None = None, tables: dict | None = None):
    """The value of formula f by the front end's evaluator: an int for an index formula, a complex for a scalar one.
    `tables` maps a name to (register type, 'Index' or 'Value', entries)."""
    ev = Evaluator(SimpleNamespace(tables=[]), params, consts or {})
    for name, (rtype, kind, entries) in (tables or {}).items():
        arr = np.array([int(v) for v in entries], dtype=object) if kind == 'Index' else np.array(entries, dtype=complex)
        ev.tables[name] = (R.concrete(rtype, params), kind, arr)
    out = ev.scalar(ToCore().core(f), values)
    return int(out) if f.sort == 'index' else complex(out)


def evaluate_on_grid(f, params: dict, row: str, column: str, size: int) -> np.ndarray:
    """complex(evaluate(f, params, {row: r, column: c})) at every point (r, c) of a size × size grid, as one evaluation:
    the front end's evaluator reads f once over the grid, vectorized as it reads a comprehension's body, and each entry
    is the double nearest its exact value."""
    ev = Evaluator(SimpleNamespace(tables=[]), params, {})
    grid = Env({row: np.arange(size, dtype=np.int64).reshape(size, 1),
                column: np.arange(size, dtype=np.int64).reshape(1, size)}, 2)
    with np.errstate(all='ignore'):
        out = ev.formula(ToCore().core(f), grid)
    if f.sort == 'index':
        return np.broadcast_to(np.asarray(out, dtype=object), (size, size)).astype(complex)
    return np.asarray(P.broadcast_to(out, (size, size)).doubles(), dtype=complex)
