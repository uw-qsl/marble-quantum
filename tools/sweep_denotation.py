"""The denotation's entry at one row and one column, with Python integers: the
front end's evaluator (marble.semantics.denotation) on one point of each comprehension instead of the grid of all of
them, so that a 100-bit index is a number and no register is enumerated. A product sums over its middle register, a
matrix sum or direct sum over its binder's values, and a value sum over its range: past MAX_VALUES values the entry is
`Unchecked`, with the reason, where its evaluation would need the sum over a register of that many values. Values are
doubles (the front end's complex128); the comparison's tolerance is the corpus's (tests/corpus_compile.py)."""
from __future__ import annotations

import math

from marble_quantum.diagnostics import MarbleError
from marble_quantum.semantics.denotation import Evaluator
from marble_quantum.limits import MAX_VALUES
from marble_quantum.semantics.exact import Env, decompose
from marble_quantum.syntax import core as C
from marble_quantum.types import rtypes as R


class Unchecked(Exception):
    """The entry cannot be evaluated pointwise; the message is the reason."""


class Pointwise:
    def __init__(self, prog, params: dict, consts: dict):
        self.prog = prog
        self.params = {k: int(v) for k, v in params.items()}
        self.ev = Evaluator(prog, self.params, {k: complex(v) for k, v in consts.items()})
        self.ev.setup()

    def dims(self, e) -> tuple[int, int]:
        return R.count(e.ty.out, self.params), R.count(e.ty.inp, self.params)

    def value(self, t, flat: int):
        return decompose(R.base(t), flat, self.params)

    def formula(self, e, env: dict) -> complex:
        try:
            v = self.ev.formula(e, Env(env, 0))
        except MarbleError as err:
            raise Unchecked(f'the front end refuses it: {err.code}') from None
        return complex(v)

    def over(self, e, t) -> int:
        n = R.count(R.base(t), self.params)
        if n > MAX_VALUES:
            raise Unchecked(f'a sum over {n} values')
        return n

    def entry(self, e, row: int, col: int, env: dict | None = None) -> complex:
        env = env or {}
        return getattr(self, 'm_' + type(e).__name__)(e, row, col, env)

    def m_Comp(self, e, row, col, env):
        bound = {**env, e.row: self.value(e.row_type, row), e.col: self.value(e.col_type, col)}
        return self.formula(e.body, bound)

    def m_MAdd(self, e, row, col, env):
        return self.entry(e.left, row, col, env) + self.entry(e.right, row, col, env)

    def m_Scale(self, e, row, col, env):
        return self.formula(e.scalar, env) * self.entry(e.matrix, row, col, env)

    def m_MatMul(self, e, row, col, env):
        middle = self.dims(e.left)[1]
        if middle > MAX_VALUES:
            raise Unchecked(f'a product summed over {middle} values')
        return sum(self.entry(e.left, row, k, env) * self.entry(e.right, k, col, env) for k in range(middle))

    def m_Kron(self, e, row, col, env):
        dims = [self.dims(f) for f in e.factors]
        out = 1 + 0j
        for f, (rows, cols) in reversed(list(zip(e.factors, dims))):  # the last factor varies fastest
            out *= self.entry(f, row % rows, col % cols, env)
            row, col = row // rows, col // cols
        return out

    def m_DSum(self, e, row, col, env):
        n = R.count(R.base(e.rtype), self.params)
        rows, cols = self.dims(e)
        r0, c0 = rows // n, cols // n
        if row // r0 != col // c0:
            return 0j
        return self.entry(e.body, row % r0, col % c0, {**env, e.var: self.value(e.rtype, row // r0)})

    def m_MSum(self, e, row, col, env):
        n = self.over(e, e.rtype)
        return sum(self.entry(e.body, row, col, {**env, e.var: self.value(e.rtype, k)}) for k in range(n))

    def m_Adjoint(self, e, row, col, env):
        return self.entry(e.operand, col, row, env).conjugate()

    def m_Transpose(self, e, row, col, env):
        return self.entry(e.operand, col, row, env)

    def result(self, row: int, col: int) -> complex:
        return self.entry(self.prog.result, row, col)


def widths(extents: tuple[int, ...]) -> list[int]:
    return [(m - 1).bit_length() if m > 1 else 0 for m in extents]


def encode(flat: int, extents: tuple[int, ...]) -> int:
    """The register's basis code of the value numbered `flat` (first component slowest, w(m) bits each)."""
    parts = []
    for m in reversed(extents):
        flat, x = divmod(flat, m)
        parts.append(x)
    code = 0
    for x, w in zip(reversed(parts), widths(extents)):
        code = (code << w) | x
    return code


def decode(code: int, extents: tuple[int, ...]) -> int | None:
    """The number of the value a basis code holds, None for a padding code (a component past its extent)."""
    flat = 0
    ws = widths(extents)
    shift = sum(ws)
    for m, w in zip(extents, ws):
        shift -= w
        x = (code >> shift) & ((1 << w) - 1)
        if x >= m:
            return None
        flat = flat * m + x
    return flat if code >> sum(ws) == 0 else None


def size(extents: tuple[int, ...]) -> int:
    return math.prod(extents)
