"""The typing rules of the binder forms: comprehensions, sum, prod and dsum. A binder's type is a
register type, possibly a subset, whose constraints join the domain.
"""
from __future__ import annotations

from marble_quantum.diagnostics import error_at
from marble_quantum.syntax import ast
from marble_quantum.syntax import core
from marble_quantum.syntax.core import SCALAR_INDEX, VALUE, IndexT, MatT
from marble_quantum.syntax.traversal import call, iterative
from marble_quantum.types import only_item, rtypes as register_types
from marble_quantum.types.program import describe


class Binders:
    """Binder rules of the Checker (check.py). Uses self.check_expression, self.make_node, self.check_register_type, self.value, self.scalar_index."""

    @iterative
    def binder_type(self, b: ast.Binder, scope):
        if scope.in_entry:
            raise error_at('type', 'a table entry cannot bind index variables', b)
        return (yield call(self.check_register_type, b.type, scope))

    @iterative
    def check_Comprehension(self, e: ast.Comprehension, scope) -> core.Core:
        row_t, col_t = (yield call(self.binder_type, e.row, scope)), (yield call(self.binder_type, e.col, scope))
        with scope.bind(e.row.name, register_types.base(row_t)), scope.bind(e.col.name, register_types.base(col_t)):
            body = yield call(self.check_expression, e.body, scope)
        body = self.value(body, 'the body of a comprehension')
        return self.make_node(core.Comp, e, MatT(register_types.flat(row_t), register_types.flat(col_t)), body, e.row.name, row_t, e.col.name, col_t)

    @iterative
    def bound(self, b: ast.Binder, body: ast.Expr, scope):
        """A binder's type, and the body it scopes over, checked with the variable bound."""
        t = yield call(self.binder_type, b, scope)
        with scope.bind(b.name, register_types.base(t)):
            return t, (yield call(self.check_expression, body, scope))

    def reduction(self, e, var: str, t, body: core.Core, index_cls, value_cls, word: str) -> core.Core:
        """An Index sum or product of an Index body; otherwise a Value one. Over a subset type the body is a Value,
        since the guard ([b] * e for sum, if b then e else 1 for prod) makes it one."""
        if isinstance(body.ty, IndexT) and not register_types.has_subset(t):
            return self.make_node(index_cls, e, SCALAR_INDEX, var, t,
                           self.scalar_index(body, f'the body of an Index `{word}`'))
        return self.make_node(value_cls, e, VALUE, var, t, self.value(body, f'the body of `{word}`'))

    @iterative
    def check_SumE(self, e: ast.SumE, scope) -> core.Core:
        b = only_item(e.binders, 'binder')
        t, body = yield call(self.bound, b, e.body, scope)
        if isinstance(body.ty, MatT):
            return self.make_node(core.MSum, e, body.ty, b.name, t, body)
        return self.reduction(e, b.name, t, body, core.ISum, core.VSum, 'sum')

    @iterative
    def check_ProdE(self, e: ast.ProdE, scope) -> core.Core:
        b = only_item(e.binders, 'binder')
        t, body = yield call(self.bound, b, e.body, scope)
        if isinstance(body.ty, MatT):
            raise error_at('type', '`prod` multiplies Indices and Values only; a product over matrices would describe '
                                   'a circuit, which is not written in MARBLE', e)
        return self.reduction(e, b.name, t, body, core.IProd, core.VProd, 'prod')

    @iterative
    def check_DSumE(self, e: ast.DSumE, scope) -> core.Core:
        b = e.binder
        t, body = yield call(self.bound, b, e.body, scope)
        if not isinstance(body.ty, MatT):
            raise error_at('type', f'the body of `dsum` must be a matrix, but it is a {describe(body.ty)}', body)
        return self.make_node(core.DSum, e, MatT(register_types.flat(t, body.ty.out), register_types.flat(t, body.ty.inp)), b.name, t, body)
