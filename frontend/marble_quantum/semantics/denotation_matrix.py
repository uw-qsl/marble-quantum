"""The denotation of matrix expressions. A comprehension's body is evaluated over the grid of its row and
column values at once; the variable of a matrix `sum` or `dsum` is looped over in Python, one value at a time. The arithmetic provider holds each
entry: native exact expressions for strict evaluation, or the independent reference's partly exact values. Every
matrix, intermediate ones included, is refused beyond MAX_DIM rows or columns (error[too-large]).
"""
from __future__ import annotations

import functools

import numpy as np

from marble_quantum.diagnostics import number_in_message, refusal
from marble_quantum.limits import MAX_DIM, MAX_VALUES
from marble_quantum.semantics.exact import Env, decompose, map_leaves
from marble_quantum.syntax.traversal import call, gather, iterative, visit_all
from marble_quantum.types import rtypes as R


class MatrixEvaluation:
    """The matrix cases of the evaluator. Uses self.evaluate_node, self.formula, self.iterated, self.count and self.params
    (denotation.py)."""

    def dims(self, e) -> tuple[int, int]:
        rows, columns = self.count(e.ty.out), self.count(e.ty.inp)
        if rows > MAX_DIM or columns > MAX_DIM:
            raise refusal('fe.dimension', 'dimension', max(rows, columns), MAX_DIM,
                          f'this matrix is {number_in_message(rows)} x {number_in_message(columns)}; the denotation '
                          f'refuses matrices with more than '
                          f'{MAX_DIM} rows or columns; choose a smaller size', e)
        return rows, columns

    @iterative
    def e_Comp(self, e, env):
        m, n = self.dims(e)
        rows = map_leaves(decompose(R.base(e.row_type), np.arange(m, dtype=np.int64), self.params),
                           lambda a: a.reshape(m, 1))
        columns = map_leaves(decompose(R.base(e.col_type), np.arange(n, dtype=np.int64), self.params),
                           lambda a: a.reshape(1, n))
        inner = Env({**env.vars, e.row: rows, e.col: columns}, 2)
        with np.errstate(all='ignore'):
            body = yield call(self.formula, e.body, inner)
        return self.arithmetic.broadcast_to(body, (m, n))

    @iterative
    def e_MAdd(self, e, env):
        self.dims(e)
        return self.arithmetic.plus((yield call(self.evaluate_node, e.left, env)), (yield call(self.evaluate_node, e.right, env)))

    @iterative
    def e_Scale(self, e, env):
        rows, columns = self.dims(e)
        s = self.arithmetic.reshape((yield call(self.formula, e.scalar, env)), ())
        if bool(self.arithmetic.is_exact_zero(s)):  # multiplied by 0: a convention under it is not reached, and nothing need be read
            return self.arithmetic.zeros((rows, columns))
        return self.arithmetic.times(s, (yield call(self.evaluate_node, e.matrix, env)))

    @iterative
    def e_MatMul(self, e, env):
        self.dims(e)
        return self.arithmetic.matrix_product((yield call(self.evaluate_node, e.left, env)), (yield call(self.evaluate_node, e.right, env)))

    @iterative
    def e_Kron(self, e, env):
        self.dims(e)
        return functools.reduce(self.arithmetic.kron, (yield from visit_all(self.evaluate_node, e.factors, env)))

    @iterative
    def e_DSum(self, e, env):
        rows, columns = self.dims(e)
        t = R.base(e.rtype)
        vals = R.values(t, self.params)
        if not vals:
            return self.arithmetic.zeros((rows, columns))
        return self.arithmetic.block_diagonal((yield from gather((call(self.iterated, e.var, e.body, env, v) for v in vals))), rows, columns)

    @iterative
    def e_Adjoint(self, e, env):
        self.dims(e)
        return self.arithmetic.transposed(self.arithmetic.conjugated((yield call(self.evaluate_node, e.operand, env))))

    @iterative
    def e_Transpose(self, e, env):
        self.dims(e)
        return self.arithmetic.transposed((yield call(self.evaluate_node, e.operand, env)))

    @iterative
    def e_MSum(self, e, env):
        rows, columns = self.dims(e)
        t = R.base(e.rtype)
        if self.count(t) > MAX_VALUES:
            raise refusal('fe.values', 'values', self.count(t), MAX_VALUES,
                          'this `sum` ranges over too many values for the denotation', e)
        matrices = (call(self.iterated, e.var, e.body, env, value) for value in R.values(t, self.params))
        return (yield call(self.sum_matrices, matrices, self.count(t), (rows, columns)))
