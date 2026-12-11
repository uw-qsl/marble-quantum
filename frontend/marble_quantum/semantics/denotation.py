"""The denotation: the dense matrix a program denotes at concrete parameter and const values.

This evaluator exists for testing: it refuses any matrix with more than 2^8 rows or columns (error[too-large]).

Index arithmetic is exact. A comprehension's body is evaluated vectorized over integer grids of its row and column
variables (int64), and every Index operation first bounds its result; if the bound could exceed 2^62, it switches to
numpy object arrays of Python integers, so the denotation stays exact. Values are exact too wherever they are rational
(complex_rationals: integer numerators over a denominator, held the same way); an entry an irrational value reaches
(sqrt, exp, log, phase, pi or a power whose value is not rational) is a marked double (partly_exact), and the entries
beside it stay exact. The matrix is made doubles at the end, each entry the double nearest its exact value:
1e17 * A + B - 1e17 * A is B. The independent numerical reference marks those entries in Denotation.inexact.

Variables bound by a Value `sum` or `prod` get a new leading array axis, which is then reduced; variables bound by a
matrix `sum` or `dsum` are looped over in Python, one value at a time.

Conventions: mod has the sign of the divisor and e mod 0 = e; >> floors and a negative shift shifts the other way;
parity is that of |e|; a number power with a negative exponent is the fraction 1/s^-e, with 1/0 = 0, and an Index
power there is 0, the bases 1 and -1 keeping their values; s/0 = 0; sqrt is the principal root;
phase(e, m) = exp(2 pi i (e mod m)/m), reducing e mod m exactly first, and phase(e, 0) = 1; a lookup outside the
table's index type gives 0.

The evaluator counts the conventions it applies: for each site (the source location of the construct) and each
convention, the points of the evaluation at which the convention is reached and the site's path condition holds
(Denotation.hits). A path condition is the guards on the way to the site: the condition of an `if` for its branches, and
the brackets that multiply the site in one product. A shared subterm is evaluated, and counted, once for each
environment.
"""
from __future__ import annotations

import math

import numpy as np

from marble_quantum.diagnostics import number_in_message, refusal
from marble_quantum.semantics import numbers, partly_exact as P
from marble_quantum.semantics.complex_rationals import ComplexRationals
from marble_quantum.semantics.denotation_index import IndexEvaluation
from marble_quantum.semantics.matrix_traversal import Denotation, MatrixTraversal, check_inputs
from marble_quantum.semantics.denotation_value import ValueEvaluation
from marble_quantum.limits import VECTOR_LIMIT
from marble_quantum.semantics.exact import Env, decompose, float_range_refusal, map_leaves
from marble_quantum.semantics.integer_arithmetic import narrow
from marble_quantum.syntax import core as C
from marble_quantum.syntax.traversal import call, iterative
from marble_quantum.types import rtypes as R
from marble_quantum.types.program import CheckedProgram


class Evaluator(IndexEvaluation, ValueEvaluation, MatrixTraversal):
    arithmetic = P
    numbers = numbers
    as_numbers = staticmethod(ComplexRationals.of_integers)

    def __init__(self, program: CheckedProgram, params: dict, consts: dict):
        super().__init__(program, params, consts)
        self.tables = {}
        self.exact = None  # marble.evaluate's evaluator, made where a marked entry needs a decision (denotation_value)

    # ------------------------------------------------------------ setup

    @iterative
    def sum_matrices(self, matrices, count, shape):
        total = self.arithmetic.zeros(shape)
        for request in matrices:
            matrix = yield request
            total = self.arithmetic.plus(total, matrix)
        return total

    def setup(self) -> None:
        for t in self.program.tables:
            vals = [self.scalar(e, {}) for e in t.entries]
            if t.kind == 'Index':
                arr = np.array([int(v) for v in vals], dtype=object)
                arr = narrow(arr)
            else:  # each entry exact, or known only as a double
                arr = P.concatenate([P.reshape(v, (1,)) for v in vals])
            self.tables[t.name] = (R.concrete(t.index_type, self.params), t.kind, arr)

    def scalar(self, e: C.Core, env: dict):
        """e's value at these variables' values: an Index's int, or a Value (exact, or known only as a double; complex()
        gives its double)."""
        v = self.evaluate_node(e, Env(env, 0))
        if isinstance(v, (ComplexRationals, P.PartlyExact)):
            return P.reshape(v, ()) if v.size == 1 else v
        if isinstance(v, np.ndarray):
            v = v.reshape(()).item() if v.size == 1 else v
        return v

    @iterative
    def e_Scale(self, e, env):
        """s · M: the zero matrix where s is 0, exactly or a marked s the exact layer decides is 0, its conventions not
        reached (as marble.evaluate's); otherwise the product."""
        rows, columns = self.dims(e)
        s = P.reshape((yield call(self.formula, e.scalar, env)), ())
        if bool(P.is_exact_zero(s)) or (P.has_inexact(s) and bool(np.all(self._facts(e.scalar, s, env)['zero']))):
            return P.zeros((rows, columns))
        return P.times(s, (yield call(self.evaluate_node, e.matrix, env)))


    # ------------------------------------------------------------ dispatch

    @iterative
    def evaluate_node(self, e: C.Core, env: 'Env'):
        """e's value. A matrix term is evaluated once for each value of the matrix binders it reads, once at these
        parameters when it reads none: a term used twice is one node, and its value the same
        matrix. In a formula (formula()), so is a subterm with two parents."""
        if self.silent:  # a guard's condition, evaluated again for its value: counted where the product evaluates it
            if id(e) not in self.shared:
                return (yield call(getattr(self, 'e_' + type(e).__name__), e, env))
            kept = self.values.get((id(e), id(env.vars)))
            if kept is None:
                kept = self.values[id(e), id(env.vars)] = [e, env.vars, False, (yield call(getattr(self, 'e_' + type(e).__name__), e, env))]
            return kept[3]
        memo = self.memo(e) if isinstance(e, C.MATRIX_NODES) else None
        if memo is not None and id(e) in memo:
            return memo[id(e)][1]
        shared = id(e) in self.shared
        if shared:  # read once for its value, and again only for the points of the grid no path has reached it at
            kept = self.values.get((id(e), id(env.vars)))
            if kept is not None:
                fresh = np.logical_and(env.guard, np.logical_not(kept[2]))
                if np.any(fresh):
                    kept[2] = np.logical_or(kept[2], env.guard)
                    yield call(getattr(self, 'e_' + type(e).__name__), e, Env(env.vars, env.ndim, fresh))
                return kept[3]
        out = yield call(getattr(self, 'e_' + type(e).__name__), e, env)
        if memo is not None:
            memo[id(e)] = (e, out)
        if shared:
            self.values[id(e), id(env.vars)] = [e, env.vars, env.guard, out]  # kept alive: their ids stay unique
        return out

    # ------------------------------------------------------------ an expression over a grid (for the range tests)

    def grid(self, e: C.Core, var_types: dict):
        """The values of an Index or Value expression at every combination of its free variables' values, one axis
        each; a Value's as doubles."""
        names = sorted(C.free_vars(e))
        nd = len(names)
        sizes = [self.count(R.base(var_types[name])) for name in names]
        if math.prod(sizes) > VECTOR_LIMIT:
            raise refusal('fe.grid', 'grid', math.prod(sizes), VECTOR_LIMIT,
                          f'the variables of this expression take {number_in_message(math.prod(sizes))} values '
                          f'together; '
                          f'the denotation is for testing at small sizes', e)
        vars_ = {}
        for axis, (name, k) in enumerate(zip(names, sizes)):
            t = R.base(var_types[name])
            shape = [1] * nd
            shape[axis] = k
            vars_[name] = map_leaves(decompose(t, np.arange(k, dtype=np.int64), self.params),
                                      lambda a, shape=tuple(shape): a.reshape(shape))
        v = map_leaves(self.evaluate_node(e, Env(vars_, nd)), lambda x: x.doubles() if isinstance(
            x, (ComplexRationals, P.PartlyExact)) else x)  # a Value's doubles
        return map_leaves(v, lambda a: np.broadcast_to(a, tuple(sizes))) if nd else v


# ---------------------------------------------------------------- entry point

def evaluate_with_doubles(program: CheckedProgram, params: dict, consts: dict) -> Denotation:
    """The independent numerical reference, with a mark wherever a double approximation reached a cell."""
    check_inputs(program, params, consts)
    evaluator = Evaluator(program, {k: int(v) for k, v in params.items()}, consts)
    evaluator.setup()
    value = evaluator.evaluate_node(program.result, Env({}, 0))
    inexact = value.inexact if isinstance(value, P.PartlyExact) else np.zeros(value.shape, dtype=bool)
    m = np.asarray(value.doubles(), dtype=complex)
    if not np.isfinite(m).all():  # past a double's range in an inexact entry (inf − inf): no value to give
        raise float_range_refusal()
    ty = program.result_type
    return Denotation(m, R.values(ty.out, evaluator.params), R.values(ty.inp, evaluator.params), evaluator.hits, inexact)
