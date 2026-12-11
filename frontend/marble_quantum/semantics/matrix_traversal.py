"""Matrix traversal, shared formula nodes and reached conventions for both denotations.

>>> term = C.IntLit(3)
>>> shared_nodes(C.IBin('+', term, term)) == {id(term)}
True
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from marble_quantum import faults
from marble_quantum.diagnostics import MarbleError, number_in_message, refusal
from marble_quantum.limits import GRID_AXES, MAX_VALUES
from marble_quantum.semantics.exact import Env, decompose, leaves, map_leaves
from marble_quantum.semantics.denotation_matrix import MatrixEvaluation
from marble_quantum.syntax import core as C
from marble_quantum.syntax.traversal import call, iterative
from marble_quantum.types import rtypes as R


@dataclass(frozen=True)
class Denotation:
    matrix: np.ndarray
    rows: list
    columns: list
    hits: Counter = field(default_factory=Counter)  # points where a convention was reached, by (site, convention)
    inexact: np.ndarray | None = None  # marks entries approximated by the independent numerical evaluator


def shared_nodes(root: C.Core) -> set[int]:
    """The nodes of `root` with two parents or more (a node using a child twice counts twice), each node visited once."""
    parents: dict[int, int] = {}
    seen: set[int] = set()
    stack = [root]
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        for c in C.children(n):
            parents[id(c)] = parents.get(id(c), 0) + 1
            stack.append(c)
    return {k for k, count in parents.items() if count > 1}


class MatrixTraversal(MatrixEvaluation):
    def __init__(self, program, params, consts):
        self.program = program
        self.params = params
        self.consts = consts
        self.matrices = {}
        self.loops = []
        self.shared = set()
        self.values = {}
        self.hits = Counter()
        self.silent = 0

    def count(self, t):
        return R.count(t, self.params)

    @contextmanager
    def silenced(self):
        self.silent += 1
        try:
            yield
        finally:
            self.silent -= 1

    def hit(self, node: C.Core, convention: str, reached, env: 'Env') -> None:
        """Counts the points of the evaluation at which `node` reached `convention`: where the mask `reached` holds and
        so does the path condition of `env`, over the grid the environment spans."""
        span = getattr(node, 'span', None)
        if self.silent or span is None or faults.on('oracle-no-hits'):
            return
        mask = np.logical_and(reached, env.guard)
        count = int(np.count_nonzero(np.broadcast_to(mask, env.shape(mask))))
        if count:
            self.hits[span.where(), convention] += count

    def memo(self, e: C.Core) -> dict | None:
        """Where a matrix term's value is kept: with the iteration of the innermost matrix binder it reads, which fixes
        every variable it reads, or for the evaluation when it reads none."""
        free = C.free_vars(e)
        if not free:
            return self.matrices
        return next((values for var, values in reversed(self.loops) if var in free), None)

    @iterative
    def iterated(self, var: str, body: C.Core, env: 'Env', value):
        """The body's value at one value of a matrix binder, its terms that read the binder kept for this value only."""
        self.loops.append((var, {}))
        try:
            return (yield call(self.evaluate_node, body, env.bind(var, value, 0)))
        finally:
            self.loops.pop()

    @iterative
    def formula(self, e: C.Core, env: 'Env'):
        """A formula's value, each subterm with two parents evaluated once for each environment: def sq(e) = e * e
        nested k deep is 2^k nodes as a tree. The values are kept for this formula only, so that a comprehension's
        grids do not pile up."""
        saved = self.shared, self.values
        self.shared, self.values = shared_nodes(e), {}
        try:
            return (yield call(self.evaluate_node, e, env))
        finally:
            self.shared, self.values = saved

    def _product_guards(self, e):
        """The conditions of the bracket factors of `e`, including complements. Read a shared factor once."""
        seen, out, todo = set(), [], [e]
        while todo:
            x = todo.pop()
            if id(x) in seen:
                continue
            seen.add(id(x))
            guard = C.guard_condition(x)
            if guard is not None:
                out.append(guard)
                continue
            match x:
                case C.VBin('*', left, right) | C.IBin('*', left, right):
                    todo.extend((right, left))
                case _ if isinstance(x, C.INDEX_NODES + C.VALUE_NODES + C.BOOL_NODES):
                    pass
                case _:
                    raise TypeError(f'unexpected product factor {type(x).__name__}')
        return out

    @iterative
    def _guarded_by(self, others, env):
        """env under the conditions of the other factors in a product."""
        if not others:
            return env
        with self.silenced():
            for condition in others:
                env = env.guarded((yield call(self.evaluate_node, condition, env)))
        return env

    def _over(self, e, env, kind):
        """The binder of a sum or product: (its type, its number of values k, and the environment with the binder
        bound to all k values along a new leading axis, or None when that grid would exceed VECTOR_LIMIT)."""
        t = R.base(e.rtype)
        k = self.count(t)
        if k > MAX_VALUES:
            raise refusal('fe.values', 'values', k, MAX_VALUES,
                          f'this `{kind}` ranges over {number_in_message(k)} values; the denotation is for testing at '
                          f'small sizes', e)
        if env.ndim + 1 > GRID_AXES:   # a loop instead would take k ** depth steps: refused, not run
            raise refusal('fe.values', 'values', env.ndim + 1, GRID_AXES,
                          f'this `{kind}` is nested {env.ndim + 1} deep, past the {GRID_AXES} axes of the arrays the '
                          f'denotation evaluates nested sums on; the denotation is for testing at small sizes', e)
        sizes = [leaf.size for v in env.vars.values() for leaf in leaves(v) if isinstance(leaf, np.ndarray)]
        grid = max([1] + sizes)
        if k * grid > self.vector_limit():
            return t, k, None
        values = decompose(t, np.arange(k, dtype=np.int64), self.params)
        values = map_leaves(values, lambda a: a.reshape((k,) + (1,) * env.ndim))
        return t, k, env.bind(e.var, values, 1)


def _check_names(given: dict, declared: tuple, what: str) -> None:
    """error[usage] for a declared name with no value, or a value for a name that is not declared."""
    missing = [n for n in declared if n not in given]
    if missing:
        raise MarbleError('usage', f'no value given for {what}' + ('s ' if len(missing) > 1 else ' ')
                          + ', '.join(f'`{n}`' for n in missing))
    extra = sorted(set(given) - set(declared))
    if extra:
        raise MarbleError('usage', f'`{extra[0]}` is not a {what} of this program')


def check_inputs(program, params, consts):
    _check_names(params, program.parameters, 'parameter')
    program.domain().check(params)
    _check_names(consts, program.constants, 'const')
