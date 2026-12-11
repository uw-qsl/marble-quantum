"""Evaluate only reached cells, with integer grids for indices and native closed expressions for values.

>>> arithmetic = ExpressionArithmetic()
>>> arithmetic.matrix_product(arithmetic.broadcast_to(2, (1, 2)), arithmetic.broadcast_to(3, (2, 1))).item().rational()
Fraction(12, 1)
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cache
import operator
from itertools import batched
from math import prod

import numpy as np

from marble_quantum._native import math
from marble_quantum.diagnostics import MarbleError, refuse_undecided
from marble_quantum.semantics.denotation_index import IndexEvaluation
from marble_quantum.limits import VECTOR_LIMIT
from marble_quantum.semantics.exact import Env, check_bits, flat_index, map_leaves, stacked
from marble_quantum.semantics.integer_arithmetic import magnitude, narrow, select, times, too_big
from marble_quantum.semantics.matrix_traversal import Denotation, MatrixTraversal, check_inputs
from marble_quantum.syntax import ast as A, core as C, tree
from marble_quantum.syntax.traversal import call, gather, iterative
from marble_quantum.types import rtypes as R
from marble_quantum.types.size_world import raised


def each(function, *operands, outputs=1):
    """Apply a scalar operation over broadcast grids. Equal inputs at this operation share a result."""
    if not any(isinstance(value, np.ndarray) for value in operands):
        return function(*operands)
    return np.frompyfunc(cache(function), len(operands), outputs)(*operands)


def choose(mask, yes, no):
    if np.ndim(mask) == 0:
        return yes if mask else no
    if too_big(yes) or too_big(no):
        return select(mask, yes, no)  # mixing signed and unsigned integer arms would promote both to binary64
    return np.where(mask, yes, no)


def reached(value, mask):
    """Fill unused lanes from one reached point. Arithmetic, including decisions, then sees only reached inputs."""
    if np.ndim(mask) == 0 or not isinstance(value, np.ndarray):
        return value
    shape = np.broadcast_shapes(value.shape, mask.shape)
    active = np.broadcast_to(mask, shape)
    grid = np.broadcast_to(value, shape)
    return np.where(active, grid, grid.flat[active.argmax()])


def raise_evaluation_error(error, node):
    """Keep the native decision or budget field and place it at the expression that needed it."""
    failure = error.args[0]
    if failure.kind == 'undecided':
        diagnostic = refuse_undecided(failure.site, failure.message.removesuffix(' [undecided]'), node)
    else:
        try:
            raised(failure, node)
        except MarbleError as refusal:
            diagnostic = refusal
    advice = ('simplify the expression that requires this exact decision' if failure.kind == 'undecided'
              else 'try a smaller size or simplify the expression')
    diagnostic.helps += (advice,)
    raise diagnostic from None


@tree.on_node
def embeds_index_power(node):
    """Whether forming this index as a value can keep an integer power open."""
    match node:
        case C.IPow():
            return True
        case C.IBin(op, left, right) if op in ('+', '-', '*'):
            return (yield call(embeds_index_power, left)) or (yield call(embeds_index_power, right))
        case C.INeg(operand):
            return (yield call(embeds_index_power, operand))
        case (C.Var() | C.IntLit() | C.Param() | C.IBin() | C.Parity() | C.Proj() |
              C.ILookup() | C.ISum() | C.IProd() | C.Bracket() | C.If()):
            return False
        case _:
            raise TypeError(f'unexpected scalar index {type(node).__name__}')


class ExpressionArithmetic:
    """Scalar operations lift to object arrays, including NumPy's matrix and Kronecker products."""
    def __init__(self):
        self.arena = math.ExactExpressions()
        self.number = cache(self.arena.number)
        self.zero = self.number(0)
        self.one = self.number(1)

    def numbers(self, values):
        return each(lambda v: v if isinstance(v, math.ExactExpression) else self.number(v), values)

    @staticmethod
    def is_value(value):
        item = value.flat[0] if isinstance(value, np.ndarray) and value.size else value
        return isinstance(item, math.ExactExpression)

    def is_zero(self, value):
        return each(lambda v: math.require_decision(v.is_zero()), self.numbers(value))

    def is_exact_zero(self, value):
        return each(lambda v: v.is_zero() == math.Tri.true_, self.numbers(value))

    def floor_of_real(self, value, node=None):
        return narrow(each(lambda v: v.floor_of_real(), value)) if self.is_value(value) else value

    def compare(self, a, b, op, node=None):
        def compare(x, y):
            if op == '==':
                return math.require_decision(x.equals(y))
            return math.require_decision(x.real_less(y)) if op == '<' else not math.require_decision(y.real_less(x))
        result = each(compare, self.numbers(a), self.numbers(b))
        return np.asarray(result, dtype=bool) if np.ndim(result) else bool(result)

    def quotient(self, a, b, node=None):
        return each(operator.truediv, self.numbers(a), self.numbers(b))

    plus = staticmethod(lambda a, b: each(operator.add, a, b))
    times = staticmethod(lambda a, b: each(operator.mul, a, b))
    reshape = staticmethod(np.reshape)

    def broadcast_to(self, value, shape):
        return np.broadcast_to(self.numbers(value), shape)

    transposed = staticmethod(np.transpose)
    conjugated = staticmethod(np.conjugate)

    def matrix_product(self, left, right):
        rows = self.arena.matrix_product(left.tolist(), right.tolist())
        shape = left.shape[0], right.shape[1]
        entries = (entry for row in rows for entry in row)
        return np.fromiter(entries, dtype=object, count=shape[0] * shape[1]).reshape(shape)

    @iterative
    def sum_grids(self, grids, count, shape):
        """One native n-ary sum per distinct column of summands. Chunk a binder that exceeds the grid limit."""
        if count == 0:
            return self.zeros(shape)
        capacity = max(2, VECTOR_LIMIT // max(1, prod(shape)))
        if count > capacity:
            partials = (call(self.sum_grids, group, len(group), shape) for group in batched(grids, capacity))
            return (yield call(self.sum_grids, partials, (count + capacity - 1) // capacity, shape))
        summands = np.broadcast_arrays(*(yield from gather(grids)))
        if summands[0].ndim == 0:
            return self.arena.sum(tuple(value.item() for value in summands))
        total = cache(self.arena.sum)
        sums = (total(entries) for entries in zip(*(value.flat for value in summands)))
        return np.fromiter(sums, dtype=object, count=summands[0].size).reshape(summands[0].shape)

    kron = staticmethod(np.kron)

    def zeros(self, shape):
        return np.full(shape, self.zero, dtype=object)

    def block_diagonal(self, blocks, rows, columns):
        matrix = self.zeros((rows, columns))
        row = col = 0
        for block in blocks:
            height, width = block.shape
            matrix[row:row + height, col:col + width] = block
            row += height
            col += width
        return matrix


@dataclass
class EvaluatedPoints:
    variables: dict  # retain the environment whose identity keys this entry
    available: object
    counted: object
    value: object


class ExactEvaluation(IndexEvaluation, MatrixTraversal):
    vector_limit = staticmethod(lambda: VECTOR_LIMIT)

    def __init__(self, program, params, consts):
        super().__init__(program, params, consts)
        self.arithmetic = self.numbers = ExpressionArithmetic()
        self.as_numbers = self.arithmetic.numbers
        self.zero = self.arithmetic.zero
        self.one = self.arithmetic.one
        self.arena = self.arithmetic.arena
        self.tables = {table.name: (R.concrete(table.index_type, params), table) for table in program.tables}
        self.entries = {}
        self.counted_entries = set()
        self.constants = {}

    def constant(self, value):
        # CLI parts already are fractions. For Python numeric inputs Fraction preserves their exact binary value. A
        # closed number expression (a Python program's Number) is its exact value, made in this arena.
        if isinstance(value, A.Node):
            from marble_quantum.python.exact_expressions import native_of
            return native_of(value, self.arena)
        if isinstance(value, tuple):
            real, imaginary = value
        elif hasattr(value, 'real_numerator'):
            real = Fraction(value.real_numerator, value.denominator)
            imaginary = Fraction(value.imaginary_numerator, value.denominator)
        else:
            real, imaginary = getattr(value, 'real', value), getattr(value, 'imag', 0)
        try:
            return self.arithmetic.number(Fraction(real)) + self.arithmetic.number(Fraction(imaginary)) * self.arena.imag()
        except (ValueError, OverflowError):
            raise MarbleError('usage', 'supply a finite real or complex constant') from None

    @iterative
    def evaluate_node(self, node, env, *, embed_index=False):
        if isinstance(node, C.MATRIX_NODES):
            memo = self.memo(node)
            if memo is None:
                return (yield call(self.compute, node, env))
            if id(node) not in memo:
                memo[id(node)] = yield call(self.compute, node, env)
            return memo[id(node)]
        if env.guard is not True and not np.any(env.guard):
            return self.zero if isinstance(node.ty, C.ValueT) else 0
        compute = self.embedded if embed_index else self.compute
        if id(node) not in self.shared:
            value = yield call(compute, node, env)
            return value if env.guard is True else map_leaves(value, lambda part: reached(part, env.guard))
        key = id(node), id(env.vars), embed_index
        previous = self.values.get(key)
        fresh = env.guard
        if previous is not None:
            seen = previous.available if self.silent else previous.counted
            fresh = np.logical_and(env.guard, np.logical_not(seen))
            if not np.any(fresh):
                return map_leaves(previous.value, lambda v: reached(v, env.guard))
        value = yield call(compute, node, Env(env.vars, env.ndim, fresh))
        if previous is None:
            self.values[key] = EvaluatedPoints(env.vars, fresh, False if self.silent else fresh, value)
        else:
            def merge(new, old):
                if isinstance(new, tuple):
                    return tuple((yield from gather((call(merge, a, b) for a, b in zip(new, old)))))
                return choose(fresh, new, old)
            previous.value = yield call(merge, value, previous.value)
            previous.available = np.logical_or(previous.available, fresh)
            if not self.silent:
                previous.counted = np.logical_or(previous.counted, fresh)
            value = previous.value
        return map_leaves(value, lambda v: reached(v, env.guard))

    @iterative
    def compute(self, node, env):
        handler = getattr(self, 'e_' + type(node).__name__, None)
        if handler is None:
            raise TypeError(f'no exact evaluation for {type(node).__name__}')
        try:
            return (yield call(handler, node, env))
        except math.EvaluationError as error:
            raise_evaluation_error(error, node)

    def e_DecLit(self, node, env):
        return self.arithmetic.number(node.value)

    def e_Im(self, node, env):
        return self.arena.imag()

    def e_Pi(self, node, env):
        return self.arena.pi()

    def e_Const(self, node, env):
        if node.name not in self.constants:
            self.constants[node.name] = self.constant(self.consts[node.name])
        return self.constants[node.name]

    @iterative
    def e_Bracket(self, node, env):
        value = yield call(self.evaluate_node, node.cond, env)
        if isinstance(node.ty, C.IndexT):
            return np.asarray(value, dtype=np.int64) if np.ndim(value) else int(value)
        return choose(value, self.one, self.zero)

    @iterative
    def e_Conv(self, node, env):
        return (yield call(self.index_as_value, node.operand, env))

    @iterative
    def index_as_value(self, node, env):
        if (yield call(embeds_index_power, node)):
            return (yield call(self.evaluate_node, node, env, embed_index=True))
        return self.as_numbers((yield call(self.evaluate_node, node, env)))

    @iterative
    def embedded(self, node, env):
        # Only an index needed as an integer must materialize its powers.
        match node:
            case C.IPow(base, exponent):
                k = yield call(self.evaluate_node, exponent, env)
                b = yield call(self.index_as_value, base, env)
                def power(value, integer):
                    if integer < 0 and not (math.require_decision(value.equals(self.one)) or math.require_decision(value.equals(-self.one))):
                        return self.zero
                    return value.power(self.arithmetic.number(integer))
                unusual = each(lambda value, integer: integer < 0 and not (
                    math.require_decision(value.equals(self.one)) or math.require_decision(value.equals(-self.one))), b, k)
                self.hit(node, 'negative-index-power', unusual, env)
                return each(power, b, k)
            case C.IBin(op, left, right) if op in ('+', '-', '*'):
                return (yield call(self.binary, node, env, self.index_as_value))
            case C.INeg(operand):
                return -(yield call(self.index_as_value, operand, env))
            case _:
                raise TypeError(f'unexpected embedded index power in {type(node).__name__}')

    @iterative
    def e_If(self, node, env):
        condition = yield call(self.evaluate_node, node.cond, env)
        then = yield call(self.evaluate_node, node.then, env.guarded(condition))
        otherwise = yield call(self.evaluate_node, node.else_, env.guarded(np.logical_not(condition)))
        if isinstance(node.ty, C.ValueT):
            return choose(condition, self.as_numbers(then), self.as_numbers(otherwise))
        return select(condition, then, otherwise)

    @iterative
    def e_And(self, node, env):
        left = yield call(self.evaluate_node, node.left, env)
        return np.logical_and(left, (yield call(self.evaluate_node, node.right, env.guarded(left))))

    @iterative
    def e_Or(self, node, env):
        left = yield call(self.evaluate_node, node.left, env)
        return np.logical_or(left, (yield call(self.evaluate_node, node.right, env.guarded(np.logical_not(left)))))

    @iterative
    def e_IBin(self, node, env):
        if node.op != '*':
            return (yield call(super().e_IBin, node, env))
        left, right, active = yield call(self.factors, node, env, self.evaluate_node)
        # Both factors are integers; avoid int64 overflow before narrowing.
        value = times(left, right)
        check_bits(magnitude(value).bit_length(), node)
        return select(active, value, 0)

    @iterative
    def factors(self, node, env, read):
        left_env = yield call(self._guarded_by, self._product_guards(node.right), env)
        left = yield call(read, node.left, left_env)
        right_env = yield call(self._guarded_by, self._product_guards(node.left), env)
        zero = self.arithmetic.is_exact_zero(left) if self.numbers.is_value(left) else np.equal(left, 0)
        right_env = right_env.guarded(np.logical_not(zero))
        return left, (yield call(read, node.right, right_env)), np.logical_and(left_env.guard, right_env.guard)

    @iterative
    def binary(self, node, env, read):
        if node.op == '*':
            left, right, active = yield call(self.factors, node, env, read)
            return choose(active, self.arithmetic.times(self.as_numbers(left), self.as_numbers(right)), self.zero)
        left = self.as_numbers((yield call(read, node.left, env)))
        right_env = (yield call(self._guarded_by, self._product_guards(node.left), env)) if node.op == '/' else env
        right = self.as_numbers((yield call(read, node.right, right_env)))
        if node.op in ('+', '-'):
            return each(operator.add if node.op == '+' else operator.sub, left, right)
        zero = self.numbers.is_zero(right)
        self.hit(node, 'mod-zero' if node.op == 'mod' else 'zero-denominator', zero, right_env)
        quotient = choose(zero, self.zero, self.numbers.quotient(left, right))
        if node.op == 'mod':
            return left - right * self.as_numbers(self.numbers.floor_of_real(quotient))
        return quotient

    @iterative
    def e_VBin(self, node, env):
        return (yield call(self.binary, node, env, self.evaluate_node))

    def counted_quotient(self, node, convention, a, b, env):
        """a / b as numbers for an Index operation (div), the convention s / 0 = 0 counted where b is 0."""
        self.hit(node, convention, self.numbers.is_zero(b), env)
        return self.numbers.quotient(a, b, node)

    @iterative
    def e_VPow(self, node, env):
        base = self.as_numbers((yield call(self.evaluate_node, node.base, env)))
        exponent = self.as_numbers((yield call(self.evaluate_node, node.exp, env)))

        def power(value, power_by):
            # A nonnegative real power includes its total value at zero, also x^0 = 1 for every x.
            rational = power_by.rational()
            if rational is not None and rational >= 0:
                return value.power(power_by), False
            base_zero = value.is_zero()
            if base_zero == math.Tri.false_:
                return value.power(power_by), False
            exponent_zero = power_by.is_zero()
            if exponent_zero == math.Tri.true_:
                return self.one, False
            if base_zero == math.Tri.unknown and self.zero.real_less(power_by) == math.Tri.true_:
                return value.power(power_by), False  # positive real part: zero is a continuous value here
            math.require_decision(base_zero)
            math.require_decision(exponent_zero)
            return self.zero, math.require_decision(power_by.real_less(self.zero))

        values, negative_at_zero = each(power, base, exponent, outputs=2)
        self.hit(node, 'zero-base-negative-power', negative_at_zero, env)
        return values

    @iterative
    def e_VNeg(self, node, env):
        return -self.as_numbers((yield call(self.evaluate_node, node.operand, env)))

    @iterative
    def e_Sqrt(self, node, env):
        return each(math.ExactExpression.sqrt, self.as_numbers((yield call(self.evaluate_node, node.operand, env))))

    @iterative
    def e_Exp(self, node, env):
        return each(math.ExactExpression.exp, self.as_numbers((yield call(self.evaluate_node, node.operand, env))))

    @iterative
    def e_Conj(self, node, env):
        return each(math.ExactExpression.conjugate, self.as_numbers((yield call(self.evaluate_node, node.operand, env))))

    @iterative
    def e_Log(self, node, env):
        operand = self.as_numbers((yield call(self.evaluate_node, node.operand, env)))
        zero = self.numbers.is_zero(operand)
        self.hit(node, 'log-zero', zero, env)
        return choose(zero, self.zero, each(math.ExactExpression.log, operand))

    @iterative
    def e_Phase(self, node, env):
        a, m = (yield call(self.evaluate_node, node.e, env)), (yield call(self.evaluate_node, node.m, env))
        self.hit(node, 'phase-zero', self.numbers.is_zero(m), env)
        def phase(turns):
            rational = turns.rational()
            if rational is not None:
                return self.arena.root(rational)
            return (self.arithmetic.number(2) * self.arena.pi() * self.arena.imag() * turns).exp()
        return each(phase, self.numbers.quotient(a, m))

    def lookup(self, table, index, default, node, env):
        shape, declaration = self.tables[table]
        def subscript(value):
            integer = value.as_integer()
            return -1 if integer is None else integer
        index = map_leaves(index, lambda v: each(subscript, v) if self.numbers.is_value(v) else v)
        valid, offsets = flat_index(shape, index)
        self.hit(node, 'lookup-outside', np.logical_not(valid), env)
        def entry(ok, offset):
            if not ok:
                return default
            key = table, int(offset)
            if key not in self.entries or (not self.silent and key not in self.counted_entries):
                self.entries[key] = self.formula(declaration.entries[int(offset)], Env({}, 0))
                if not self.silent:
                    self.counted_entries.add(key)
            return self.entries[key]
        value = each(entry, valid, offsets)
        return narrow(value) if declaration.kind == 'Index' else self.as_numbers(value)

    @iterative
    def e_VLookup(self, node, env):
        return self.lookup(node.table, (yield call(self.evaluate_node, node.index, env)), self.zero, node, env)

    @iterative
    def reduce_values(self, node, env, product):
        kind = 'prod' if product else 'sum'
        register, count, inner = self._over(node, env, kind)
        if inner is not None:
            body = np.asarray(self.as_numbers((yield call(self.evaluate_node, node.body, inner))), dtype=object)
            values = (call(np.asarray, v) for v in stacked(body, count, env.ndim))
        else:
            @iterative
            def term(value):
                return self.as_numbers((yield call(self.evaluate_node, node.body, env.bind(node.var, value, 0))))
            values = (call(term, v) for v in R.values(register, self.params))
        if not product:
            return (yield call(self.arithmetic.sum_grids, values, count, env.shape()))
        total = self.one
        for request in values:
            value = yield request
            total = self.arithmetic.times(total, value)
        return total

    @iterative
    def sum_matrices(self, matrices, count, shape):
        return (yield call(self.arithmetic.sum_grids, matrices, count, shape))

    @iterative
    def e_VSum(self, node, env):
        return (yield call(self.reduce_values, node, env, False))

    @iterative
    def e_VProd(self, node, env):
        return (yield call(self.reduce_values, node, env, True))


def evaluate(program, params, consts):
    check_inputs(program, params, consts)
    evaluator = ExactEvaluation(program, params, consts)
    matrix = evaluator.evaluate_node(program.result, Env({}, 0))
    ty = program.result_type
    return Denotation(matrix, R.values(ty.out, params), R.values(ty.inp, params), evaluator.hits)
