"""The typing rules of the operators: the overloaded + - * ^ and unary minus are resolved from the
operands' types, matrix notation is expanded (M1 - M2 is M1 + (-1) * M2, -M is (-1) * M, M * s is s * M), and conj of
a matrix is transpose(M').

The promotion rule: an Index is promoted to a Value, and a Value never becomes an Index or a Bool, so the integer
operations, the comparisons and a table's index take Indices. `b ^ e` is the integer power (IPow) where its base is an
integer and its exponent a natural, by its form or decided on the domain, or its base is 1 or -1, or a position needs
an Index; any other power is the number power (VPow), 2^(-k) the fraction 1/2^k. What is an integer by its form, with
no datum in it, is an Index where one is needed (as_index), and only there: elsewhere it keeps the form its
constructions read.
"""
from __future__ import annotations

from marble_quantum._native import compiler
from marble_quantum.diagnostics import error_at, number_in_message
from marble_quantum.syntax import ast
from marble_quantum.syntax import core, tree
from marble_quantum.syntax.core import BOOL, SCALAR_INDEX, VALUE, IndexT, MatT, ValueT
from marble_quantum.syntax.traversal import call, iterative, visit_all
from marble_quantum.types import rtypes as register_types
from marble_quantum.types.program import (boolean_hint, describe, is_scalar_index, equality_denominator, numeric, round_down, matrix_type_text)


GIVEN_HELP = ('a size given through a definition\'s argument is a parameter, and two sizes are one type only when they are\n'
              'the same expression of the parameters: give both sizes the same way, or use --fixed-sizes to compile\n'
              'one matrix of fixed size')


def unit(base: core.Core) -> bool:
    """The literal 1 or -1: each of its integer powers is an integer, at a negative exponent too."""
    if isinstance(base, core.INeg):
        base = base.operand
    return isinstance(base, core.IntLit) and base.value == 1


# Core node classes have separate constructors for Index and Value results. The compiler
# supplies the set whose numeric operands determine whether an Index reading exists, by the names of its operations.
_INDEX_OPERATIONS = frozenset(compiler.index_preserving_operations)
_OPERATION = {core.VNeg: 'neg', core.If: 'conditional', core.VSum: 'sum', core.VProd: 'prod'}
_BINARY = {'+': 'add', '-': 'sub', '*': 'mul', '/': 'quotient'}


class Operators:
    """Operator rules of the Checker (check.py). Uses self.check_expression, self.make_node, self.value, self.as_index, self.scalar_index,
    self.check_boolean and self.expanded."""

    @iterative
    def read_as_index(self, node: core.Core) -> core.Core:
        """node as an Index where it is an integer by its form, with no datum in it, else node as it is: a bracket is 0
        or 1, and an `if`, the ring operations, a sum, a product and a power of integers are integers. A position asks
        for it, through self.as_index; a Value position keeps the number power, whose negative exponents are its
        fractions."""
        at = {**core.at(node), 'ty': SCALAR_INDEX}
        if isinstance(node, core.Conv):
            return node.operand
        if isinstance(node, core.Bracket):
            return core.Bracket(node.cond, **at)
        if isinstance(node, core.VPow):
            base, exp = (yield call(self.as_index, node.base)), (yield call(self.as_index, node.exp))
            if is_scalar_index(base.ty) and is_scalar_index(exp.ty):
                return core.IPow(self.compiler_index(base), self.compiler_index(exp), **at)
            return node
        operation = _BINARY.get(node.op) if isinstance(node, core.VBin) else _OPERATION.get(type(node))
        if operation not in _INDEX_OPERATIONS:
            return node
        if isinstance(node, core.VNeg):
            operand = yield call(self.as_index, node.operand)
            return core.INeg(operand, **at) if is_scalar_index(operand.ty) else node
        if isinstance(node, core.VBin):
            left, right = (yield call(self.as_index, node.left)), (yield call(self.as_index, node.right))
            return core.IBin(node.op, left, right, **at) if is_scalar_index(left.ty) and is_scalar_index(right.ty) else node
        if isinstance(node, core.If):
            then, else_ = (yield call(self.as_index, node.then)), (yield call(self.as_index, node.else_))
            return core.If(node.cond, then, else_, **at) if is_scalar_index(then.ty) and is_scalar_index(else_.ty) else node
        if isinstance(node, (core.VSum, core.VProd)):
            body = yield call(self.as_index, node.body)
            index_cls = core.ISum if isinstance(node, core.VSum) else core.IProd
            return index_cls(node.var, node.rtype, body, **at) if is_scalar_index(body.ty) else node
        return node

    @iterative
    def read_holds_a_bracket(self, e: core.Core) -> bool:
        """Whether e holds a bracket or an `if`, a subset's guard included: the compiler sorts a formula by its form,
        and these are numbers there. Anything above them may be one too (FormulaOps.def), so nothing here copies its
        rows: (e) div 1 is e. Through self.holds_a_bracket, each node read once."""
        if isinstance(e, (core.Bracket, core.If)) or (isinstance(e, (core.ISum, core.IProd)) and register_types.has_subset(e.rtype)):
            return True
        for child in core.children(e):
            if (yield call(self.holds_a_bracket, child)):
                return True
        return False

    def compiler_index(self, node: core.Core) -> core.Core:
        """node, an Index, where the compiler must read an integer (a power's operand, a tuple's item, a table's
        entry). The compiler sorts a formula by its form, and a bracket and an `if` are numbers there, so a power of
        one would be a number power, 2^([b] - 1) its fraction: (e) div 1 says it is an integer, and is e."""
        if not self.holds_a_bracket(node):
            return node
        at = {**core.at(node), 'ty': SCALAR_INDEX}
        return core.IBin('div', node, core.IntLit(1, **at), **at)

    @iterative
    def check_BinOp(self, expression: ast.BinOp, scope) -> core.Core:
        left, right = (yield call(self.check_expression, expression.left, scope)), (yield call(self.check_expression, expression.right, scope))
        left_type, right_type, operator = left.ty, right.ty, expression.op
        if operator in ('div', 'mod', 'xor', '&', '>>', '<<'):
            left = self.scalar_index(left, f'the left operand of `{operator}`', round_down(left))
            right = self.scalar_index(right, f'the right operand of `{operator}`', round_down(right) if operator in ('xor', '&') else '')
            return self.make_node(core.IBin, expression, SCALAR_INDEX, operator, left, right)
        if operator == '@':
            if not (isinstance(left_type, MatT) and isinstance(right_type, MatT)):
                bad = left if not isinstance(left_type, MatT) else right
                raise error_at('type', f'`@` multiplies matrices, but an operand is a {describe(bad.ty)}', bad)
            if not register_types.types_equal(left_type.inp, right_type.out):
                raise error_at('type', f'matrix product of `{matrix_type_text(left_type)}` and `{matrix_type_text(right_type)}`: the column type '
                                       f'`{register_types.show_in_message(left_type.inp)}` of the left factor differs from the row type '
                                       f'`{register_types.show_in_message(right_type.out)}` of the right factor', expression, **self.given_notes(left_type.inp, right_type.out))
            return self.make_node(core.MatMul, expression, MatT(left_type.out, right_type.inp), left, right)
        if operator == '^':
            if not numeric(left_type):
                raise error_at('type', f'the base of `^` must be a number, but it is a {describe(left_type)}', left)
            right = self.number(right, 'the exponent of `^`')
            if is_scalar_index(left_type) and is_scalar_index(right.ty) and (self.natural(right) or unit(left)):
                return self.make_node(core.IPow, expression, SCALAR_INDEX, self.compiler_index(left), self.compiler_index(right))
            return self.make_node(core.VPow, expression, VALUE, self.value(left, 'the base of `^`'), right)
        if operator == '/':
            if isinstance(left_type, MatT) or isinstance(right_type, MatT):
                raise error_at('type', '`/` divides Values; to scale a matrix, multiply it by a Value', expression)
            return self.make_node(core.VBin, expression, VALUE, '/', self.value(left, 'the left operand of `/`'),
                           self.value(right, 'the right operand of `/`'))
        # + - *
        if isinstance(left_type, MatT) or isinstance(right_type, MatT):
            return self.matrix_arithmetic(expression, left, right)
        if is_scalar_index(left_type) and is_scalar_index(right_type):
            return self.make_node(core.IBin, expression, SCALAR_INDEX, operator, left, right)
        if (isinstance(left_type, ValueT) or isinstance(right_type, ValueT)) and numeric(left_type) and numeric(right_type):
            return self.make_node(core.VBin, expression, VALUE, operator, self.value(left, f'the left operand of `{operator}`'),
                           self.value(right, f'the right operand of `{operator}`'))
        bad = left if not numeric(left_type) or (isinstance(left_type, IndexT) and left_type.shape != register_types.SCALAR) else right
        raise error_at('type', f'`{operator}` needs scalar Index or Value operands, but got a {describe(left_type)} and a '
                               f'{describe(right_type)}', bad if bad.ty is not None else expression)

    def given_notes(self, *types) -> dict:
        """error_at's notes and help for a mismatch of matrix types with a parameter whose size the program gives
        (marble.expand.given): where each was given, since it equals no other parameter or number as a type, even one
        equal at the given sizes (`Add(8)` and `Range 8`, or `Add(2)` and a definition's `Range (M + 1)` at M = 1)."""
        given = self.expanded.given if self.expanded is not None else {}
        names = frozenset().union(*(a.size.free_parameters() for t in types for a in register_types.axes(t)))
        notes = tuple(f'`{p}` is a parameter: {g.where()} gives its size, {number_in_message(g.value)}, through a '
                      f'definition\'s argument'
                      for p, g in given.items() if p in names)
        return {'notes': notes, 'helps': (GIVEN_HELP,)} if notes else {}

    def matrix_arithmetic(self, expression: ast.BinOp, left: core.Core, right: core.Core) -> core.Core:
        left_type, right_type, operator = left.ty, right.ty, expression.op
        if operator in ('+', '-'):
            if not (isinstance(left_type, MatT) and isinstance(right_type, MatT)):
                raise error_at('type', f'`{operator}` with a matrix needs two matrices, but got a {describe(left_type)} and a '
                                       f'{describe(right_type)}', expression)
            if not (register_types.types_equal(left_type.out, right_type.out) and register_types.types_equal(left_type.inp, right_type.inp)):
                verb = 'sum' if operator == '+' else 'difference'
                raise error_at('type', f'matrix {verb} needs operands of the same type: `{matrix_type_text(left_type)}` and '
                                       f'`{matrix_type_text(right_type)}`', expression, **self.given_notes(left_type.out, left_type.inp, right_type.out, right_type.inp))
            if operator == '-':
                right = self.minus_one_times(right, expression)
            return self.make_node(core.MAdd, expression, left_type, left, right)
        # *: a scalar multiple, in either order
        if isinstance(left_type, MatT) and isinstance(right_type, MatT):
            raise error_at('type', '`*` cannot multiply two matrices; the matrix product is written `@`', expression)
        m, s = (left, right) if isinstance(left_type, MatT) else (right, left)
        s = self.value(s, 'the scalar of a scalar multiple')
        return self.make_node(core.Scale, expression, m.ty, s, m)

    def minus_one_times(self, m: core.Core, e) -> core.Core:
        one = core.IntLit(1, **core.at(e), ty=SCALAR_INDEX)
        s = core.Conv(core.INeg(one, **core.at(e), ty=SCALAR_INDEX), **core.at(e), ty=VALUE)
        return core.Scale(s, m, **core.at(e), ty=m.ty)

    @iterative
    def check_Kron(self, e: ast.Kron, scope) -> core.Core:
        factors = tuple((yield from visit_all(self.check_expression, e.factors, scope)))
        for f in factors:
            if not isinstance(f.ty, MatT):
                raise error_at('type', f'`kron` takes matrices, but a factor is a {describe(f.ty)}', f)
        ty = MatT(register_types.flat(*(f.ty.out for f in factors)), register_types.flat(*(f.ty.inp for f in factors)))
        return self.make_node(core.Kron, e, ty, factors)

    @iterative
    def check_Neg(self, expression: ast.Neg, scope) -> core.Core:
        operand = yield call(self.check_expression, expression.operand, scope)
        if is_scalar_index(operand.ty):
            return self.make_node(core.INeg, expression, SCALAR_INDEX, operand)
        if isinstance(operand.ty, ValueT):
            return self.make_node(core.VNeg, expression, VALUE, operand)
        if isinstance(operand.ty, MatT):
            return self.minus_one_times(operand, expression)
        raise error_at('type', f'unary `-` needs a scalar Index, a Value or a matrix, but got a {describe(operand.ty)}', operand)

    @iterative
    def check_Compare(self, comparison: ast.Compare, scope) -> core.Core:
        left, right = (yield call(self.check_expression, comparison.left, scope)), (yield call(self.check_expression, comparison.right, scope))
        for side, x in (('left', left), ('right', right)):
            if not (isinstance(x.ty, IndexT) or isinstance(x.ty, ValueT)):
                raise error_at('type', f'`{comparison.op}` compares Indices or Index tuples, but its {side} operand is a '
                                       f'{describe(x.ty)}{boolean_hint(x)}', x)
        if comparison.op == '==':
            left, right = (yield call(self.as_index, left)), (yield call(self.as_index, right))
            for is_left, operand in ((True, left), (False, right)):
                error = compiler.equality_operand_error(isinstance(operand.ty, IndexT), is_left, equality_denominator(operand))
                if error:
                    raise error_at('type', error, operand)
            if not tree.equal_fields(left.ty.shape, right.ty.shape):
                raise error_at('type', f'equality needs operands of the same shape: {describe(left.ty)} and '
                                       f'{describe(right.ty)}', comparison)
            return self.make_node(core.Eq, comparison, BOOL, left, right)
        left = self.scalar_index(left, f'the left operand of `{comparison.op}`')
        right = self.scalar_index(right, f'the right operand of `{comparison.op}`')
        return self.make_node(core.Lt if comparison.op == '<' else core.Le, comparison, BOOL, left, right)

    @iterative
    def check_And(self, e, scope):
        return self.make_node(core.And, e, BOOL, (yield call(self.check_boolean, e.left, scope, 'an operand of `and`')),
                       (yield call(self.check_boolean, e.right, scope, 'an operand of `and`')))

    @iterative
    def check_Or(self, e, scope):
        return self.make_node(core.Or, e, BOOL, (yield call(self.check_boolean, e.left, scope, 'an operand of `or`')),
                       (yield call(self.check_boolean, e.right, scope, 'an operand of `or`')))

    @iterative
    def check_Not(self, e, scope):
        return self.make_node(core.Not, e, BOOL, (yield call(self.check_boolean, e.operand, scope, 'the operand of `not`')))

    @iterative
    def check_If(self, e: ast.If, scope) -> core.Core:
        cond = yield call(self.check_boolean, e.cond, scope, 'the condition of `if`')
        then = self.value((yield call(self.check_expression, e.then, scope)), 'the `then` branch of `if`')
        else_ = self.value((yield call(self.check_expression, e.else_, scope)), 'the `else` branch of `if`')
        return self.make_node(core.If, e, VALUE, cond, then, else_)

    @iterative
    def check_Bracket(self, e: ast.Bracket, scope) -> core.Core:
        return self.make_node(core.Bracket, e, VALUE, (yield call(self.check_boolean, e.cond, scope, 'the inside of a bracket [b]')))

    @iterative
    def check_Builtin(self, expression: ast.Builtin, scope) -> core.Core:
        args = yield from visit_all(self.check_expression, expression.args, scope)
        if expression.fn == 'parity':
            return self.make_node(core.Parity, expression, SCALAR_INDEX, self.scalar_index(args[0], 'the argument of `parity`',
                                                                       round_down(args[0])))
        if expression.fn == 'phase':
            return self.make_node(core.Phase, expression, VALUE, self.number(args[0], 'the first argument of `phase`'),
                           self.number(args[1], 'the modulus of `phase`'))
        if expression.fn == 'transpose':
            matrix = args[0]
            if not isinstance(matrix.ty, MatT):
                raise error_at('type', f'`transpose` takes a matrix, but this is a {describe(matrix.ty)}', matrix)
            return self.make_node(core.Transpose, expression, MatT(matrix.ty.inp, matrix.ty.out), matrix)
        if expression.fn == 'conj' and isinstance(args[0].ty, MatT):
            # conj(M) is notation for transpose(M'), expanded here once M is known to be a matrix
            matrix = args[0]
            adj = core.Adjoint(matrix, **core.at(expression), ty=MatT(matrix.ty.inp, matrix.ty.out))
            return self.make_node(core.Transpose, expression, matrix.ty, adj)
        cls = {'sqrt': core.Sqrt, 'exp': core.Exp, 'log': core.Log, 'conj': core.Conj}[expression.fn]
        return self.make_node(cls, expression, VALUE, self.value(args[0], f'the argument of `{expression.fn}`'))

    @iterative
    def check_Adjoint(self, e: ast.Adjoint, scope) -> core.Core:
        m = yield call(self.check_expression, e.operand, scope)
        if not isinstance(m.ty, MatT):
            raise error_at('type', f"the adjoint `'` applies to matrices, but this is a {describe(m.ty)}", m)
        return self.make_node(core.Adjoint, e, MatT(m.ty.inp, m.ty.out), m)
