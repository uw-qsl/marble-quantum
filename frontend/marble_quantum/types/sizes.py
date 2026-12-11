"""Sizes from a program's expressions, their equality, and sizes as text.

A size is built from integer literals and parameters with +, -, * and c^m, where c is an integer literal or a
parameter and the exponent m is a polynomial (a power in it has a whole-number literal exponent); and s^k, a size to a
whole-number literal power (for example (n - 1)^3 + 1). Its canonical form is marble_math's (marble.types.size): each
c^m with a literal c = prod p_k^a_k is prod p_k^(a_k m), and the rest expanded, parameters being natural numbers. Two
sizes are equal when their canonical forms are, or when the decider proves them equal on the domain learned so far. A
size that is a power of a sum is printed as written (`Size.shown`), because its expansion can be far longer than the
program's text, and marble_math refuses a power of more than Budget::nodes terms.

The domain the sizes imply is in marble.types.domain.
A World owns the marble_math contexts for size arithmetic (marble.types.size_world).
"""
from __future__ import annotations

from dataclasses import dataclass

from marble_quantum.diagnostics import MarbleError, error_at, number_in_message, shorten_long_numbers
from marble_quantum.syntax import ast
from marble_quantum.syntax.printer import expr as print_expr
from marble_quantum.syntax.traversal import call, iterative
from marble_quantum.types import size_text as size_printer
from marble_quantum.types.size import Size
from marble_quantum.types.size_world import World, raised


def parameter_size(name: str, world: World | None = None) -> Size:
    return Size.parameter(name, world)


def sizes_equal(first, second) -> bool:
    """a and b are the same size: the same text, or equal on the domain that their check has learned so far (a constraint
    that alone gives a parameter a least value is assumed from then on: 2^(n - 3) * 8 is 2^n once n >= 3)."""
    first, second = Size.from_value(first), Size.from_value(second)
    if first == second:
        return True
    from marble_quantum.types.decide import Decider
    return Decider.with_minima(first.world.learned, first.world).equal(first, second)


@dataclass(frozen=True)
class SizeResult:
    size: Size                             # canonical
    exponents: tuple                       # the exponents m of every c^m written, each needing m >= 0: (m, its node,
    #                                        m as written)
    # the size, printed as written where it is a power of a sum
    written: Size = None


def _power_of_a_sum(e: ast.Expr) -> bool:
    """Whether e holds a compound size raised to a whole-number literal, whose expansion is not what the program wrote.
    A shared node is visited once, so the walk is linear in the distinct nodes."""
    stack, seen = [e], set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, ast.BinOp):
            if node.op == '^' and isinstance(node.right, ast.Num) and node.right.value >= 2 and isinstance(node.left, ast.BinOp):
                return True
            stack.extend((node.left, node.right))
    return False


def to_size(expression: ast.Expr, kind_of, polynomial: bool = False, world: World | None = None) -> SizeResult:
    """Convert a surface expression to a size. `kind_of(name)` says what a name is ('param', 'const', 'var', 'table',
    or None). Anything that is not a size is error[type]."""
    world = world or World()
    exponents: list = []
    done: dict = {}  # by (node, polynomial flag): a shared node is converted once, not once per use

    @iterative
    def size_of(node: ast.Expr, in_exponent: bool) -> Size:
        """Keep the cache and the location of failures within this size conversion."""
        hit = done.get((id(node), in_exponent))
        if hit is None:
            try:
                hit = done[id(node), in_exponent] = (node, (yield call(convert, node, in_exponent)))  # x kept, so its id is not reused
            except MarbleError as err:  # a refusal is located at the innermost size that met it
                if err.span is None and getattr(node, 'span', None) is not None:
                    err.span, err.node = node.span, node
                raise
        return hit[1]

    @iterative
    def convert(node: ast.Expr, in_exponent: bool) -> Size:
        """Use this check's world, name lookup and list of exponent constraints."""
        if isinstance(node, ast.Num):
            return Size.from_value(node.value, world)
        if isinstance(node, ast.Name):
            kind = kind_of(node.name)
            if kind == 'param':
                return Size.parameter(node.name, world)
            what = {'const': 'a const', 'var': 'an index variable', 'table': 'a table'}.get(kind, 'not a parameter')
            raise error_at('type', f'`{node.name}` is {what}, and cannot appear in a size; sizes are built from integer '
                                   f'literals and parameters with +, -, * and c^m', node)
        if isinstance(node, ast.BinOp) and node.op in ('+', '-', '*'):
            a, b = (yield call(size_of, node.left, in_exponent)), (yield call(size_of, node.right, in_exponent))
            return a + b if node.op == '+' else a - b if node.op == '-' else a * b
        if isinstance(node, ast.BinOp) and node.op == '^':
            if in_exponent:  # inside an exponent m, a polynomial: a power in it has a whole-number exponent
                if not (isinstance(node.right, ast.Num) and int(node.right.value) == node.right.value and node.right.value >= 0):
                    raise error_at('type', 'the exponent of c^m in a size must be a polynomial in the parameters: a '
                                           'power in it takes a whole-number exponent, as L^2', node)
                return (yield call(size_of, node.left, in_exponent)) ** int(node.right.value)
            literal = isinstance(node.left, ast.Num)
            if not literal and not (isinstance(node.left, ast.Name) and kind_of(node.left.name) == 'param'):
                if isinstance(node.right, ast.Num) and int(node.right.value) == node.right.value and node.right.value >= 0:
                    return (yield call(size_of, node.left, in_exponent)) ** int(node.right.value)  # s^k: a size to a whole-number literal power
                raise error_at('type', 'in a size, the base of `^` is an integer literal or a parameter, as '
                                       'in 2^n or d^L, or its exponent a whole-number literal, as in (n - 1)^3', node)
            m = yield call(size_of, node.right, True)
            if m.is_number and m.constant() < 0:  # a fraction, not a size: refused before its power is built
                raise error_at('type', f'a size has a negative exponent, {number_in_message(m.constant())}: c^m needs '
                                       f'm >= 0', node)
            exponents.append((m, node, _written(m, node.right)))
            return Size.power(node.left.value if literal else (yield call(size_of, node.left, in_exponent)), m)
        raise error_at('type', f'{_describe(node)} cannot appear in a size; sizes are built from integer literals and '
                               f'parameters with +, -, * and c^m', node)

    result = size_of(expression, polynomial)
    return SizeResult(_written(result, expression, shown=False), tuple(exponents), _written(result, expression))


def _written(size: Size, e: ast.Expr, shown: bool = True) -> Size:
    """The size, printed as the program wrote it if it is a power of a sum (and `shown`)."""
    if shown and _power_of_a_sum(e):
        return Size(size.world, size.text(), lambda: print_expr(e))  # printed on demand: shared nodes make a tree
    return size


def _describe(x: ast.Expr) -> str:
    if isinstance(x, ast.BinOp):
        return f'`{x.op}`'
    if isinstance(x, ast.Neg):
        return 'unary `-`'
    if isinstance(x, ast.Dec):
        return 'a decimal literal'
    return 'this expression'


# ---------------------------------------------------------------- printing

def size_text(e) -> str:
    """A size (or any polynomial-exponential index expression in the parameters) as MARBLE text."""
    e = Size.from_value(e)
    if e.shown is not None:
        return e.shown() if callable(e.shown) else e.shown
    return size_printer.text(size_printer.tree_of(e.polynomial, e.world))


def display(e) -> str:
    """A size or range endpoint for people: like size_text, with a leading minus instead of `0 - `, and each number too
    long to write in full shortened (marble.diagnostics.number_in_message)."""
    s = size_text(e)
    return shorten_long_numbers('-' + s[4:] if s.startswith('0 - ') else s)


def exponent_of_two(size) -> Size | None:
    """q when e is exactly 2^q (q may be symbolic), else None."""
    size = Size.from_value(size)
    value = size.constant()
    if value is not None:
        return Size.from_value(value.bit_length() - 1, size.world) if isinstance(value, int) and value > 0 and value & (value - 1) == 0 \
            else None
    terms = size.terms()
    if len(terms) != 1 or len(terms[0][1]) != 1 or terms[0][1][0][1] != 1:
        return None
    coefficient, factors = terms[0]
    info = factors[0][0].symbol
    if info[0] == 'power' and info[1] == 2:
        exponent = info[2]
    elif info[0] == 'opaque' and info[1] == 'pow' and info[2][0].constant_value() == 2:
        exponent = info[2][1]
    else:
        return None
    p, q = coefficient.numerator, coefficient.denominator
    if coefficient <= 0 or p & (p - 1) or q & (q - 1):
        return None
    return size.world.size(raised(exponent + (p.bit_length() - 1) - (q.bit_length() - 1)))
