""">>> [type(node).__name__ for node in sorted_factors([Symbol('n'), Number(3)])]
['Number', 'Symbol']

The size printer reads a polynomial as numbers, symbols, powers, products,
sums, floors and ceilings. Their order determines how factors print.
"""
from __future__ import annotations

import functools
from enum import IntEnum, auto
from fractions import Fraction

from marble_quantum.syntax.traversal import Visits


class PrintedSizeKind(IntEnum):
    """Sort factors and generator bases in declaration order: numbers first,
    then names (n before m^2), then powers, products, sums, floors and ceilings."""
    NUMBER = auto()
    SYMBOL = auto()
    POWER = auto()
    PRODUCT = auto()
    SUM = auto()
    FLOOR = auto()
    CEILING = auto()


class Node:
    __slots__ = ()
    kind: PrintedSizeKind
    whole = named = power = product = total = rational = False


class Number(Node):
    __slots__ = ('value',)
    kind = PrintedSizeKind.NUMBER
    rational = True

    def __init__(self, value):
        self.value = Fraction(value)

    @property
    def whole(self) -> bool:  # type: ignore[override]
        return self.value.denominator == 1

    @property
    def numerator(self) -> int:
        return self.value.numerator

    @property
    def denominator(self) -> int:
        return self.value.denominator


class Symbol(Node):
    __slots__ = ('name',)
    kind = PrintedSizeKind.SYMBOL
    named = True

    def __init__(self, name: str):
        self.name = name


class Power(Node):
    """base^exponent: the base a Number or a Symbol, the exponent a Node."""
    __slots__ = ('base', 'exponent')
    kind = PrintedSizeKind.POWER
    power = True

    def __init__(self, base: Node, exponent: Node):
        self.base, self.exponent = base, exponent


class Product(Node):
    """A product in the order of its factors, a number first."""
    __slots__ = ('arguments',)
    kind = PrintedSizeKind.PRODUCT
    product = True

    def __init__(self, arguments: tuple):
        self.arguments = arguments


class Sum(Node):
    __slots__ = ('arguments',)
    kind = PrintedSizeKind.SUM
    total = True

    def __init__(self, arguments: tuple):
        self.arguments = arguments


class Function(Node):
    """floor(argument), or ceil(log2(argument)) for a ceiling."""
    __slots__ = ('argument',)

    def __init__(self, argument: Node):
        self.argument = argument


class Floor(Function):
    __slots__ = ()
    kind = PrintedSizeKind.FLOOR


class CeilingLog2(Function):
    __slots__ = ()
    kind = PrintedSizeKind.CEILING


ONE = Number(1)


# ---------------------------------------------------------------- reading a node

def factors_of(x: Node) -> tuple:
    return x.arguments if x.product else (x,)


def split_coefficient(node: Node) -> tuple:
    """(c, rest): the number x is multiplied by, and the rest."""
    if isinstance(node, Number):
        return node, ONE
    if node.product and isinstance(node.arguments[0], Number):
        rest = node.arguments[1:]
        return node.arguments[0], rest[0] if len(rest) == 1 else Product(rest)
    return ONE, node


def base_and_exponent(x: Node) -> tuple:
    return (x.base, x.exponent) if x.power else (x, ONE)


# The printer's order within the numbers: zero, one, one half, minus one,
# then the remaining integers and fractions, by numerator and denominator.
class PrintedNumberGroup(IntEnum):
    ZERO = auto()
    ONE = auto()
    HALF = auto()
    MINUS_ONE = auto()
    OTHER_INTEGER = auto()
    OTHER_FRACTION = auto()


_SPECIAL_NUMBERS = {0: PrintedNumberGroup.ZERO, 1: PrintedNumberGroup.ONE,
                    Fraction(1, 2): PrintedNumberGroup.HALF, -1: PrintedNumberGroup.MINUS_ONE}


def _rank(node: Node) -> tuple:
    if isinstance(node, Number):
        group = PrintedNumberGroup.OTHER_INTEGER if node.whole else PrintedNumberGroup.OTHER_FRACTION
        return node.kind, _SPECIAL_NUMBERS.get(node.value, group)
    return (node.kind,)


def _content(node: Node) -> tuple:
    if isinstance(node, Number):
        return (node.numerator, node.denominator) if node.denominator != 1 else (node.numerator,)
    if isinstance(node, Symbol):
        return (node.name,)
    if node.power:
        return (node.base, node.exponent)
    if isinstance(node, Function):
        return (node.argument,)
    return tuple(node.arguments)


def compare(a: Node, b: Node) -> int:
    pending = Visits(((a, b),))
    for left, right in pending:
        if left is right:
            continue
        if not isinstance(left, Node):
            if left != right:
                return (left > right) - (left < right)
            continue
        left_rank, right_rank = _rank(left), _rank(right)
        if left_rank != right_rank:
            return (left_rank > right_rank) - (left_rank < right_rank)
        left_fields, right_fields = _content(left), _content(right)
        if len(left_fields) != len(right_fields):
            return (len(left_fields) > len(right_fields)) - (len(left_fields) < len(right_fields))
        pending.visit(zip(left_fields, right_fields))
    return 0


def sorted_factors(factors) -> list:
    return sorted(factors, key=functools.cmp_to_key(compare))
