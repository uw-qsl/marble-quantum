""">>> from marble_quantum.types.size import Size
>>> from marble_quantum.types.sizes import size_text
>>> n = Size.parameter('n')
>>> size_text(n + n * n)
'n * n + n'

The printed terms of a sum are ordered by the exponents of their generator
bases, highest first. Each base is ordered by its kind, name and arguments.
"""
from __future__ import annotations

from functools import cmp_to_key
from itertools import zip_longest

from marble_quantum.syntax.traversal import Visits, call, iterative, visit_all
from marble_quantum.types.size_tree import (ONE, Function, Node, Number, Power, Symbol, factors_of, base_and_exponent,
                                    split_coefficient)


@iterative
def generator_key(x: Node) -> tuple:
    """How generators are put in order: by kind, then name or base, then exponent, then coefficient."""
    if isinstance(x, Number):
        return x.kind, (0, ()), (), x.value
    coeff, expr = split_coefficient(x)
    exponent = ONE
    if expr.power:
        expr, exponent = expr.base, expr.exponent
    if isinstance(expr, Symbol):
        arguments = (expr.name,)
    elif isinstance(expr, Number):
        arguments = (str(expr.value),)
    else:
        parts = (yield call(ordered_terms, expr)) if expr.total else expr.arguments if expr.product else (expr.argument,)
        arguments = tuple((yield from visit_all(generator_key, parts)))
    return expr.kind, (len(arguments), arguments), (yield call(generator_key, exponent)), coeff.value


def generator_of(factor: Node) -> tuple:
    """(base, e): the generator that factor is a power of, and the integer power."""
    base, exponent = base_and_exponent(factor)
    if isinstance(exponent, Number):
        return base, exponent.numerator
    coeff, tail = split_coefficient(exponent)
    return Power(base, tail), coeff.numerator


@iterative
def _terms_by_generator(terms) -> list:
    """Each term with the exponents it gives every generator of the sum (0 for one it lacks), in `generator_key` order,
    so that terms compare as tuples."""
    parts = []
    gens = {}
    identities = {}
    for term in terms:
        coeff, rest = split_coefficient(term)
        powers = {}
        if rest is not ONE:
            for factor in factors_of(rest):
                if isinstance(factor, Number):
                    continue
                base, e = generator_of(factor)
                key = yield call(_identity, base, identities)
                gens.setdefault(key, base)
                powers[key] = e
        parts.append((term, powers))
    keys = {}
    for key, base in gens.items():
        keys[key] = yield call(generator_key, base)
    order = sorted(gens, key=cmp_to_key(lambda a, b: _compare_keys(keys[a], keys[b])))
    return [(term, tuple(powers.get(k, 0) for k in order)) for term, powers in parts]


_NO_COMPONENT = object()


def _compare_keys(first, second) -> int:
    """Compare the generator keys lexicographically, including nested fields."""
    pending = Visits(((first, second),))
    for left, right in pending:
        if left is right:
            continue
        if left is _NO_COMPONENT:
            return -1
        if right is _NO_COMPONENT:
            return 1
        if isinstance(left, tuple):
            pending.visit(zip_longest(left, right, fillvalue=_NO_COMPONENT))
        elif left != right:
            return (left > right) - (left < right)
    return 0


@iterative
def _identity(node: Node, numbers: dict) -> int:
    """Intern structural fields using child numbers, so dictionary keys stay shallow."""
    if isinstance(node, Number):
        fields = (node.value,)
    elif isinstance(node, Symbol):
        fields = (node.name,)
    elif isinstance(node, Function):
        fields = ((yield call(_identity, node.argument, numbers)),)
    elif node.power:
        fields = (yield call(_identity, node.base, numbers)), (yield call(_identity, node.exponent, numbers))
    else:
        fields = tuple((yield from visit_all(_identity, node.arguments, numbers)))
    return numbers.setdefault((node.kind, *fields), len(numbers))


@iterative
def ordered_terms(x: Node) -> list:
    """The terms of a sum, the one with the highest exponents of its generators first (lex order over the generators in
    their order). A sum of a positive number and a negative multiple of one expression has the number first, so it
    prints as `k - c * x`."""
    arguments = list(x.arguments) if x.total else [x]
    if x.total and len(arguments) == 2:
        number = [a for a in arguments if isinstance(a, Number)]
        other = [a for a in arguments if not isinstance(a, Number)]
        if len(number) == 1 and other[0].product and number[0].value > 0:
            muls = other[0].arguments
            if len(muls) == 2 and isinstance(muls[0], Number) and muls[0].value < 0:
                return number + other
    rows = yield call(_terms_by_generator, arguments)
    rows.sort(key=lambda row: tuple(-e for e in row[1]))
    return [term for term, _ in rows]
