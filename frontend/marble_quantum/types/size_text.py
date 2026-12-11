"""Sizes as MARBLE text: the polynomial of a size read as a tree (marble.types.size_tree) and printed.

Printing is a function of the tree alone, and the text must always re-parse as a size: a negative number is `0 - k`, a
product is written factor by factor (`n * n`, never `n^2`), a power has its base and its exponent in parentheses where
they are not one name or number. Powers of one base are printed combined: the coefficient's prime factors join a power
of the same base (2^n / 2 is printed 2^(n - 1)), and d * d^L is d^(L + 1).
A World owns the marble_math contexts for size arithmetic (marble.types.size_world).
"""
from __future__ import annotations

from fractions import Fraction

from marble_quantum._native import math as native
from marble_quantum.syntax.text_parts import render_text, separated
from marble_quantum.syntax.traversal import call, iterative, visit_all
from marble_quantum.types import size_order
from marble_quantum.types import size_tree
from marble_quantum.types import size_world


@iterative
def tree_of(poly, world) -> size_tree.Node:
    """The tree of a Poly of `world`: a sum of the products of its terms."""
    terms = []
    for coefficient, factors in poly.terms():
        terms.append((yield call(_term_tree, coefficient, factors, world)))
    if not terms:
        return size_tree.Number(0)
    return terms[0] if len(terms) == 1 else size_tree.Sum(tuple(terms))


@iterative
def _term_tree(coefficient: Fraction, factors, world) -> size_tree.Node:
    parts: list = []
    primes: dict = {}  # exponent -> the primes whose power it is: equal exponents make one power of their product
    for poly, multiplicity in factors:
        symbol = poly.symbol
        if symbol[0] == 'power' and isinstance(symbol[1], int):
            exponent = symbol[2].scale(multiplicity) if multiplicity != 1 else symbol[2]
            primes.setdefault(str(exponent), (exponent, []))[1].append(symbol[1])
        elif symbol[0] == 'opaque' and symbol[1] == 'pow' and symbol[2][0].is_constant():
            # c^E with an exponent not decided nonnegative: printed as prime powers, as a decided power is
            if int(symbol[2][0].constant_value()) == 0:  # 0^E has no primes: 1 if E is 0, else 0
                parts.append(size_tree.Power(size_tree.Number(0), (yield call(tree_of, symbol[2][1].scale(multiplicity), world))))
                continue
            for prime, a in _prime_powers(int(symbol[2][0].constant_value())):
                exponent = symbol[2][1].scale(a * multiplicity)
                primes.setdefault(str(exponent), (exponent, []))[1].append(prime)
        else:
            parts.extend((yield call(_nodes_of, symbol, multiplicity, world)))
    for exponent, bases in primes.values():
        base = 1
        for prime in bases:
            base *= prime
        parts.append(size_tree.Power(size_tree.Number(base), (yield call(tree_of, exponent, world))))
    parts = size_tree.sorted_factors(parts)
    arguments = ([size_tree.Number(coefficient)] if coefficient != 1 or not parts else []) + parts
    return arguments[0] if len(arguments) == 1 else size_tree.Product(tuple(arguments))


def _prime_powers(c: int) -> list:
    """c as (prime, power) pairs, by marble_math's bounded factoring (a literal base is small; a cofactor it cannot split
    stays whole)."""
    found = native.prime_factors(c) if c >= 2 else []
    if isinstance(found, native.Error):
        return [(c, 1)]
    return [(int(p), a) for p, a in found]


@iterative
def _nodes_of(symbol: tuple, multiplicity: int, world) -> list:
    """The nodes of a factor, `symbol` ^ k."""
    kind = symbol[0]
    if kind == 'param':
        argument = size_world.bits_argument(symbol[1])
        if argument is not None:
            return [_power(size_tree.CeilingLog2((yield call(tree_of, world.polynomial(argument), world))), multiplicity)]
        return [_power(size_tree.Symbol(symbol[1]), multiplicity)]
    if kind == 'power':
        base, exponent = symbol[1], symbol[2]
        exponent = exponent.scale(multiplicity) if multiplicity != 1 else exponent
        return (yield call(_parameter_power, size_tree.Symbol(base), exponent, world))
    if kind == 'opaque':
        name, arguments = symbol[1], symbol[2]
        if name == 'pow':  # the power of a parameter whose exponent is not decided nonnegative here
            exponent = arguments[1].scale(multiplicity) if multiplicity != 1 else arguments[1]
            return [size_tree.Power(size_tree.Symbol(arguments[0].symbol[1]), (yield call(tree_of, exponent, world)))]
        if name == 'div':
            return [_power((yield call(_floor, arguments[0], arguments[1], world)), multiplicity)]
    raise ValueError(f'a size has no text for the symbol {symbol}')


@iterative
def _parameter_power(base: size_tree.Symbol, exponent, world) -> list:
    """d^E as the factors d^(E - c) and d^c, c the constant term of E; the printer joins a whole power of d back into
    the symbolic one, so d * d^L prints d^(L + 1)."""
    if exponent.is_constant():
        return [_power(base, int(exponent.constant_value()))]
    offset = _constant_part(exponent)
    out = [size_tree.Power(base, (yield call(tree_of, exponent - offset if offset else exponent, world)))]
    if offset:
        out.append(_power(base, offset))
    return out


def _constant_part(poly) -> int:
    """The constant term of a Poly, as an int (0 if there is none)."""
    for coefficient, factors in poly.terms():
        if not factors:
            return int(coefficient)
    return 0


def _power(base: size_tree.Node, k: int) -> size_tree.Node:
    return base if k == 1 else size_tree.Power(base, size_tree.Number(k))


@iterative
def _floor(numerator, divisor, world) -> size_tree.Node:
    if divisor.is_constant():
        return size_tree.Floor((yield call(tree_of, numerator.scale(Fraction(1) / divisor.constant_value()), world)))
    top = yield call(tree_of, numerator, world)
    bottom = yield call(tree_of, divisor, world)
    return size_tree.Floor(size_tree.Product((top, size_tree.Power(bottom, size_tree.Number(-1)))))


# ---------------------------------------------------------------- printing a tree

def text(node: size_tree.Node) -> str:
    """The text of a size: a number, or the sum of its terms in their order."""
    return render_text(_text(node))


@iterative
def _text(node: size_tree.Node):
    if isinstance(node, size_tree.Number) and node.whole:
        return str(node.numerator) if node.numerator >= 0 else f'0 - {-node.numerator}'
    if node.total:
        terms = size_order.ordered_terms(node)
        parts = [(yield call(_term, terms[0]))]
        for t in terms[1:]:
            c, _ = size_tree.split_coefficient(t)
            parts.append((' - ', (yield call(_term, _negated(t)))) if c.value < 0 else (' + ', (yield call(_term, t))))
        return tuple(parts)
    return (yield call(_term, node))


def _negated(t: size_tree.Node) -> size_tree.Node:
    c, rest = size_tree.split_coefficient(t)
    return size_tree.Number(-c.value) if rest is size_tree.ONE else size_tree.Product((size_tree.Number(-c.value), *size_tree.factors_of(rest)))


@iterative
def _term(t: size_tree.Node):
    if isinstance(t, size_tree.Number):
        return (yield call(_text, t)) if t.whole else f'{t.numerator} / {t.denominator}'
    coefficient, rest = size_tree.split_coefficient(t)
    if coefficient.value < 0:
        return '0 - ', (yield call(_term, _negated(t)))
    arguments = list(size_tree.factors_of(rest))
    powers = _symbolic_powers(arguments)
    for position, factor in enumerate(arguments):  # d * d^L is printed d^(L + 1)
        b, exponent = size_tree.base_and_exponent(factor)
        if b.named and isinstance(exponent, size_tree.Number) and exponent.whole and _name(b) in powers and powers[_name(b)] != position:
            j = powers[_name(b)]
            arguments[j] = size_tree.Power(arguments[j].base, _add_constant(arguments[j].exponent, exponent.numerator))
            arguments[position] = None
    arguments = [factor for factor in arguments if factor is not None]
    powers = _symbolic_powers(arguments)
    numerator, denominator = coefficient.numerator, coefficient.denominator
    for prime in sorted({int(key[1]) for key in powers if key[0] == 'integer' and int(key[1]) >= 2}):  # 2^n / 2 is 2^(n - 1)
        valuation = _valuation(numerator, prime) - _valuation(denominator, prime)
        if valuation == 0:
            continue
        position = powers[('integer', prime)]
        arguments[position] = size_tree.Power(arguments[position].base, _add_constant(arguments[position].exponent, valuation))
        if valuation > 0:
            numerator //= prime ** valuation
        else:
            denominator //= prime ** -valuation
    factors = [str(numerator)] if numerator != 1 else []
    factors.extend((yield from visit_all(_factor, arguments)))
    out = separated(' * ', factors) if factors else '1'
    return (out, f' / {denominator}') if denominator != 1 else out


def _name(b: size_tree.Node) -> tuple:
    return ('parameter', b.name)


def _valuation(n: int, p: int) -> int:
    v = 0
    while n % p == 0:
        n //= p
        v += 1
    return v


def _symbolic_powers(arguments) -> dict:
    """base -> position of the first factor that is a power of a literal or a parameter with a symbolic exponent."""
    powers = {}
    for k, f in enumerate(arguments):
        b, exponent = size_tree.base_and_exponent(f)
        if (isinstance(b, size_tree.Number) and b.whole or b.named) and not isinstance(exponent, size_tree.Number):
            powers.setdefault(('integer', b.numerator) if isinstance(b, size_tree.Number) else _name(b), k)
    return powers


def _add_constant(exponent: size_tree.Node, a: int) -> size_tree.Node:
    """exponent + a, as a sum with its constant terms collected."""
    terms = list(exponent.arguments) if exponent.total else [exponent]
    constant = sum((t.value for t in terms if isinstance(t, size_tree.Number)), Fraction(a))
    terms = [t for t in terms if not isinstance(t, size_tree.Number)]
    if constant:
        terms.append(size_tree.Number(constant))
    return terms[0] if len(terms) == 1 else size_tree.Sum(tuple(terms))


# a parameter to a literal power k is written as k factors while k is within the text budget's nodes
_TEXT_NODES = native.Budget().text_size


@iterative
def _factor(factor: size_tree.Node):
    if factor.named:
        return factor.name
    if isinstance(factor, size_tree.Number):
        return (yield call(_text, factor))
    if factor.power:
        base, exponent = factor.base, factor.exponent
        if base.named and isinstance(exponent, size_tree.Number) and exponent.whole and 0 < exponent.numerator <= _TEXT_NODES:
            return ' * '.join([base.name] * exponent.numerator)  # past the text budget it is n^k, whose text does not grow with k
        if base.named:
            base_text = base.name
        elif isinstance(base, size_tree.Number) and base.whole and base.numerator >= 0:
            base_text = str(base.numerator)
        else:
            base_text = ('(', (yield call(_text, base)), ')')
        exponent_text = yield call(_text, exponent)
        plain = exponent.named or (isinstance(exponent, size_tree.Number) and exponent.whole and exponent.numerator >= 0)
        return (base_text, '^', exponent_text) if plain else (base_text, '^(', exponent_text, ')')
    if factor.total or factor.product:
        return '(', (yield call(_text, factor)), ')'
    if isinstance(factor, size_tree.CeilingLog2):
        return 'ceil(log2(', (yield call(_text, factor.argument)), '))'
    return 'floor(', (yield call(_text, factor.argument)), ')'


def display(x: size_tree.Node) -> str:
    """A size or range endpoint for people: like text, with a leading minus instead of `0 - `."""
    s = text(x)
    return '-' + s[4:] if s.startswith('0 - ') else s
