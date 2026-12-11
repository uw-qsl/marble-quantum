"""Guards: when a condition protects a division or log from a zero argument. Guards are syntactic.

A condition c guards d when d is e and c is e != 0, e < 0 or e > 0; when d is x - y or y - x and c is x != y, x < y or
x > y; or when d is e ^ k, k a positive integer literal, and c guards e. A conjunction guards what any of its parts
guards. A power e^k, k a positive integer literal, is read through its base e, since it is 0 exactly when e is.
"""
from __future__ import annotations

from marble_quantum.syntax import core


def factors(denominator: core.Core):
    """The factors of a Value: d itself and, through products, negation and powers e^k (k a positive integer
    literal, so e^k is 0 exactly when e is), its parts; each node once, in preorder, so that a shared product is not
    walked as its tree."""
    seen: set[int] = set()
    stack = [denominator]
    while stack:
        factor = stack.pop()
        if id(factor) in seen:
            continue
        seen.add(id(factor))
        yield factor
        if isinstance(factor, core.VBin) and factor.op == '*':
            stack += [factor.right, factor.left]
        elif isinstance(factor, core.VNeg):
            stack.append(factor.operand)
        elif isinstance(factor, core.VPow) and positive_literal(factor.exp):
            stack.append(factor.base)


def positive_literal(k: core.Core) -> bool:
    return isinstance(k, core.IntLit) and k.value >= 1


def through_powers(e: core.Core) -> core.Core:
    """An Index expression read through its powers e^k with k a positive integer literal: e^k is 0 exactly when e
    is."""
    while isinstance(e, core.IPow) and positive_literal(e.exp):
        e = e.base
    return e


def is_zero(e: core.Core) -> bool:
    return isinstance(e, core.IntLit) and e.value == 0


def guarded_keys(condition: core.Core) -> list:
    """The keys of the Index expressions the condition guards, for matching against index_keys."""
    return [key for part in core.conjuncts(condition) for key in _comparison_keys(part)]


def _comparison_keys(condition: core.Core) -> list:
    if isinstance(condition, core.Not) and isinstance(condition.operand, core.Eq):
        left, right = condition.operand.left, condition.operand.right          # x != y
    elif isinstance(condition, core.Lt):
        left, right = condition.left, condition.right                          # x < y, or x > y written y < x
    else:
        return []
    out = [('difference', left, right)]
    if is_zero(right):
        out.append(('is', left))
    if is_zero(left):
        out.append(('is', right))
    return out


def index_keys(denominator: core.Core) -> list:
    """The keys under which a condition may guard the Index expression d (guarded_keys): d, a difference x - y as either
    pair, and the same of the base of d = e^k, k a positive integer literal."""
    out = []
    while True:
        out.append(('is', denominator))
        if isinstance(denominator, core.IBin) and denominator.op == '-':
            out += [('difference', denominator.left, denominator.right), ('difference', denominator.right, denominator.left)]
        if not (isinstance(denominator, core.IPow) and positive_literal(denominator.exp)):
            return out
        denominator = denominator.base
