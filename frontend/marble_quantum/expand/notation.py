"""Operator and type notation that needs no types.

- bit(e, k) is (e >> k) & 1;
- e1 != e2 is not (e1 == e2); e1 > e2 is e2 < e1; e1 >= e2 is e2 <= e1;
- tbl[e1, ..., ek] is tbl[(e1, ..., ek)];
- sum and prod with several binders nest, the first binder outermost;
- Qubits m is Range (2^m). Unit stays Unit, the empty product: no axes, where Range 1 has one.

Each rewrite keeps the span of what the user wrote. Matrix notation (M1 - M2, -M, M * s) needs types, so the type
checker expands it.
"""
from __future__ import annotations

from marble_quantum.syntax import ast as A


def bit(node: A.Builtin, e: A.Expr, k: A.Expr) -> A.Expr:
    at = A.at(node)
    return A.BinOp('&', A.BinOp('>>', e, k, **at), A.Num(1, **at), **at)


def comparison(node: A.Compare, left: A.Expr, right: A.Expr) -> A.Expr:
    at = A.at(node)
    if node.op == '!=':
        return A.Not(A.Compare('==', left, right, **at), **at)
    if node.op == '>':
        return A.Compare('<', right, left, **at)
    if node.op == '>=':
        return A.Compare('<=', right, left, **at)
    return A.Compare(node.op, left, right, **at)


def lookup(node: A.Lookup, args: tuple[A.Expr, ...]) -> A.Lookup:
    if len(args) == 1:
        return A.Lookup(node.table, args, **A.at(node))
    first, last = args[0].span, args[-1].span
    sp = first.to(last) if first is not None else node.span
    return A.Lookup(node.table, (A.Tuple(args, span=sp, frames=node.frames),), **A.at(node))


def nest(node: A.SumE | A.ProdE, binders: tuple[A.Binder, ...], body: A.Expr) -> A.Expr:
    """sum x : t1, y : t2. body  ->  sum x : t1. sum y : t2. body."""
    cls = type(node)
    for b in reversed(binders):
        body = cls((b,), body, **A.at(node))
    return body


def qubits(node: A.TQubits, size: A.Expr) -> A.TRange:
    at = A.at(node)
    return A.TRange(A.BinOp('^', A.Num(2, **at), size, **at), **at)

