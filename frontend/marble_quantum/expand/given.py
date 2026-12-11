"""Sizes given through definition arguments: `def Add(N) = [| i + j | i, j : Range N |]` then `Add(2^100)` is the
program `param N` then `[| i + j | i, j : Range N |]`, with N = 2^100 given, so it compiles for every N as `param N`
does, and its circuit is built at the given size.

At a use of a definition, an argument becomes a parameter when the definition's argument occurs in the size of a Range
of its body (a body is expanded where it is defined, so through nested definitions too) and the argument is closed: no
name occurs in it, and it is a natural number as a size reads it (8, 2^100, 3 * 4). Equal values are one parameter, so
`Add(8) + Mul(2^3)` is a sum of two matrices of one type, and `Add(4) kron Add(8)` has two parameters. A size written
in the program (`Range 8`) stays as written, and an argument that mentions a parameter (`Add(2 * K)`) or reaches no
size is substituted. With `fixed_sizes`, nothing is given: every argument is substituted, and the program is one
matrix of fixed size.

A given parameter is named after the definition's argument when that name occurs nowhere in the expanded program, else
N_1, N_2, ..., the first that occurs nowhere, so the expanded program keeps the binder rule and still parses.
"""
from __future__ import annotations

from marble_quantum.diagnostics import MarbleError
from marble_quantum.expand.scope import Given, bound_names, free_set, size_names
from marble_quantum.expand.substitute import _Rename
from marble_quantum.syntax import ast as A


def closed_value(e: A.Expr) -> int | None:
    """The natural number a closed argument is as a size reads it (marble.types.sizes.to_size), else None."""
    from marble_quantum.types.sizes import to_size
    if free_set(e):
        return None
    try:
        value = to_size(e, lambda _: None).size.constant()
    except MarbleError:  # no size: substituted, and the Range it reaches says why
        return None
    return value if isinstance(value, int) and value >= 0 else None


class GivenSizes:
    """Given sizes for the Expander (defs.py). Uses self.fresh, self.sources, self.substitute, self.fixed_sizes."""

    def given_args(self, params: tuple[str, ...], body: A.Expr, args: tuple, use: A.Node) -> tuple:
        """The arguments of a use, each closed one that reaches a size of the body replaced by its parameter."""
        sized = size_names(body)
        if self.fixed_sizes or not sized.intersection(params):
            return args
        out = []
        for p, a in zip(params, args):
            value = closed_value(a) if p in sized else None
            out.append(a if value is None else A.Name(self.given_name(p, value, use), **A.at(a)))
        return tuple(out)

    def given_name(self, base: str, value: int, use: A.Node) -> str:
        name = self.given_by_value.get(value)
        if name is None:
            name = self.given_by_value[value] = self.fresh.fresh(base)
            self.given_parts[name] = (base, Given(value, self.written(use), use.span))
        return name

    def written(self, use: A.Node) -> str:
        """The use as the program wrote it, on one line."""
        span = use.span
        text = self.sources.get(span.file) if span is not None else None
        if text is None:
            from marble_quantum.syntax.printer import expr
            return expr(use)
        return ' '.join(text[span.start:span.end].split())

    def with_given(self, decls: list, result: A.Expr) -> tuple[tuple, A.Expr, dict]:
        """The program's declarations and result with the given parameters that occur in them declared first, each
        renamed to its definition's argument where that name is free, and the given sizes by name."""
        tables = [d for d in decls if isinstance(d, A.TableDecl)]
        nodes = [result, *(c for d in tables for c in A.children(d))]
        occurring = frozenset().union(*map(free_set, nodes))
        present = [n for n in self.given_parts if n in occurring]
        if not present:
            return tuple(decls), result, {}
        names = (occurring | frozenset().union(*map(bound_names, nodes)) | declared(decls)) - set(present)
        renames, given = {}, {}
        for name in present:
            base, g = self.given_parts[name]
            out = readable(base, names)
            names |= {out}
            self.fresh.taken.add(out)  # the checker's fresh names avoid it
            if out != name:
                renames[name] = _Rename(out)
            given[out] = g
        if renames:
            result = self.substitute(result, renames)
            decls = [A.map_children(d, lambda c: self.substitute(c, renames)) if isinstance(d, A.TableDecl) else d
                     for d in decls]
        head = [A.ParamDecl((name,)) for name in given]
        return tuple(head + list(decls)), result, given


def readable(base: str, names: frozenset) -> str:
    """base, or base_1, base_2, ...: the first that is none of `names`."""
    out, k = base, 0
    while out in names:
        k += 1
        out = f'{base}_{k}'
    return out


def declared(decls) -> frozenset:
    """The names the expanded program declares."""
    out: set = set()
    for d in decls:
        out.update(d.names if isinstance(d, (A.ParamDecl, A.ConstDecl)) else (d.name,))
    return frozenset(out)
