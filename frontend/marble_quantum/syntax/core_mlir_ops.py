"""The parts of the text of the core term (core_mlir.py): an operation, a region, and the locations of the operations
with the spelling of a shape and a matrix type."""
from __future__ import annotations

import json

from marble_quantum.diagnostics import Span
from marble_quantum.syntax import core as C
from marble_quantum.syntax import formula_shapes, tree
from marble_quantum.syntax.traversal import Stack
from marble_quantum.types.sizes import size_text

FLAT = ('add', 'matmul', 'kron')


def string(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


@tree.on_node
def shape(t) -> str:
    """A register type as a shape's sizes: ["N", "3"], flat; Unit, the empty product, has no axes and prints [], which
    reads back as Unit."""
    return '[' + ', '.join(string(size_text(s)) for s in formula_shapes.extents(t)) + ']'


@tree.on_node
def matrix_type(ty: C.MatT) -> str:
    return f'!marble.matrix<{shape(ty.out)}, {shape(ty.inp)}>'


class Op:
    """An operation of the text: its kind, its result's type, its operands, the text between its name and its operands
    (a comprehension's binders and body, a scale's factor), a binder's region, its location, and how many operations
    use it."""

    def __init__(self, kind: str, ty: C.MatT, operands=(), head: str = '', region: Region | None = None,
                 loc: str = ''):
        self.kind, self.ty, self.operands, self.head, self.region = kind, ty, list(operands), head, region
        self.loc = loc  # its location, `loc(...)`
        self.uses = 0
        self.inlined = False  # flattened into its one user
        self.name = ''
        for o in self.operands:
            o.uses += 1

    def text_key(self):
        """What its line prints, its operands by identity; None for a binder, whose region is its own."""
        return None if self.region is not None else (self.kind, matrix_type(self.ty), self.head, *map(id, self.operands))


def position(span: Span) -> str:
    """`"file":line:col`, the inside of a location."""
    return f'{string(span.file)}:{span.line}:{span.col}'


class _Callsite:
    def __init__(self, outer, span):
        self.outer, self.span = outer, span
        self.alias = None


class Locations:
    """The locations of a program's operations. The caller of an expanded definition's construct is the
    chain of the uses that led to it, outermost first; a chain of two or more is an alias, defined once.

    >>> locs = Locations()
    >>> body = Span('lib.mb', 2, 3, 2, 4, 12, 13)
    >>> outer = Span('main.mb', 4, 1, 4, 2, 30, 31)
    >>> inner = Span('lib.mb', 5, 6, 5, 7, 46, 47)
    >>> print(locs.of(body, None))
    loc("lib.mb":2:3)
    >>> path = locs.extend(None, (outer,))
    >>> print(locs.caller(path), locs.of(body, path), sep=' / ')
    "main.mb":4:1 / loc(callsite("lib.mb":2:3 at "main.mb":4:1))
    >>> locs.lines
    []
    >>> path = locs.extend(path, (inner,))
    >>> print(locs.caller(path), locs.of(body, path), sep=' / ')
    #loc0 / loc(callsite("lib.mb":2:3 at #loc0))
    >>> locs.lines
    ['#loc0 = loc(callsite("lib.mb":5:6 at "main.mb":4:1))']
    """

    def __init__(self):
        self.calls: dict[tuple, _Callsite] = {}
        self.lines: list[str] = []

    def extend(self, outer: _Callsite | None, spans) -> _Callsite | None:
        for span in spans:
            key = (outer, span)
            inner = self.calls.get(key)
            if inner is None:
                inner = self.calls[key] = _Callsite(outer, span)
            outer = inner
        return outer

    def caller(self, uses: _Callsite) -> str:
        pending = Stack()
        while uses.alias is None and uses.outer is not None:
            pending.append(uses)
            uses = uses.outer
        outer = uses.alias if uses.alias is not None else position(uses.span)
        while pending:
            inner = pending.pop()
            inner.alias = f'#loc{len(self.lines)}'
            self.lines.append(f'{inner.alias} = loc(callsite({position(inner.span)} at {outer}))')
            outer = inner.alias
        return outer

    def of(self, span: Span | None, uses: _Callsite | None) -> str:
        """`loc(...)` of a construct written at `span`, inside the definitions used at `uses`; '' for no span."""
        if span is None:
            return ''
        return f'loc(callsite({position(span)} at {self.caller(uses)}))' if uses else f'loc({position(span)})'


class Region:
    """The program's body, or a sum's or a dsum's: its binder, the types in scope, its operations in order, and the
    value of each term built in it."""

    def __init__(self, var: str | None, types: dict):
        self.var, self.types = var, types
        self.ops: list[Op] = []
        self.values: dict[int, Op] = {}  # by the shared term's id
        self.printed: dict[tuple, Op] = {}  # by what it prints (Op.text_key)
        self.result: Op | None = None
