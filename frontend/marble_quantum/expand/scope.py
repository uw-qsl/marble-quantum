"""What expansion knows about names: declarations, the scope of each file, and the free and declared names of a
piece of syntax.

Every file has its own scope: a file sees its own declarations, its type parameters (for a library), and what the
libraries it uses expose. A library exposes its own declarations and what its unqualified uses expose; its qualified
uses stay private.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from marble_quantum.diagnostics import Frame, Sources, Span, Uses
from marble_quantum.syntax import ast as A
from marble_quantum.syntax import tree
from marble_quantum.syntax.bindings import binding
from marble_quantum.syntax.traversal import call, visit_all

TYPE_NODES = (A.TRange, A.TQubits, A.TUnit, A.TName, A.TSubset, A.TProduct)
KIND_NAMES = {'param': 'parameter', 'const': 'const', 'table': 'table', 'type': 'type', 'typeparam': 'type parameter',
              'def': 'definition', 'qualifier': 'qualifier'}


class FreshNames:
    """Deterministic fresh identifiers `x_1`, `x_2`, ..., avoiding every identifier of every file read: the least free
    suffix, searched from where the last search for the base stopped (a name taken stays taken, so none below is free).
    `shared`: more names taken, a set other allocators read too, never copied (a module's names, for each of its
    programs)."""

    def __init__(self, taken, shared: frozenset = frozenset()):
        self.taken = set(taken)
        self.shared = shared
        self._next: dict[str, int] = {}

    def fresh(self, base: str) -> str:
        k = self._next.get(base, 1)
        while f'{base}_{k}' in self.taken or f'{base}_{k}' in self.shared:
            k += 1
        name = f'{base}_{k}'
        self.taken.add(name)
        self._next[base] = k + 1
        return name


@dataclass(eq=False)
class Info:
    """A declaration. Compared by identity: two scopes see the same declaration when they hold the same Info."""
    kind: str                                  # param, const, table, type, typeparam, def, qualifier
    name: str
    span: Span | None
    type: A.Type | None = None                 # type and typeparam
    params: tuple[str, ...] | None = None      # def
    body: A.Expr | None = None                 # def
    out_name: str | None = None                # table: its name in the expanded program
    namespace: dict | None = None              # qualifier: name -> Info
    library: str | None = None                 # the library that declares it; None for the program
    lib_use: str | None = None                 # qualifier: the library it names


@dataclass(eq=False)
class Scope:
    """The names one file sees. `where` records the declaration or `use` that brought each name in."""
    file: str
    directory: Path | None
    library: str | None                        # None for the program
    file_names: frozenset                      # every name visible anywhere in the file (for the binder rule)
    file_declared: frozenset                   # every name the file itself declares
    visible: dict = field(default_factory=dict)
    where: dict = field(default_factory=dict)
    exposed: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Env:
    scope: Scope
    bound: dict = field(default_factory=dict)   # name -> innermost binder or definition; None for an external name
    current_def: str | None = None

    @property
    def visible(self) -> dict:
        return self.scope.visible

    def bind(self, name: str, by: object):
        return binding(self.bound, name, by)


@dataclass(frozen=True)
class Given:
    """A parameter whose size the program gives: the value of a closed argument that reaches a Range of a definition,
    `call` the first use that gave it, as written, at `span`."""
    value: int
    call: str
    span: Span | None = field(default=None, compare=False)

    def where(self) -> str:
        return f'`{self.call}`' + (f' at {self.span.where()}' if self.span is not None else '')


@dataclass(frozen=True)
class Expanded:
    """An expanded program: `program` has only param, const and table declarations, and no notation but subsets.
    `given` holds the parameters whose sizes the program gives (defs.py), by name."""
    program: A.Program
    sources: Sources
    taken: frozenset
    path: str | None = None
    given: dict = field(default_factory=dict)


def display_path(p: Path) -> str:
    rel = os.path.relpath(p)
    return os.path.normpath(rel if not rel.startswith('..') else str(p))


def used(body: A.Node, frames: Uses | tuple[Frame, ...]) -> A.Node:
    """A definition's body at a use: its root with the use's frames first, the rest the same objects, so a body used
    twice is one term and the expansion is as large as the program. Each node's chain of uses is the frames along its
    path (marble.diagnostics.origins); a copy of every node per use would instead be exponential in the nesting of
    definitions, as in def A_i = A_(i-1) @ A_(i-1) + A_(i-1)."""
    return replace(body, frames=Uses.join(frames, body.frames))


@tree.on_node
def bound_names(n: A.Node) -> frozenset:
    """The names n's binders bind, anywhere in it."""
    if isinstance(n, (A.SumE, A.ProdE)):
        own = {x.name for x in n.binders}
    elif isinstance(n, A.DSumE):
        own = {n.binder.name}
    elif isinstance(n, A.Comprehension):
        own = {n.row.name, n.col.name}
    elif isinstance(n, A.TSubset):
        own = {n.var}
    else:
        own = set()
    return frozenset(own).union(*(yield from visit_all(bound_names, A.children(n))))


@tree.on_node
def size_names(n: A.Node) -> frozenset:
    """The names free in the size of a Range anywhere in n: a definition's arguments that reach a size."""
    own = (yield call(free_set, n.size)) if isinstance(n, A.TRange) else frozenset()
    return own.union(*(yield from visit_all(size_names, A.children(n))))


def free_names(node: A.Node, bound: frozenset = frozenset()) -> set[str]:
    """The names used free in an expression or type: variables, parameters, consts, and the tables it looks up."""
    return set(free_set(node) - bound)


@tree.on_node
def free_set(n: A.Node) -> frozenset:
    """n's free names (free_names)."""
    if isinstance(n, A.Name):
        out = frozenset((n.name,))
    elif isinstance(n, A.Lookup):
        out = frozenset((n.table,)).union(*(yield from visit_all(free_set, n.args)))
    elif isinstance(n, (A.SumE, A.ProdE)):
        parts, bound = [], set()
        for x in n.binders:
            parts.append((yield call(free_set, x.type)) - bound)
            bound.add(x.name)
        out = frozenset().union(*parts, (yield call(free_set, n.body)) - bound)
    elif isinstance(n, A.DSumE):
        out = (yield call(free_set, n.binder.type)) | ((yield call(free_set, n.body)) - {n.binder.name})
    elif isinstance(n, A.Comprehension):
        out = (yield call(free_set, n.row.type)) | (yield call(free_set, n.col.type)) | ((yield call(free_set, n.body)) - {n.row.name, n.col.name})
    elif isinstance(n, A.TSubset):
        out = (yield call(free_set, n.base)) | ((yield call(free_set, n.cond)) - {n.var})
    else:
        out = frozenset().union(*(yield from visit_all(free_set, A.children(n))))
    return out


def declared_names(decls) -> set[str]:
    """The names a file declares: its parameters, consts, tables, types, definitions and qualifiers."""
    out: set[str] = set()
    for d in decls:
        if isinstance(d, (A.ParamDecl, A.ConstDecl)):
            out.update(d.names)
        elif isinstance(d, (A.TableDecl, A.TypeDecl, A.DefDecl)):
            out.add(d.name)
        elif isinstance(d, A.UseDecl) and d.qualifier is not None:
            out.add(d.qualifier)
    return out
