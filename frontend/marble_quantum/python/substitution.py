"""An input's value written where the input is used: MARBLE's capture-avoiding substitution (marble.expand.substitute),
each value located at its use; and a closed value as MARBLE's text, as the compiler reads a const."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

from marble_quantum.expand.scope import FreshNames, bound_names, free_set
from marble_quantum.expand.substitute import Substitution
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.traversal import call, iterative


class Writer(Substitution):
    """MARBLE's capture-avoiding substitution (marble.expand.substitute), each value located where its input is
    used. One writer substitutes a shared term once for the same values (by identity): a translator keeps one."""

    located_at_use = True

    def __init__(self, fresh: FreshNames):
        self.fresh = fresh


def substituted(node, mapping: dict, fresh: FreshNames | None = None):
    """`node` with each free name in `mapping` replaced by its value, located where the name was written; a bound
    variable or a definition's parameter that a value mentions is renamed, avoiding the names of `fresh` (by default
    every name `node` and the values read or bind, so that a renamed one takes none of them)."""
    if not mapping:
        return node
    if fresh is None:
        fresh = _AvoidingWritten((node, *mapping.values()))
    return Writer(fresh).substitute(node, mapping)


class _AvoidingWritten(FreshNames):
    """Fresh names avoiding every name the nodes read or bind, read when the first one is asked for (a substitution
    renames nothing where no binder meets a value's name, and then reads no name)."""

    def __init__(self, nodes):
        super().__init__(())
        self._unread = nodes

    def fresh(self, base: str) -> str:
        if self._unread is not None:
            self.taken.update(*(free_set(n) | bound_names(n) for n in self._unread))
            self._unread = None
        return super().fresh(base)


def unshadowed(decl, names: frozenset, fresh: FreshNames):
    """A definition whose parameters and bound variables take none of `names` (its library's members): each one that
    would is renamed from `fresh`, at once with its uses, so that every use of a member's name is the member."""
    if not isinstance(decl, A.DefDecl):
        return decl
    writer = Writer(fresh)
    renames = {p: fresh.fresh(p) for p in decl.params or () if p in names}
    body = writer.rename(decl.body, renames, names)
    if body is decl.body and not renames:
        return decl
    params = None if decl.params is None else tuple(renames.get(p, p) for p in decl.params)
    return replace(decl, params=params, body=body)


def closed_text(node, budget) -> str:
    """A closed number expression as MARBLE's text, a quotient written for a fraction with no finite decimal. A text
    has no sharing, so its size, the tree of `node`'s graph, is counted on the graph first and refused past the
    budget's text_size before any of it is written."""
    from marble_quantum.diagnostics import refusal
    from marble_quantum.python.value_entry import require_value_size, written_size
    from marble_quantum.syntax.printer import decimal_places, expr
    limit = budget.text_size
    tree = written_size(node, payload=True)
    if tree > limit:
        raise refusal('fe.text', 'text_size', tree, limit,
                      f'writing this value needs at least {tree} text nodes, past text_size ({limit})', node)
    made: dict = {}

    @iterative
    def quotients_written(n):  # a fraction with no finite decimal written as n / d
        if id(n) in made:
            return made[id(n)]
        if isinstance(n, A.Dec) and not n.text and decimal_places(Fraction(n.value)) is None:
            q = Fraction(n.value)
            out = A.BinOp('/', A.Num(q.numerator), A.Num(q.denominator))
        else:
            out = yield call(A.map_children, n, quotients_written)
        made[id(n)] = out
        return out
    written = quotients_written(node)
    count = written_size(written)
    require_value_size(count, budget, node)
    return expr(written)


def in_dependency_order(values: dict, named: dict, cycle) -> dict:
    """Each value with the values it names (`named`: a name written in a value -> that value's key) written in it, in
    the order they depend on each other; `cycle(path)` is the refusal of a cycle (the keys along it, its first again
    at the end)."""
    known: dict = {}

    def depends(key):
        if key not in known:
            known[key] = [named[m] for m in sorted(free_set(values[key])) if m in named]
        return known[key]
    marble = {key: m for m, key in named.items()}
    done, state = {}, {}
    for start in values:
        if start in done:
            continue
        path, pending, state[start] = [start], [iter(depends(start))], 'open'
        while path:
            key = path[-1]
            d = next(pending[-1], None)
            if d is None:
                path.pop()
                pending.pop()
                state[key] = 'done'
                mapping = {marble[x]: done[x] for x in depends(key)}
                done[key] = substituted(values[key], mapping) if mapping else values[key]
            elif state.get(d) == 'open':
                raise cycle(path[path.index(d):] + [d])
            elif d not in state:
                state[d] = 'open'
                path.append(d)
                pending.append(iter(depends(d)))
    return done
