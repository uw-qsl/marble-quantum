"""Capture-avoiding substitution on the surface AST: a definition's arguments are substituted for its
parameters, renaming a bound variable of the body (a binder, or a definition's own parameter), deterministically, when
an argument mentions it (a variable, a parameter, a const or a table), or when it is in `avoid` (a library's binder
that clashes with a program name).
"""
from __future__ import annotations

from dataclasses import replace

from marble_quantum.expand.scope import free_set, bound_names, free_names
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.traversal import call, iterative, visit_all


class _Rename:
    """A substitution of a name by another name (a marker, so it also renames tables)."""
    def __init__(self, name: str):
        self.name = name


class Substitution:
    """Substitution for the Expander (defs.py). Uses self.fresh. With `located_at_use`, a value written for a name
    takes that name's span, so that a diagnostic about it points where the name is used."""

    located_at_use = False

    @iterative
    def substitute(self, node: A.Node, mapping: dict, avoid: frozenset = frozenset()) -> A.Node:
        """Simultaneous substitution of expressions (or _Rename markers) for the free names in `mapping`. A bound
        variable is renamed when an argument mentions its name, or when its name is in `avoid`. A subterm with no
        mapped name free and no binder to rename is itself; a subterm used twice is substituted once for the same
        mapping, so a shared term stays shared."""
        free = free_set(node)
        names = free if len(free) < len(mapping) else mapping   # the smaller side: work as the node's free names
        relevant = tuple(sorted((k, id(mapping[k])) for k in names if k in free and k in mapping))
        if not relevant and not (bound_names(node) & avoid):
            return node
        key = (id(node), relevant, avoid)
        memo = self.__dict__.setdefault('_substituted', {})
        hit = memo.get(key)
        if hit is not None:
            return hit[1]
        out = yield call(self._substitute, node, mapping, avoid)
        memo[key] = (node, out, [mapping[k] for k, _ in relevant])  # the nodes keyed by id stay alive
        return out

    @iterative
    def _substitute(self, node: A.Node, mapping: dict, avoid: frozenset) -> A.Node:
        if isinstance(node, A.Name):
            v = mapping.get(node.name)
            if v is None:
                return node
            if isinstance(v, _Rename):
                return replace(node, name=v.name)
            return replace(v, span=node.span) if self.located_at_use else v
        if isinstance(node, A.Lookup):
            v = mapping.get(node.table)
            args = tuple((yield from visit_all(self.substitute, node.args, mapping, avoid)))
            table = v.name if isinstance(v, _Rename) else node.table
            return replace(node, table=table, args=args)
        if isinstance(node, (A.SumE, A.ProdE)):
            binders, mapping2, renames = [], mapping, []
            for b in node.binders:
                nb, mapping2, ren = yield call(self._binder_sub, b, mapping2, avoid)
                binders.append(nb)
                renames.extend(ren)
            body = yield call(self.rename, node.body, dict(renames))
            return replace(node, binders=tuple(binders), body=(yield call(self.substitute, body, mapping2, avoid)))
        if isinstance(node, A.DSumE):
            nb, inner, ren = yield call(self._binder_sub, node.binder, mapping, avoid)
            body = yield call(self.rename, node.body, dict(ren))
            return replace(node, binder=nb, body=(yield call(self.substitute, body, inner, avoid)))
        if isinstance(node, A.Comprehension):
            row_t = yield call(self.substitute, node.row.type, mapping, avoid)
            col_t = yield call(self.substitute, node.col.type, mapping, avoid)
            inner = {k: v for k, v in mapping.items() if k not in (node.row.name, node.col.name)}
            fv = self._free_in(inner) | avoid
            renames, names = [], []
            for b in (node.row, node.col):
                name = b.name
                if name in fv:
                    name = self.fresh.fresh(b.name)
                    renames.append((b.name, name))
                names.append(name)
            body = yield call(self.rename, node.body, dict(renames))
            row = replace(node.row, name=names[0], type=row_t)
            col = replace(node.col, name=names[1], type=col_t)
            return replace(node, row=row, col=col, body=(yield call(self.substitute, body, inner, avoid)))
        if isinstance(node, A.TSubset):
            base = yield call(self.substitute, node.base, mapping, avoid)
            inner = {k: v for k, v in mapping.items() if k != node.var}
            var, cond = node.var, node.cond
            if var in self._free_in(inner) or var in avoid:
                var = self.fresh.fresh(node.var)
                cond = yield call(self.rename, cond, {node.var: var})
            return replace(node, var=var, base=base, cond=(yield call(self.substitute, cond, inner, avoid)))
        if isinstance(node, A.DefDecl) and node.params:
            inner = {k: v for k, v in mapping.items() if k not in node.params}
            fv = self._free_in(inner) | avoid
            renames = [(p, self.fresh.fresh(p)) for p in node.params if p in fv]
            body = yield call(self.rename, node.body, dict(renames))
            renamed = dict(renames)
            params = tuple(renamed.get(p, p) for p in node.params)
            return replace(node, params=params, body=(yield call(self.substitute, body, inner, avoid)))
        return (yield call(A.map_children, node, self.substitute, mapping, avoid))

    def _free_in(self, mapping: dict) -> set[str]:
        fv: set[str] = set()
        for v in mapping.values():
            if isinstance(v, _Rename):
                fv.add(v.name)
            else:
                fv |= free_names(v)
        return fv

    @iterative
    def _binder_sub(self, b: A.Binder, mapping: dict, avoid: frozenset):
        t = yield call(self.substitute, b.type, mapping, avoid)
        inner = {k: v for k, v in mapping.items() if k != b.name}
        if b.name in self._free_in(inner) or b.name in avoid:
            new = self.fresh.fresh(b.name)
            return replace(b, name=new, type=t), inner, [(b.name, new)]
        return replace(b, type=t), inner, []

    @iterative
    def rename(self, node: A.Node, renames: dict, avoid: frozenset = frozenset()) -> A.Node:
        """`node` with each free name of `renames` renamed to its new name at once (a bound variable's renames: each
        new name fresh, so no rename meets another's name), in one walk, and each bound variable named in `avoid`
        renamed fresh (so that a binder hides none of those names)."""
        if not renames and not avoid:
            return node
        return call(self.substitute, node, {old: _Rename(new) for old, new in renames.items()}, avoid)
