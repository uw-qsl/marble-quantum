"""The expansion of types and expressions (defs.py): a use of a definition is its body, substituted once for each list
of arguments, a closed size argument given as a parameter (given.py); type aliases and library type parameters are
their types; and notation.py's forms are rewritten."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace

from marble_quantum.diagnostics import Frame, Uses, error_at
from marble_quantum.expand import notation
from marble_quantum.expand.scope import KIND_NAMES, TYPE_NODES, Env, Info, free_set, used
from marble_quantum.syntax import ast as A
from marble_quantum.syntax import printer
from marble_quantum.syntax.bindings import bound_references
from marble_quantum.syntax.traversal import call, iterative, visit_all


class Expressions:
    """The types and expressions of the expander. Uses self.lookup, self.check_binder, self.substitute,
    self.first_equal_node, self.bodies, self.expansions, self.program_declared, self.output_names (defs.py,
    substitute.py) and self.given_args (given.py)."""

    # ------------------------------------------------------------ types

    def expansion_key(self, node, env: Env) -> tuple:
        """What a node's expansion depends on: the node, the scope it is read in (whose names only grow) and what binds
        each of its free names there. A node reached twice under one key is expanded once, and its image is one node,
        so a term that shares a node stays a graph however its maker shared it. The free names are read only where a
        name is bound, and in the order of the node's free set (one object for each node, tree.on_node)."""
        bound = env.bound
        if not bound:
            return id(node), id(env.scope), ()
        return id(node), id(env.scope), tuple([(name, id(bound[name])) for name in free_set(node) if name in bound])

    # type_ and expr look the key up themselves, and keep the image under it (the node and the scope kept alive while
    # their ids are keys): a node already expanded under its key costs one lookup and no frame of its own.

    @iterative
    def type_(self, t: A.Type, env: Env) -> A.Type:
        key = self.expansion_key(t, env)
        hit = self.expansions.get(key)
        if hit is not None:
            return hit[2]
        out = yield call(self._type, t, env)
        self.expansions[key] = (t, env.scope, out)
        return out

    @iterative
    def _type(self, t: A.Type, env: Env) -> A.Type:
        if isinstance(t, A.TRange):
            return A.TRange((yield call(self.expr, t.size, env)), **A.at(t))
        if isinstance(t, A.TQubits):
            return notation.qubits(t, (yield call(self.expr, t.size, env)))
        if isinstance(t, A.TUnit):
            return t
        if isinstance(t, A.TName):
            if t.name in env.bound:
                raise error_at('type', f'`{t.name}` is a variable, not a type', t)
            info = self.lookup(t.name, t, env)
            if info.kind == 'type':
                return used(info.type, Uses.join(t.frames, (Frame(t.name, t.span),)))
            if info.kind == 'typeparam':
                return info.type
            if info.kind == 'qualifier':
                raise error_at('def', f'`{t.name}` is a qualifier; write `{t.name}.T` for a type of its library', t)
            raise error_at('type', f'`{t.name}` is a {KIND_NAMES[info.kind]}, not a type', t)
        if isinstance(t, A.TSubset):
            self.check_binder(t.var, t, env)
            base = yield call(self.type_, t.base, env)
            with env.bind(t.var, t):
                cond = yield call(self.expr, t.cond, env)
            return A.TSubset(t.var, base, cond, **A.at(t))
        if isinstance(t, A.TProduct):
            return A.TProduct(tuple((yield from visit_all(self.type_, t.components, env))), **A.at(t))
        raise TypeError(t)  # pragma: no cover

    # ------------------------------------------------------------ expressions

    @iterative
    def expr(self, e: A.Expr, env: Env) -> A.Expr:
        key = self.expansion_key(e, env)  # as type_ does
        hit = self.expansions.get(key)
        if hit is not None:
            return hit[2]
        out = yield call(self._expression, e, env)
        self.expansions[key] = (e, env.scope, out)
        return out

    @iterative
    def _expression(self, e: A.Expr, env: Env) -> A.Expr:
        method = getattr(self, 'x_' + type(e).__name__, None)
        if method is not None:
            return call(method, e, env)
        # Supply the exponent while it is available. Name resolution still diagnoses recursion and forward uses.
        if (isinstance(e, A.BinOp) and e.op == '^' and isinstance(e.left, A.Name) and e.left.name == 'e'
                and 'e' not in env.bound and 'e' not in env.visible):
            advice = f"for Euler's number raised to this power write `exp({printer.expr(e.right)})`"
            raise self.undefined('e', e.left, env, advice)
        return call(A.map_children, e, self.expand_child, env)

    def expand_child(self, node, env):
        return call(self.type_ if isinstance(node, TYPE_NODES) else self.expr, node, env)

    def x_Name(self, e: A.Name, env: Env) -> A.Expr:
        if e.name in env.bound:
            return e
        info = self.lookup(e.name, e, env)
        if info.kind in ('param', 'const'):
            return e
        if info.kind == 'table':
            raise error_at('type', f'`{e.name}` is a table; look up an entry with `{e.name}[...]`', e)
        if info.kind in ('type', 'typeparam'):
            raise error_at('type', f'`{e.name}` is a type, not an expression', e)
        if info.kind == 'qualifier':
            raise error_at('def', f'`{e.name}` is a qualifier: write `{e.name}.X` for a declaration of library '
                                  f'`{info.lib_use}`', e)
        if info.params is not None:
            n = len(info.params)
            raise error_at('def', f'`{e.name}` takes {n} argument{"s" if n != 1 else ""}; write `{e.name}(...)`', e)
        return self.instantiate(info, (), e, env)

    @iterative
    def x_Call(self, e: A.Call, env: Env) -> A.Expr:
        if e.name in env.bound:
            raise error_at('def', f'`{e.name}` is a variable, not a definition', e)
        info = self.lookup(e.name, e, env)
        if info.kind == 'table' and e.args:
            example = printer.expr(A.Lookup(e.name, e.args))
            raise error_at('def', f'`{e.name}` is a table; look up an entry with `{example}`', e)
        if info.kind != 'def':
            raise error_at('def', f'`{e.name}` is a {KIND_NAMES[info.kind]}, not a definition', e)
        if info.params is None:
            raise error_at('def', f'`{e.name}` takes no arguments; write `{e.name}` without parentheses', e)
        if len(e.args) != len(info.params):
            n = len(info.params)
            raise error_at('def', f'`{e.name}` takes {n} argument{"s" if n != 1 else ""}, but {len(e.args)} '
                                  f'{"is" if len(e.args) == 1 else "are"} given', e)
        args = tuple((yield from visit_all(self.expr, e.args, env)))
        return self.instantiate(info, args, e, env)

    def instantiate(self, info: Info, args: tuple[A.Expr, ...], use: A.Node, env: Env) -> A.Expr:
        """The body at this use: substituted once for each list of arguments (a definition used twice on one term is
        one term), its root marked with the use. Equal arguments share a node, found in time linear in them, and a name
        free in them with what binds it here: `g(i)` under two comprehensions over i is two terms, each holding its own
        use's arguments, so their diagnostics point at their own uses. A closed argument that reaches a size of the body
        is its given parameter (given.py)."""
        if info.params:
            args = self.given_args(info.params, info.body, args, use)
        free = set().union(*map(free_set, args))
        bindings = bound_references(free, env.bound)
        key = (id(info), *(id(self.first_equal_node(a)) for a in args), *((n, id(by)) for n, by in bindings))
        hit = self.bodies.get(key)
        if hit is None:
            mapping = dict(zip(info.params, args)) if info.params else {}
            # a library's binders that equal a name of the expanded program are renamed, so the expansion stays a
            # valid program (library binders are local to the library)
            avoid = (self.program_declared | self.output_names) if info.library is not None else frozenset()
            # When each parameter is given its own name, the body is used as it is, whatever binds the name here:
            # substituting would copy the bodies below at every level of a chain such as q_n(i) = (q_(n-1)(i), 0).1.
            # An error in a shared body is placed by the use the checker was in (diagnostics.placed), not by a copy
            # of the use's argument.
            identity = not avoid and all(isinstance(v, A.Name) and v.name == k for k, v in mapping.items())
            body = self.substitute(info.body, mapping, avoid) if (mapping or avoid) and not identity else info.body
            hit = self.bodies[key] = (info, body, args, bindings)  # kept, so their ids are not reused
        return used(hit[1], Uses.join(use.frames, (Frame(info.name, use.span),)))

    @iterative
    def x_Builtin(self, e: A.Builtin, env: Env) -> A.Expr:
        args = tuple((yield from visit_all(self.expr, e.args, env)))
        if e.fn == 'bit':
            return notation.bit(e, *args)
        return A.Builtin(e.fn, args, **A.at(e))

    @iterative
    def x_Compare(self, e: A.Compare, env: Env) -> A.Expr:
        return notation.comparison(e, (yield call(self.expr, e.left, env)), (yield call(self.expr, e.right, env)))

    @iterative
    def x_Lookup(self, e: A.Lookup, env: Env) -> A.Expr:
        if e.table in env.bound:
            raise error_at('type', f'`{e.table}` is a variable, not a table', e)
        info = self.lookup(e.table, e, env)
        if info.kind == 'def' and info.params is not None and len(info.params) == len(e.args):
            example = printer.expr(A.Call(e.table, e.args))
            raise error_at('type', f'`{e.table}` is a definition; call it with `{example}`', e)
        if info.kind != 'table':
            raise error_at('type', f'`{e.table}` is a {KIND_NAMES[info.kind]}, not a table', e)
        out = notation.lookup(e, tuple((yield from visit_all(self.expr, e.args, env))))
        return replace(out, table=info.out_name)

    @iterative
    def binder(self, b: A.Binder, env: Env) -> A.Binder:
        self.check_binder(b.name, b, env)
        return A.Binder(b.name, (yield call(self.type_, b.type, env)), **A.at(b))

    @iterative
    def _sum_like(self, e, env: Env) -> A.Expr:
        binders = []
        with ExitStack() as bindings:
            for b in e.binders:
                binders.append((yield call(self.binder, b, env)))
                bindings.enter_context(env.bind(b.name, b))
            body = yield call(self.expr, e.body, env)
        return notation.nest(e, tuple(binders), body)

    x_SumE = x_ProdE = _sum_like

    @iterative
    def x_DSumE(self, e: A.DSumE, env: Env) -> A.Expr:
        b = yield call(self.binder, e.binder, env)
        with env.bind(b.name, b):
            body = yield call(self.expr, e.body, env)
        return A.DSumE(b, body, **A.at(e))

    @iterative
    def x_Comprehension(self, e: A.Comprehension, env: Env) -> A.Expr:
        col = e.col
        if col.name == A.ROW_ALONE:  # the row alone: its column's variable becomes a name no file has
            col = replace(col, name=self.fresh.fresh('unit'))
        row, col = (yield call(self.binder, e.row, env)), (yield call(self.binder, col, env))
        if row.name == col.name:
            raise error_at('def', f'a comprehension binds its row and its column to different names, not both '
                                  f'to `{row.name}`', e.col)
        with env.bind(row.name, row), env.bind(col.name, col):
            body = yield call(self.expr, e.body, env)
        return A.Comprehension(body, row, col, **A.at(e))
