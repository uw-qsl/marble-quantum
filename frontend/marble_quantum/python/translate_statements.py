"""The translator's statements (translate.py): the program's body and its bindings (its tables, and the values it reads
from its module, are translate_tables.py's).

A binding `x = e` declares what `e` is: an index set (`range(...)`, a named list of tuples) a MARBLE type, a literal
list a table, a library instance a `use` (translate_libraries.py), a lambda a helper (translate_helpers.py), anything
else a definition.
"""
from __future__ import annotations

import ast
import itertools

from marble_quantum.diagnostics import MarbleError, error_at
from marble_quantum.python import names as N
from marble_quantum.python.scopes import closure_cells
from marble_quantum.syntax import ast as A


def _assigned_names(body) -> frozenset:
    """The names Python makes local to a function body: bound there (assigned, imported, deleted, caught, captured by a
    pattern, or defined), outside nested scopes."""
    out, pending = set(), list(body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
            pending.extend(node.decorator_list)
            continue
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            out.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            out |= {a.asname or a.name.partition('.')[0] for a in node.names if a.name != '*'}
        elif isinstance(node, ast.ExceptHandler) and node.name:
            out.add(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            out.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            out.add(node.rest)
        pending.extend(ast.iter_child_nodes(node))
    return frozenset(out)


def _docstring(stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


class Statements:
    """Uses the Translator's names and scopes (translate.py) and its expressions (translate_expressions.py)."""

    # ------------------------------------------------------------ the program

    def run(self):
        from marble_quantum.python.translate import NUMBER, Binding, Scope, Translation, Unbound
        program = self.program
        signature = program._signature
        fn = program._function
        module = Scope(None, 'module', module=fn.__globals__, closure=closure_cells(fn), source=self.source)
        body = program._node.body
        scope = Scope(module, 'program', local_names=_assigned_names(body))
        for i in signature.inputs:
            self.rebind(scope, i.name, Binding('value', A.Name(i.marble), 'number', integer=i.kind is not N.NUMBER))
            self.reserved.add(i.marble)
            self.declared.add(i.marble)
        self.reserved.update(n for n in scope.local_names if n.isascii())
        self.current_source = self.source
        result = None
        for k, stmt in enumerate(body):
            if result is not None:
                raise error_at('parse', 'this statement follows the program\'s `return` and never runs',
                               self.span(stmt))
            if k in signature.requires:
                self.guard_still_holds(stmt, scope)
                continue
            if (k == 0 and _docstring(stmt)) or isinstance(stmt, ast.Pass) or _docstring(stmt):
                continue
            try:
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    result = self.rows(stmt.value, scope)
                    continue
                self.statement(stmt, scope)
            except Unbound as unbound:
                raise error_at('def', f'`{unbound.name}` is read before it is assigned', self.span(unbound.node)) \
                    from None
        if result is None:
            raise error_at('parse', 'a program returns its matrix: end its body with `return ...`',
                           self.span(program._node))
        if result.form == 'array':   # the matrix the array is
            result = self.as_matrix(result, program._node.body[-1].value)
        node = result.node
        if result.form == NUMBER:  # one number: a 1 x 1 matrix, rows and columns of Unit
            span = node.span
            row = self.binder_name('u', Scope(scope, 'comprehension'))
            node = A.Comprehension(node, A.Binder(row, A.TUnit(span=span), span=span),
                                   A.Binder(A.ROW_ALONE, A.TUnit(span=span), span=span), span=span)
        return Translation(self.decls, node, self.libraries)

    def statement(self, stmt, scope):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            return self.bind(stmt.targets[0].id, stmt.value, stmt, scope)
        if isinstance(stmt, ast.FunctionDef) and not stmt.decorator_list:
            return self.define_helper(stmt, scope)
        self.numpy_unpacked(stmt, scope)
        self.refuse_require(stmt, scope)
        raise self.not_read(stmt, f'`{self.text(stmt).splitlines()[0]}`')

    def guard_still_holds(self, stmt, scope):
        """A `marble.require(...)` read as a minimum when the program was decorated must call marble.require as the
        body binds it now: Python runs whatever the name is bound to when the body runs."""
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
            return  # `if n < 2: raise ...`, which calls nothing
        if self.called_object(stmt.value.func, scope) is not N.require:
            raise error_at('parse', f'`{self.text(stmt.value.func)}` is no longer `marble.require` (it was when the '
                                    f'program was decorated), and calling another function as a statement is not '
                                    f'part of the Python that a @marble.program reads', self.span(stmt))

    def refuse_require(self, stmt, scope):
        """A `require` where MARBLE cannot hold it (in a helper, not at the top) and an `assert`, refused."""
        if isinstance(stmt, ast.Assert):
            raise error_at('domain', 'an `assert` in a program never runs, since the program is read, not run: write '
                                     '`marble.require(...)`', self.span(stmt))
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if self.called_object(stmt.value.func, scope) is N.require:
                raise error_at('domain', 'MARBLE can only require a size to be at least a number, at the top of the '
                                         'program\'s body, as `marble.require(n >= 2)`', self.span(stmt))

    # ------------------------------------------------------------ bindings

    def bind(self, python: str, value, stmt, scope):
        from marble_quantum.python.translate import Binding, VALUE_FORMS
        span = self.span(stmt)
        if isinstance(value, ast.Lambda):
            return self.define_helper(value, scope, python)
        if self.is_product_comprehension(value):
            types = []
            inner = scope
            for gen in value.generators:
                types.append(self.index_set(gen.iter, inner))
            name = self.decl_name(python)
            self.decls.append(A.TypeDecl(name, A.TProduct(tuple(types), span=self.span(value)), span=span))
            self.rebind(scope, python, Binding('indexset', A.TName(name)))
            return None
        if isinstance(value, ast.Call):
            obj = self.called_object(value.func, scope)
            if obj is not None:
                if obj is range or obj is itertools.product:
                    if obj is itertools.product:
                        raise error_at('type', f'`{python} = itertools.product(...)` names an iterator, which Python '
                                               f'uses up in its first loop: loop over `itertools.product(...)` where '
                                               f'it is written, or name a list of tuples, as `[(a, b) for a in ... for '
                                               f'b in ...]`', self.span(value))
                    t = self.index_set(value, scope)
                    name = self.decl_name(python)
                    self.decls.append(A.TypeDecl(name, t, span=span))
                    self.rebind(scope, python, Binding('indexset', A.TName(name)))
                    return None
                if isinstance(obj, type) and issubclass(obj, N.Library) and obj is not N.Library:
                    return self.use_library(python, obj, value, stmt, scope)
        if isinstance(value, ast.List) and not (len(value.elts) == 1 and isinstance(value.elts[0], ast.ListComp)):
            return self.table(python, value, stmt, scope)
        t = self.expr(value, scope)
        if t.form == 'array':   # held as it is: each use reads its entries (an array is no MARBLE value)
            self.rebind(scope, python, Binding(t.form, obj=t))
            return None
        if t.form not in VALUE_FORMS:
            if t.form == 'object':
                binding = Binding('object', obj=t.obj)
            elif t.form == 'indexset':
                name = self.decl_name(python)
                self.decls.append(A.TypeDecl(name, t.node, span=span))
                binding = Binding('indexset', A.TName(name))
            else:
                binding = Binding(t.form, obj=t.obj)  # another name for the same table, helper or library
            self.rebind(scope, python, binding)
            return None
        name = self.decl_name(python)
        self.decls.append(A.DefDecl(name, None, t.node, span=span))
        if isinstance(value, ast.Tuple) and isinstance(t.node, A.Tuple) and \
                not any(isinstance(e, (ast.Tuple, ast.Starred)) for e in value.elts):
            # a tuple of numbers: also read at a variable, as a list is (translate_tables.py)
            integers = all(self.can_be_integer(e, scope) for e in value.elts)
            self.sequences[name] = 'integers' if integers else 'numbers'
        self.rebind(scope, python, Binding('value', A.Name(name), t.form, obj=t.obj if t.form == 'list' else None,
                                           integer=self.can_be_integer(value, scope)))
        return None

    @staticmethod
    def is_product_comprehension(node) -> bool:
        """`[(a, b) for a in ... for b in ...]`: a named list of tuples of its variables, in order."""
        if not isinstance(node, ast.ListComp) or not isinstance(node.elt, ast.Tuple) or len(node.generators) < 2:
            return False
        targets = [g.target.id if isinstance(g.target, ast.Name) and not g.ifs else None for g in node.generators]
        names = [e.id if isinstance(e, ast.Name) else None for e in node.elt.elts]
        return None not in targets and targets == names and len(set(targets)) == len(targets)

    def can_be_integer(self, node, scope) -> bool:
        """Whether this Python expression has integer operands. The checker decides powers on the domain."""
        whole = self.whole_if(node, scope)
        return whole is not None and self.settled(whole)

    def whole_if(self, node, scope):
        """What makes this Python expression a whole number: None where nothing does, ALWAYS where it has integer
        operands as it is written, and in a helper's body a Whole that names what the call decides (the helper's
        parameters, and the locals bound to them). It reads the expression once and asks no call anything."""
        from marble_quantum.python.translate_helpers import ALWAYS, Whole
        pending, needs = [node], []
        while pending:
            n = pending.pop()
            if isinstance(n, ast.Constant):
                ok = type(n.value) is int
            elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd, ast.Invert)):
                pending.append(n.operand)
                continue
            elif isinstance(n, ast.BinOp) and not isinstance(n.op, (ast.Div, ast.MatMult)):
                pending.extend((n.left, n.right))
                continue
            elif isinstance(n, ast.Name):
                try:
                    b = self.lookup(n.id, n, scope)
                except MarbleError:
                    return None
                if b.whole is not None:
                    needs.append(b.whole)
                    continue
                ok = (b.kind == 'value' and b.integer) or (b.kind == 'object' and type(b.obj) is int)
            elif isinstance(n, ast.Subscript):
                base = n
                while isinstance(base, ast.Subscript):
                    base = base.value
                t = self.expr(base, scope) if isinstance(base, (ast.Name, ast.Attribute)) else None
                ok = t is not None and (t.form == 'table' and t.obj.integer or t.form == 'tuple')
            else:
                ok = False
            if not ok:
                return None
        if not needs:
            return ALWAYS
        return needs[0] if len(needs) == 1 and isinstance(needs[0], Whole) else Whole(tuple(needs))
