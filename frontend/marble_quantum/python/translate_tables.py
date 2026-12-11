"""The translator's tables (translate.py): a literal list as a MARBLE table, a list, tuple, range or integer array read
from the module as a table or an index set (each declared once), and subscripts: a table's entry, a tuple's component.
"""
from __future__ import annotations

import ast
from decimal import Decimal
from fractions import Fraction

from marble_quantum.diagnostics import MarbleError, error_at
from marble_quantum.python import arrays as R
from marble_quantum.python.arrays import STATEMENT
from marble_quantum.python import exact as X
from marble_quantum.python.translated import Site
from marble_quantum.python import translate_table_graph as table_graph
from marble_quantum.python.signature import written_int
from marble_quantum.python.translate_expressions import _is_int_constant
from marble_quantum.python.value_entry import entered
from marble_quantum.python.values import inexact_refusal
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.traversal import call, iterative



class Tables:
    """Uses the Translator's names and scopes (translate.py) and its expressions (translate_expressions.py)."""

    # ------------------------------------------------------------ tables

    def table(self, python: str, node, stmt, scope):
        from marble_quantum.python.translate import Binding
        info = self.declared_table(lambda: self.decl_name(python), node, self.span(stmt), scope)
        self.rebind(scope, python, Binding('table', obj=info))

    def declared_table(self, name, node, span, scope):
        """A literal (nested) list declared as a table, named by `name()` once its entries are read."""
        from marble_quantum.python.translate import TableInfo
        shape, entries = self.list_shape(node)
        values = [self.scalar(e, scope, 'a list\'s entry is read').node for e in entries]
        integer = all(self.can_be_integer(e, scope) for e in entries)
        name = name()
        index = self.table_type(shape, self.span(node))
        infer_index = integer and any(isinstance(n, (A.Name, A.Call)) or (isinstance(n, A.BinOp) and n.op == '^')
                                      for n in A.tree.walk(lambda n: values if n is values else A.children(n), values))
        self.decls.append(A.TableDecl(name, index, 'Index' if integer else 'Value', tuple(values),
                                      infer_index=infer_index, span=span))
        self.python_lists[name] = (self.text(node), tuple(shape))
        return TableInfo(name, len(shape), integer, shape=tuple(shape))

    def list_shape(self, node):
        """A literal (nested) list's lengths, outermost first, and its entries in Python's order."""
        shape, level = self.shape_of(node, lambda x: isinstance(x, ast.List), lambda x: x.elts,
                                     'the rows of a nested list', node)
        if any(isinstance(x, (ast.List, ast.ListComp)) for x in level):
            raise error_at('table-length', 'a nested list mixes rows and entries', self.span(node))
        return shape, level

    def shape_of(self, rows, is_row, items, what: str, node):
        """A nested list's lengths, outermost first, and its entries in Python's order: each level's rows of one
        length, and no level empty (a table has an entry at each index)."""
        shape, level = [], [rows]
        while level and all(is_row(x) for x in level):
            lengths = {len(items(x)) for x in level}
            if len(lengths) != 1:
                raise error_at('table-length', f'{what} have different lengths', self.span(node))
            shape.append(lengths.pop())
            level = [e for x in level for e in items(x)]
        if not level:
            raise error_at('table-length', 'a table read from an empty list has no entry to read: give the list at '
                                           'least one entry on each level', self.span(node))
        return shape, level

    @staticmethod
    def table_type(shape, span):
        axes = tuple(A.TRange(A.Num(n, span=span), span=span) for n in shape)
        return axes[0] if len(axes) == 1 else A.TProduct(axes, span=span)

    def module_value(self, value, node):
        """A list, tuple, range or integer array read from the module: a table or an index set, declared once."""
        from marble_quantum.python.translate import Binding, TableInfo
        known = self.module_objects.get(id(value))
        if known is not None:
            return known[1]
        span = self.span(node)
        if isinstance(value, range):
            if value.start != 0 or value.step != 1:
                raise self.not_read(node, f'the range `{value!r}` (a module-level range is read from 0, by 1)',
                                    'name `range(count)` and write `start + step * k` where its variable `k` is used')
            binding = Binding('indexset', A.TRange(A.Num(max(value.stop, 0), span=span), span=span))
        else:
            rows = value
            if hasattr(value, 'dtype') and hasattr(value, 'tolist'):
                kind = getattr(value.dtype, 'kind', '')
                rows = value.tolist()
                flat = rows if getattr(value, 'ndim', 3) == 1 else [x for row in rows for x in row] \
                    if getattr(value, 'ndim', 3) == 2 else []
                whole = kind in 'bf' and all(float(x).is_integer() for x in flat) or \
                    kind == 'c' and all(complex(x).real.is_integer() and complex(x).imag.is_integer() for x in flat)
                if kind not in 'iuO' and not whole or getattr(value, 'ndim', 3) > 2:   # floats, or three axes
                    self.read_numpy = True
                    raise R.unavailable(Site(self, node))

                def exact(x):   # a whole number of a float, bool or complex array: exactly that number
                    if kind == 'c':
                        z = complex(x)
                        return int(z.real) + int(z.imag) * X.i if z.imag else int(z.real)
                    return int(x) if kind in 'bf' else x
                rows = [exact(x) for x in rows] if value.ndim == 1 else [[exact(x) for x in row] for row in rows]
                numpy_array = True
                mask = kind == 'b'   # a module's array of bools: a mask
            else:
                numpy_array, mask = False, False
            text = self.text(node)
            levels, shared = table_graph.levels(rows, self.budget, text, span)
            shape = [width for width, _ in levels]
            leaves = levels[-1][1]
            integer = all(type(e) is int for row in leaves for e in row)
            name = self.decl_name(text if text.isidentifier() else 'table', fresh=True)
            if shared:
                entries, graph = table_graph.declarations(levels, name, self.table_type,
                                                          lambda base: self.decl_name(base, fresh=True),
                                                          lambda entry: self.module_number(entry, node), span, integer)
                self.decls.extend(entries)
            else:
                entries = tuple(self.module_number(e, node) for row in leaves for e in row)
                self.decls.append(A.TableDecl(name, self.table_type(shape, span), 'Index' if integer else 'Value',
                                              entries, span=span))
                graph = ()
            binding = Binding('table', obj=TableInfo(name, len(shape), integer, graph, tuple(shape)))
            self.python_lists[name] = (text, tuple(shape))
            if numpy_array:
                self.array_tables[name] = mask   # read as an array where numpy would read it, a mask if of bools
        self.module_objects[id(value)] = (value, binding)
        return binding

    def module_number(self, value, node) -> A.Expr:
        refusal = inexact_refusal(value, f'(an entry of `{self.text(node)}`)')
        if refusal is not None:
            refusal.span = self.span(node)
            raise refusal
        if not ((isinstance(value, X.Exact) and not value.free) or type(value) is int or
                isinstance(value, (Fraction, Decimal))):
            raise error_at('type', f'`{self.text(node)}` holds a {type(value).__name__}, not a number', self.span(node))
        return entered(value, f'of an entry of `{self.text(node)}`', self.budget, self.span(node),
                       index=type(value) is int)

    # ------------------------------------------------------------ a named tuple of numbers, read as a list is

    def sequence_length(self, t) -> int | None:
        """The length of a tuple the program names (`first = (3, 1, 0, -2)`), None for anything else."""
        named = isinstance(t.node, A.Name) and self.sequences.get(t.node.name)
        return len(self.definitions()[t.node.name].items) if named else None

    def sequence_table(self, name: str, span) -> str:
        """The table of a named tuple's entries, declared the first time one is read at a variable."""
        key = ('sequence', name)
        known = self.module_objects.get(key)
        if known is None:
            items = self.definitions()[name].items
            table = self.decl_name(name, fresh=True)
            kind = 'Index' if self.sequences[name] == 'integers' else 'Value'
            self.decls.append(A.TableDecl(table, self.table_type((len(items),), span), kind, items, span=span))
            self.python_lists[table] = (name, (len(items),))
            known = self.module_objects[key] = (None, table)
        return known[1]

    # ------------------------------------------------------------ a table's entry, and a table as a matrix

    def table_entry(self, info, args, checks, span) -> A.Expr:
        """The entry of a table at `args`; `checks[k](width)` says whether the k-th subscript is known to be below
        `width` (a table whose rows are shared guards each subscript that is not)."""
        if not info.graph:
            return A.Lookup(info.name, tuple(args), span=span)

        def guard_table(width):
            key = ('table extent', width)
            known = self.module_objects.get(key)
            if known is None:
                name = self.decl_name('rows', fresh=True)
                ones = (A.Num(1, span=span),) * width
                self.decls.append(A.TableDecl(name, self.table_type((width,), span), 'Index', ones, span=span))
                known = self.module_objects[key] = (None, name)
            return known[1]
        return table_graph.lookup(info.graph, args, checks, guard_table, span)

    def matrix_shape(self, shape, node):
        """The rows and columns of a list read as a matrix: a list of rows, or a flat list (a column: None columns)."""
        if len(shape) > 2:
            raise error_at('type', f'`{self.text(node)}` is nested {len(shape)} deep: a matrix is a list of rows, as '
                                   f'`[[1, 0], [0, -1]]`, or a flat list (a column)', self.span(node))
        return shape[0], shape[1] if len(shape) == 2 else None

    def matrix_binders(self, rows, cols, span, names):
        """The row and column variables of a literal matrix: `Range rows` and `Range cols` (no columns: one, Unit)."""
        row = A.Binder(names[0], A.TRange(A.Num(rows, span=span), span=span), span=span)
        if cols is None:
            return row, A.Binder(A.ROW_ALONE, A.TUnit(span=span), span=span)
        return row, A.Binder(names[1], A.TRange(A.Num(cols, span=span), span=span), span=span)

    def table_matrix(self, info, node, scope):
        """A table read as a matrix, the list of its rows: a table over pairs, or a flat one (a column)."""
        from marble_quantum.python.translate import LIST, Scope
        span = self.span(node)
        rows, cols = self.matrix_shape(info.shape, node)
        inner = Scope(scope, 'comprehension')
        row, col = self.matrix_binders(rows, cols, span, (self.binder_name('i', inner), self.binder_name('j', inner)))
        args = [A.Name(row.name, span=span)] + ([A.Name(col.name, span=span)] if cols is not None else [])
        checks = [lambda width, size=size: size <= width for size in info.shape]
        return self.translated(LIST, A.Comprehension(self.table_entry(info, args, checks, span), row, col, span=span))

    @iterative
    def literal_rows(self, node, scope):
        """A literal (nested) list as the list of its rows. Where its entries can read no bound variable (in the
        program's body) it is a table read as a matrix; inside a loop or a helper, whose variables its entries may
        read, each entry is the matrix's at its row and column, by a conditional."""
        from marble_quantum.python.translate import LIST
        span = self.span(node)
        outer = scope
        while outer is not None and outer.kind == 'program':
            outer = outer.parent
        if outer is not None and outer.kind == 'module':
            info = self.declared_table(lambda: self.decl_name('table', fresh=True), node, span, scope)
            return self.table_matrix(info, node, scope)
        shape, written = self.list_shape(node)
        rows, cols = self.matrix_shape(shape, node)
        entries = []
        for entry in written:
            entries.append((yield call(self.scalar, entry, scope, 'a list\'s entry is read')).node)
        row, col = self.matrix_binders(rows, cols, span, (self.fresh_name('i'), self.fresh_name('j')))
        self.bound.update((row.name, col.name))

        def at(k):  # the entry's place: its row, and its column where the matrix has columns
            r, c = divmod(k, cols) if cols is not None else (k, None)
            here = A.Compare('==', A.Name(row.name, span=span), A.Num(r, span=span), span=span)
            if c is None:
                return here
            return A.And(here, A.Compare('==', A.Name(col.name, span=span), A.Num(c, span=span), span=span), span=span)
        body = entries[-1]
        for k in range(len(entries) - 2, -1, -1):
            body = A.If(at(k), entries[k], body, span=span)
        return self.translated(LIST, A.Comprehension(body, row, col, span=span))

    # ------------------------------------------------------------ subscripts: table entries and tuple components

    @iterative
    def e_Subscript(self, node, scope):
        from marble_quantum.python.translate import TUPLE, VALUE_FORMS
        indices, levels, base, unread = [], [], node, None
        while isinstance(base, ast.Subscript):
            if isinstance(base.slice, (ast.Slice, ast.Tuple)) and unread is None:
                unread = base   # read only on a numpy array: refused on anything else
            indices.append(base.slice)
            levels.append(base)
            base = base.value
        indices.reverse()
        levels.reverse()
        try:
            t = yield call(self.expr, base, scope)
        except MarbleError as err:
            if unread is not None and STATEMENT not in err.message:   # the numpy translation's refusal stands
                raise self.not_read(unread) from None
            raise
        if t.form == 'array' or t.form == 'table' and t.obj.name in self.array_tables and \
                (unread is not None or len(indices) < t.obj.dims):   # a module array's part (a row): numpy's
            if t.form == 'table':
                t = self.table_array(t.obj, Site(self, base))
            return (yield call(self.array_subscript, t, levels, scope))
        if unread is not None:
            raise self.not_read(unread)
        if t.form == 'table':
            args = []
            for index in indices:
                args.append((yield call(self.scalar, index, scope, 'a list is read at a position (indexing by an '
                                                                   'array is not read)')).node)
            span = self.span(node)
            if t.obj.graph and len(args) != t.obj.dims:
                raise error_at('type', f'`{self.text(base)}` needs {t.obj.dims} subscripts, but has {len(args)}', span)
            checks = []
            for written, arg in zip(indices, args):
                if isinstance(written, ast.Name):
                    index_type = self.lookup(written.id, written, scope).index_type
                else:
                    index_type = None
                if isinstance(index_type, A.TRange) and isinstance(index_type.size, A.Num):
                    checks.append(lambda width, size=index_type.size.value: size <= width)
                elif isinstance(arg, A.Num):
                    checks.append(lambda width, index=arg.value: 0 <= index < width)
                else:
                    checks.append(lambda width: False)
            return self.translated('number', self.table_entry(t.obj, args, checks, span))
        if t.form in VALUE_FORMS:
            out = t.node
            if len(indices) == 1 and not _is_int_constant(indices[0]) and self.sequence_length(t) is not None:
                # a named tuple of numbers read at a variable: its entries as a table
                position = (yield call(self.scalar, indices[0], scope, 'a tuple is read at a position')).node
                return self.translated('number', A.Lookup(self.sequence_table(out.name, self.span(base)), (position,),
                                                          span=self.span(node)))
            for index in indices:
                position = written_int(index)
                if isinstance(out, A.Tuple) and position is not None:   # a written tuple: its item, as Python's
                    if not -len(out.items) <= position < len(out.items):
                        raise error_at('type', f'`{self.text(node)}` reads a tuple of {len(out.items)} at position '
                                               f'{position} (Python raises IndexError)', self.span(node))
                    out = out.items[position]
                    continue
                if not (_is_int_constant(index) and index.value >= 0):
                    raise self.not_read(index, f'the component `{self.text(index)}` of a tuple (a component is '
                                               f'written as a number, from 0)',
                                        f'write its position, as `{self.text(base)}[0]`')
                out = A.Proj(out, index.value + 1, span=self.span(base).to(self.span(index)).to(self.span(node)))
            return self.translated(TUPLE if isinstance(out, A.Tuple) else 'number', out)
        raise error_at('type', f'`{self.text(base)}` is {self.described(t)}: it has no entries to read',
                       self.span(node))
