"""The translator's libraries (translate.py): a `class Pauli(marble.Library)`, whose `__init__(self, R)` stores its index
sets and whose methods return matrices or numbers, is a MARBLE library `library Pauli(R)` with a definition a method;
`q = Pauli(range(2 ** n))` is `use Pauli(Qubits n) as q`, and `q.Z(p)` is `q.Z(p)`.
"""
from __future__ import annotations

import ast
import types
from dataclasses import dataclass

from marble_quantum.python import arrays as R
from marble_quantum.diagnostics import error_at
from marble_quantum.python.scopes import closure_cells
from marble_quantum.python.definitions import find_class, find_function
from marble_quantum.python.translate_statements import _assigned_names, _docstring
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.traversal import call, iterative


@dataclass(eq=False)
class LibraryInfo:
    cls: type
    name: str
    params: tuple                 # the index sets __init__ stores, as the library's type parameters
    stored: dict                  # attribute -> type parameter
    methods: dict                 # Python name -> (MARBLE name, parameters, form)
    library: object = None


@dataclass(frozen=True)
class LibraryUse:
    info: LibraryInfo
    qualifier: str


class Libraries:
    """Uses the Translator's names and scopes (translate.py), its expressions and its helpers' bodies."""

    def use_library(self, python: str, cls, value, stmt, scope):
        from marble_quantum.python.translate import Binding
        info = self.library_info(cls, value)
        if value.keywords or len(value.args) != len(info.params):
            raise error_at('def', f'`{cls.__name__}` takes {len(info.params)} index set'
                                  f'{"s" if len(info.params) != 1 else ""}', self.span(value))
        types = tuple(self.index_set(arg, scope) for arg in value.args)
        qualifier = self.decl_name(python)
        self.decls.append(A.UseDecl(info.name, types, qualifier, span=self.span(stmt)))
        self.rebind(scope, python, Binding('library', obj=LibraryUse(info, qualifier)))

    def library_info(self, cls, at):
        """The library a class is, translated once: its methods as the class holds them now (a method rebound since
        the class statement is the function Python calls, a deleted one is gone), each read from its own definition
        with its own module's globals and its own closure."""
        from marble_quantum.python.translate import Binding, CONDITION, Declarations, Scope, marble_name_ok
        known = self.library_infos.get(id(cls))
        if known is not None:
            return known[1]
        csource, cdef = find_class(cls)
        self.sources.add(csource.file, csource.text)
        members = {name: fn for name, fn in vars(cls).items() if not (name.startswith('__') and name.endswith('__'))}
        init = vars(cls).get('__init__')
        if not isinstance(init, types.FunctionType) or \
                not all(isinstance(fn, types.FunctionType) for fn in members.values()):
            raise error_at('def', 'a library class holds `__init__(self, ...)`, which stores its index sets, and '
                                  'methods, and nothing else', csource.span(cdef))
        isource, idef = self._method_def(init)
        params = tuple(a.arg for a in idef.args.args[1:])
        stored = {}
        for stmt in idef.body:
            if _docstring(stmt):
                continue
            target = stmt.targets[0] if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else None
            if not (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and
                    target.value.id == idef.args.args[0].arg and isinstance(stmt.value, ast.Name) and
                    stmt.value.id in params):
                raise error_at('def', '`__init__` of a library stores its index sets, as `self.R = R`, and does '
                                      'nothing else', isource.span(stmt))
            stored[target.attr] = stmt.value.id
        # one library a class: a class named like another one met before (from another module) gets a fresh name
        name = self.kept_name(cls.__name__, self.library_names)
        self.library_names.add(name)
        info = LibraryInfo(cls, name, params, stored, {})
        self.library_infos[id(cls)] = (cls, info)
        for python in members:       # a method keeps its name where MARBLE can spell it; no renamed one takes it
            if marble_name_ok(python):
                self.fresh.taken.add(python)
        names = {python: python if marble_name_ok(python) else self.fresh_name(python) for python in members}
        # the class's own list: its parameters and members declared from the start (no helper or table it declares
        # takes one of their names), its own module objects
        own = set(params) | set(names.values())
        enclosing_declarations, self.declaring = self.declaring, Declarations(declared=set(own), reserved=set(own))
        source_before, self.current_source = self.current_source, csource
        written = set(params) | {n.id for n in ast.walk(idef) if isinstance(n, ast.Name)}
        try:
            for python, fn in members.items():
                source, fdef = self._method_def(fn)
                self.current_source = source
                body = fdef.body if isinstance(fdef, ast.FunctionDef) else [ast.Return(fdef.body)]
                written |= {n.id for n in ast.walk(fdef) if isinstance(n, ast.Name)}
                python_params = tuple(a.arg for a in fdef.args.args[1:])
                mparams = tuple(self.bound_name(p) for p in python_params)  # never a member's name, which it hides
                module = Scope(None, 'module', module=fn.__globals__, closure=closure_cells(fn), source=source)
                mscope = Scope(module, 'library', {fdef.args.args[0].arg: Binding('self', obj=info)}, frozenset())
                scope = Scope(mscope, 'helper', {p: Binding('value', A.Name(q), 'tuple')
                                                 for p, q in zip(python_params, mparams)}, _assigned_names(body))
                t = self.helper_body(body, scope, False)
                if t.form == 'array':   # a numpy array returned by a library's method: not read
                    self.read_numpy = True
                    raise error_at('type', f'`{python}` of `{cls.__name__}`: {R.STATEMENT}', source.span(fdef))
                node = A.Bracket(t.node, span=t.node.span) if t.form == CONDITION else t.node
                info.methods[python] = (names[python], mparams, 'number' if t.form == CONDITION else t.form)
                self.decls.append(A.DefDecl(names[python], mparams or None, node, span=source.span(fdef)))
            info.library = A.Library(name, params, tuple(self.decls), span=csource.span(cdef),
                                     names_written=frozenset(written))
        finally:
            self.declaring = enclosing_declarations
            self.current_source = source_before
        self.libraries[name] = info.library
        return info

    def _method_def(self, fn):
        """A method's own definition (a `def` or a lambda, wherever it is written), read where Python reads it."""
        source, fdef = find_function(fn)
        self.sources.add(source.file, source.text)
        args = fdef.args
        if getattr(fdef, 'decorator_list', None) or args.vararg or args.kwarg or args.kwonlyargs or args.defaults or \
                args.posonlyargs or not args.args:
            raise error_at('def', 'a library method takes `self` and plain arguments, and no decorators',
                           source.span(fdef))
        return source, fdef

    def library_attribute(self, base, attr, node):
        if base.form == 'self':
            info = base.obj
            if attr in info.stored:
                return self.translated('indexset', A.TName(info.stored[attr], span=self.span(node)))
        raise error_at('def', f'`{self.text(node)}` is no index set of the library: a library\'s methods are called, '
                              f'as `q.Z(p)`', self.span(node))

    @iterative
    def method_call(self, base, attr, node, scope):
        if base.form == 'self':
            info, prefix = base.obj, ''
        else:
            info, prefix = base.obj.info, base.obj.qualifier + '.'
        method = info.methods.get(attr)
        if method is None:
            raise error_at('def', f'the library `{info.cls.__name__}` has no method `{attr}` (a method is defined '
                                  f'before it is called)', self.span(node))
        mname, mparams, form = method
        if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
            raise error_at('def', f'`{attr}` takes its arguments by position', self.span(node))
        args = []
        for arg in node.args:
            args.append((yield call(self.scalar, arg, scope, 'a library method takes a number')).node)
        span = self.span(node)
        made = A.Call(prefix + mname, tuple(args), span=span) if mparams or args else A.Name(prefix + mname, span=span)
        return self.translated(form, made)
