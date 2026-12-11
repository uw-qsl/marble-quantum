"""Libraries: finding a library's file, loading it and the libraries it uses, and
instantiating it once per list of types (marble.types.written_types: guards counted), so identical uses count once.

A library is looked for beside the file that uses it, beside the program, in each --lib directory, and in the
repository's lib/ directory, in that order; a library written as a Python class (marble.python) is given translated.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from marble_quantum.diagnostics import MarbleError, error_at
from marble_quantum.expand.scope import Env, Info, Scope, declared_names, display_path
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.parser import parse_library
from marble_quantum.syntax.traversal import call, iterative

# The built-in libraries (pauli.mb): inside an installed package (marble_quantum/lib, where the wheel puts them), and
# beside the package in a checkout (frontend/lib).
_PACKAGE = Path(__file__).resolve().parent.parent
REPO_LIB = _PACKAGE / 'lib' if (_PACKAGE / 'lib').is_dir() else _PACKAGE.parent / 'lib'


@dataclass
class LibraryFile:
    ast: A.Library
    display: str
    directory: Path


class Libraries:
    """Library loading for the Expander (defs.py). Uses self.sources, self.program_dir, self.lib_dirs, self.libs,
    self.lib_state, self.taken, self.instances, self.declared_tables, self.process, self.declare,
    self.python_libraries (each library a Python program defines as a class, by name, translated), and its two
    memos: self.library_paths (a library's file by name and directory) and self.exposed (a library's names)."""

    def note_names(self, names_written: frozenset[str]) -> None:
        """The names a file writes (as its parser read them: A.Program.names_written), which fresh names avoid."""
        self.taken.update(names_written)

    def library_path(self, use: A.UseDecl, using_dir: Path | None) -> Path:
        """The library's file, looked for once for each name and directory it is used from."""
        key = (use.name, using_dir)
        found = self.library_paths.get(key)
        if found is None:
            found = self.library_paths[key] = self.find_library(use, using_dir)
        return found

    def find_library(self, use: A.UseDecl, using_dir: Path | None) -> Path:
        dirs: list[Path] = []
        for d in [using_dir, self.program_dir, *self.lib_dirs, REPO_LIB]:
            if d is not None and d not in dirs:
                dirs.append(d)
        for d in dirs:
            p = d / f'{use.name}.mb'
            if p.is_file():
                return p
        where = ', '.join(display_path(d) for d in dirs)
        raise error_at('def', f'library `{use.name}` not found: there is no `{use.name}.mb` in {where}', use)

    def key_of(self, use: A.UseDecl, using_dir: Path | None) -> str:
        if use.name in self.python_libraries:
            return f'python:{use.name}'
        return str(self.library_path(use, using_dir).resolve())

    @iterative
    def load(self, decls, using_dir: Path | None) -> None:
        for d in decls:
            if not isinstance(d, A.UseDecl):
                continue
            python = self.python_libraries.get(d.name)
            path = self.library_path(d, using_dir) if python is None else None
            key = f'python:{d.name}' if python is not None else str(path.resolve())
            state = self.lib_state.get(key)
            if state == 'loading':
                raise error_at('def', f'library `{d.name}` uses itself, through a cycle of `use` declarations', d)
            if state == 'done':
                continue
            self.lib_state[key] = 'loading'
            if python is not None:  # a library written as a Python class (marble.python), already translated
                lib, display, directory = python, python.span.file if python.span else '<python>', None
            else:
                display = display_path(path)
                text = path.read_text()
                self.sources.add(display, text)
                lib = parse_library(text, display)
                directory = path.parent
            if lib.name != d.name:
                raise error_at('def', f'the file `{display}` declares library `{lib.name}`, not `{d.name}`', d)
            if len(set(lib.params)) != len(lib.params):
                raise MarbleError('def', f'library `{lib.name}` names a type parameter twice', lib.span)
            for decl in lib.decls:
                if isinstance(decl, (A.ParamDecl, A.ConstDecl)):
                    raise error_at('parse', 'a library declares only `type`, `table`, `def` and `use`', decl)
            self.note_names(lib.names_written)
            self.libs[key] = LibraryFile(lib, display, directory)
            yield call(self.load, lib.decls, directory)
            self.lib_state[key] = 'done'

    @iterative
    def exposed_names(self, key: str) -> frozenset:
        """The names a library exposes, read from its text once: its declarations and its unqualified uses'
        exposures."""
        known = self.exposed.get(key)
        if known is not None:
            return known
        lib = self.libs[key]
        qualifiers = {d.qualifier for d in lib.ast.decls if isinstance(d, A.UseDecl)}
        out = {n for n in declared_names(lib.ast.decls) if n not in qualifiers}
        for d in lib.ast.decls:
            if isinstance(d, A.UseDecl) and d.qualifier is None:
                out |= (yield call(self.exposed_names, self.key_of(d, lib.directory)))
        self.exposed[key] = frozenset(out)
        return self.exposed[key]

    def file_names(self, decls, directory: Path | None) -> frozenset:
        """Every name visible somewhere in a file: what it declares, and what its unqualified uses bring in."""
        out = set(declared_names(decls))
        for d in decls:
            if isinstance(d, A.UseDecl) and d.qualifier is None:
                out |= self.exposed_names(self.key_of(d, directory))
        return frozenset(out)

    @iterative
    def use(self, d: A.UseDecl, scope: Scope, env: Env) -> None:
        args = tuple(self.type_(t, env) for t in d.args)
        key = self.key_of(d, scope.directory)
        lib = self.libs[key]
        if len(args) != len(lib.ast.params):
            n = len(lib.ast.params)
            raise error_at('def', f'library `{d.name}` takes {n} type argument{"s" if n != 1 else ""}, '
                                  f'not {len(args)}', d)
        inst = yield call(self.instance, key, lib, args, d)
        if d.qualifier is not None:
            self.declare(scope, Info('qualifier', d.qualifier, d.span, namespace=inst, lib_use=d.name,
                                     library=scope.library), d, expose=False)
            return
        for name, info in inst.items():
            prev = scope.visible.get(name)
            if prev is info:
                continue  # an identical use: the same declaration, counted once
            if prev is not None:
                notes = self.first_note(scope, name, 'first brought in by the `use`')
                notes.append(f'to use the library at both, write each use under a qualifier, as in `use {d.name}(...) '
                             f'as q`, and write `q.{name}`; to use it once, write the two type arguments alike')
                raise error_at('def', f'`{name}` is declared twice: this `use` brings it in again, from library '
                                      f'`{d.name}` at type arguments not shown to be one type with the first use\'s', d,
                               tuple(notes))
            scope.visible[name] = info
            scope.where[name] = d
            scope.exposed[name] = info

    @iterative
    def instance(self, key: str, lib: LibraryFile, args, use: A.UseDecl) -> dict:
        """The library's exposed declarations at these type arguments, instantiated once per list of types: a use whose
        type arguments are, one by one, one type with an earlier use's (written_types.are_one_type) gets the earlier
        use's instance."""
        from marble_quantum.types.written_types import are_one_type
        for k, a, inst in self.instances:
            if k == key and len(a) == len(args) and all(are_one_type(x, y, self.declared_tables)
                                                        for x, y in zip(a, args)):
                return inst
        scope = Scope(lib.display, lib.directory, lib.ast.name, self.file_names(lib.ast.decls, lib.directory),
                      frozenset(declared_names(lib.ast.decls)))
        for p, t in zip(lib.ast.params, args):
            scope.visible[p] = Info('typeparam', p, use.span, type=t)
            scope.where[p] = use
        yield call(self.process, lib.ast.decls, scope)
        inst = dict(scope.exposed)
        self.instances.append((key, args, inst))
        return inst

