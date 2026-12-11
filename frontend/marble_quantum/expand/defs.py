"""Expansion of definitions, type aliases and libraries, plus the notation of `notation.py`.

The result is a program with only `param`, `const` and `table` declarations and a result expression, in which:
- every use of a definition is replaced by its body, with each argument substituted for its parameter. The
  substitution avoids capture: a bound variable of the body is renamed, deterministically, when an argument mentions it
  (a variable, a parameter, a const or a table);
- a closed argument that reaches the size of a Range of a definition's body is a parameter whose size the program gives
  (given.py), declared first: `Add(2^100)` compiles for every N, as `param N` does;
- every type alias and library type parameter is replaced by its type, and Qubits by Range;
- `use lib(t1, ..., tk)` adds the library's declarations at the point of the `use`; `use lib(...) as q` adds them under
  the qualifier q, written `q.X`;
- bit, !=, >, >=, multi-index lookups and binder lists are rewritten.

Scopes are described in scope.py, libraries in libraries.py, and substitution in substitute.py. A bound variable may
not reuse a name visible in its own file. A library's bound variables never clash with the program's names: when a
library's definition is expanded into the program, its binders that equal a name of the expanded program are renamed.

A use of a definition is its body, one object wherever it is used, with its root marked with the use (`frames`); a
node's chain of uses is the frames along its path, so an error inside an expanded definition is reported at the use.
The name errors are `error[def]`: a name declared twice in one scope, a name used before its declaration, a recursive
definition, a qualified name its namespace lacks, a binder that reuses a visible name.
"""
from __future__ import annotations

from pathlib import Path

from marble_quantum.diagnostics import MarbleError, Sources, error_at
from marble_quantum.expand.expressions import Expressions
from marble_quantum.expand.given import GivenSizes
from marble_quantum.expand.libraries import Libraries, LibraryFile
from marble_quantum.expand.scope import KIND_NAMES, Env, Expanded, FreshNames, Info, Scope, declared_names
from marble_quantum.expand.substitute import Substitution
from marble_quantum.syntax import ast as A
from marble_quantum.syntax import tree
from marble_quantum.syntax.spellings import NAME_SPELLINGS, call_advice
from marble_quantum.syntax.traversal import call, iterative


class Expander(Libraries, Substitution, Expressions, GivenSizes):
    def __init__(self, sources: Sources, program_path: Path | None, lib_dirs=(), fixed_sizes: bool = False,
                 python_libraries: dict | None = None):
        self.sources = sources
        self.python_libraries = dict(python_libraries or {})  # libraries a Python program defines as classes
        self.fixed_sizes = fixed_sizes             # no size given through a definition's argument (given.py)
        self.given_by_value: dict[int, str] = {}   # each given size's parameter, by value
        self.given_parts: dict = {}                # each given parameter: its definition's argument, and its Given
        self.given: dict = {}                      # the given parameters of the expanded program (after run)
        self.program_dir = program_path.parent if program_path is not None else None
        self.lib_dirs = [Path(d) for d in lib_dirs]
        self.libs: dict[str, LibraryFile] = {}
        self.lib_state: dict[str, str] = {}
        self.library_paths: dict = {}     # (library name, directory used from) -> its file
        self.exposed: dict[str, frozenset] = {}   # a library's file -> the names it exposes
        self.taken: set[str] = set()
        self.fresh: FreshNames | None = None
        self.out: list[A.Decl] = []
        self.instances: list = []                  # (library key, type arguments, exposed names)
        self.declared_tables: dict = {}            # each table of the expanded program so far, by its name there
        self.output_names: set[str] = set()        # names of the expanded program's tables
        self.program_declared: frozenset = frozenset()
        self.program_scope: Scope | None = None
        self.bodies: dict = {}                     # each definition's body, by the definition and its arguments
        self.expansions: dict = {}                 # each node's expansion, by its expansion key (expressions.py)
        self.first_equal_node = tree.share_equal_nodes(A.Node)

    # ------------------------------------------------------------ declarations

    @staticmethod
    def first_note(scope: Scope, name: str, by_use: str) -> list[str]:
        """Where `name` was first declared or brought in, as a note (empty when that has no span)."""
        first = scope.where.get(name)
        if first is None or first.span is None:
            return []
        how = by_use if isinstance(first, A.UseDecl) else 'first declared'
        return [f'{how} at {first.span.where()}']

    def declare(self, scope: Scope, info: Info, node, expose: bool = True) -> None:
        prev = scope.visible.get(info.name)
        if prev is not None:
            notes = self.first_note(scope, info.name, 'brought in by the `use`')
            if prev.kind == 'typeparam':
                raise error_at('def', f'`{info.name}` is already a type parameter of this library', node)
            raise error_at('def', f'`{info.name}` is declared twice; every name is declared once, in the program and '
                                  f'in everything it brings in', node, tuple(notes))
        scope.visible[info.name] = info
        scope.where[info.name] = node
        if expose:
            scope.exposed[info.name] = info

    def table_name(self, name: str, scope: Scope) -> str:
        """The table's name in the expanded program: its own, unless another table or a program name has it."""
        if scope.library is None or (name not in self.output_names and name not in self.program_declared):
            out = name
        else:
            out = self.fresh.fresh(name)
        self.output_names.add(out)
        return out

    @iterative
    def process(self, decls, scope: Scope) -> None:
        for d in decls:
            env = Env(scope)
            if isinstance(d, (A.ParamDecl, A.ConstDecl)):
                kind = 'param' if isinstance(d, A.ParamDecl) else 'const'
                for name in d.names:
                    self.declare(scope, Info(kind, name, d.span), d)
                self.out.append(d)
            elif isinstance(d, A.TableDecl):
                index_type = self.type_(d.index_type, env)
                entries = tuple(self.expr(e, env) for e in d.entries)
                out_name = self.table_name(d.name, scope)
                self.declare(scope, Info('table', d.name, d.span, out_name=out_name, library=scope.library), d)
                self.out.append(A.TableDecl(out_name, index_type, d.kind, entries, infer_index=d.infer_index, **A.at(d)))
                self.declared_tables[out_name] = self.out[-1]
            elif isinstance(d, A.TypeDecl):
                t = self.type_(d.type, env)
                self.declare(scope, Info('type', d.name, d.span, type=t, library=scope.library), d)
            elif isinstance(d, A.DefDecl):
                params = d.params
                if params is not None and len(set(params)) != len(params):
                    raise error_at('def', f'definition `{d.name}` names an argument twice', d)
                bound = dict.fromkeys(params or (), d)  # an argument is bound by its definition
                body = self.expr(d.body, Env(scope, bound, d.name))
                self.declare(scope, Info('def', d.name, d.span, params=params, body=body, library=scope.library), d)
            elif isinstance(d, A.UseDecl):
                yield call(self.use, d, scope, env)
            else:  # pragma: no cover
                raise TypeError(d)

    # ------------------------------------------------------------ names

    def undefined(self, name: str, node, env: Env, advice: str | None = None) -> MarbleError:
        notes = ()
        if env.scope.library is not None:
            notes = (f'library `{env.scope.library}` sees only its own declarations, its type parameters and what '
                     f'the libraries it uses expose',)
        if name == env.current_def:
            return error_at('def', f'`{name}` is used in its own definition; definitions are not recursive', node)
        if name in env.scope.file_declared:
            return error_at('def', f'`{name}` is used before it is defined; a name is used only after its '
                                   f'declaration, and definitions are not recursive', node)
        message = f'`{name}` is not defined'
        if isinstance(node, A.Call) and node.name == name:
            message = call_advice(name, node.args) or message
        if advice:
            message += '; ' + advice
        elif isinstance(node, A.Name) and node.name == name and name in NAME_SPELLINGS:
            message += '; ' + NAME_SPELLINGS[name]
        return error_at('def', message, node, notes)

    def lookup(self, name: str, node, env: Env) -> Info:
        if '.' in name:
            q, _, rest = name.partition('.')
            qi = env.visible.get(q)
            if qi is not None and qi.kind == 'qualifier':
                info = qi.namespace.get(rest)
                if info is not None:
                    return info
                # In lib.A.T, lib.A must exist before we suggest its transpose.
                operand_exists = rest.endswith('.T') and rest[:-2] in qi.namespace
                message = f'`{name}` names nothing: library `{qi.lib_use}`, used as `{q}`, has no declaration `{rest}`'
            else:
                operand_exists = rest == 'T' and (qi is not None or q in env.bound)
                if qi is None and not (operand_exists and isinstance(node, A.Name)):
                    raise self.undefined(q, node, env)
                kind = KIND_NAMES[qi.kind] if qi is not None else 'variable'
                message = f'`{q}` is a {kind}, not a qualifier, so `{name}` names nothing'
            if isinstance(node, A.Name) and operand_exists:
                message += f'; for a matrix transpose write `transpose({name[:-2]})`'
            raise error_at('def', message, node)
        info = env.visible.get(name)
        if info is None:
            raise self.undefined(name, node, env)
        return info

    def check_binder(self, name: str, node, env: Env | None = None) -> None:
        names = env.scope.file_names if env is not None else self.program_scope.file_names
        if name in names:
            raise error_at('def', f'the bound variable `{name}` reuses the name `{name}`, which is declared or brought '
                                  f'in by a `use` in this file', node)

    # ------------------------------------------------------------ driver

    def start(self, prog: A.Program, display: str) -> Scope:
        """Load the libraries and set up the program's scope."""
        self.load(prog.decls, self.program_dir)
        self.fresh = FreshNames(self.taken)
        self.program_declared = frozenset(declared_names(prog.decls))
        self.program_scope = Scope(display, self.program_dir, None, self.file_names(prog.decls, self.program_dir),
                                   self.program_declared)
        return self.program_scope

    def run(self, prog: A.Program, display: str) -> A.Program:
        scope = self.start(prog, display)
        self.process(prog.decls, scope)
        result = self.expr(prog.result, Env(scope))
        decls, result, self.given = self.with_given(self.out, result)
        return A.Program(decls, result, **A.at(prog))

    def env(self, bound=()) -> Env:
        """An environment in the program's scope (after run), for expressions written outside the program."""
        return Env(self.program_scope, dict.fromkeys(bound))


def expand(prog: A.Program, sources: Sources, path: str | Path | None = None, lib_dirs=(),
           fixed_sizes: bool = False, python_libraries: dict | None = None) -> Expanded:
    """Expand a parsed program. `path` locates libraries beside the program; `lib_dirs` are the --lib directories. With
    `fixed_sizes`, no size is given through a definition's argument (given.py): the arguments are substituted.
    `python_libraries` are the libraries a Python program defines as classes, translated (marble.python), by name."""
    p = Path(path) if path is not None else None
    ex = Expander(sources, p, lib_dirs, fixed_sizes, python_libraries)
    display = prog.span.file if prog.span is not None else (str(path) if path is not None else '<program>')
    ex.note_names(prog.names_written)
    out = ex.run(prog, display)
    return Expanded(out, sources, frozenset(ex.fresh.taken), display, ex.given)
