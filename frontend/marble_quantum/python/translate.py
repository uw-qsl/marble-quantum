"""The translator: a decorated function's Python syntax to MARBLE's surface AST, with no MARBLE text in between.

It runs when the program is compiled (or its matrix asked for), as Python binds names when a function runs: helpers
defined later in the module and module-level values are read as they are then. Names are resolved by what they refer
to (Python's scopes: a comprehension's variables, the function's locals, its closure, the module, the builtins), never
by spelling. Every rebinding and every reused name gets its own MARBLE name, since MARBLE declares each name once:
`x = 1; x = x + 1` declares `x` and `x_1`. Helpers (a nested `def`, a `lambda`, a module-level function) become MARBLE
definitions with the bindings current where they are called (Python's late binding): a helper whose free names were
rebound since its last translation is translated again under a fresh name.

Each translated expression is an instance of the class of the Python type it holds (marble.python.translated; a numpy
array's is marble.python.arrays), named by its form (NUMBER, CONDITION, MATRIX, LIST, TUPLE below), so that Python's
meaning is kept where it differs from MARBLE's spelling: a condition used as a number is MARBLE's bracket, and a plain
list of rows takes no matrix arithmetic (Python would concatenate it). An operator is asked of its operands' classes, as
Python asks them. Walks are iterative (marble.syntax.traversal).
"""
from __future__ import annotations

import builtins
import re
from dataclasses import dataclass, field

from marble_quantum.diagnostics import MarbleError, Sources, error_at
from marble_quantum.expand.scope import FreshNames
from marble_quantum.python import advice
from marble_quantum.python.scopes import EMPTY_CELL
from marble_quantum.python.substitution import Writer
from marble_quantum.python.translated import Translated  # noqa: F401 (the translator's values, named here as before)
from marble_quantum.python.translate_arrays import Arrays
from marble_quantum.python.translate_calls import Calls
from marble_quantum.python.translate_expressions import Expressions
from marble_quantum.python.translate_helpers import Helpers
from marble_quantum.python.translate_libraries import Libraries
from marble_quantum.python.translate_statements import Statements
from marble_quantum.python.translate_tables import Tables
from marble_quantum.syntax import ast as A
from marble_quantum.syntax import tree
from marble_quantum.syntax.lexer import KEYWORDS

NUMBER, CONDITION, MATRIX, LIST, TUPLE = 'number', 'condition', 'matrix', 'list', 'tuple'
VALUE_FORMS = (NUMBER, CONDITION, MATRIX, LIST, TUPLE)
_MARBLE_NAME = re.compile(r'[A-Za-z][A-Za-z0-9_]*\Z')


def marble_name_ok(name: str) -> bool:
    """Whether a Python name can be a MARBLE name as it is: ASCII, starting with a letter, not a MARBLE keyword."""
    return bool(_MARBLE_NAME.match(name)) and name not in KEYWORDS


@dataclass(eq=False)
class Binding:
    """What a Python name refers to while translating."""
    kind: str                 # value, indexset, table, library, helper, object, self
    node: object = None       # value: the expression each use writes (a Name is copied with the use's span)
    form: str = NUMBER        # value: one of VALUE_FORMS
    obj: object = None        # helper: Helper; library: LibraryUse; table: TableInfo; object: the Python object
    integer: bool = False     # value: whether Python's type of it is int (an Integer table holds only those)
    whole: object = None      # in a helper's body, where the call decides that: a parameter, as (the call's
    #                           WholeArguments, the parameter), or a local's Whole (translate_helpers.py)
    index_type: A.Type | None = None   # a comprehension variable's declared range


class Unbound(Exception):
    """A local read before Python would have bound it: raised to put off a helper's translation to its call."""

    def __init__(self, name: str, node):
        super().__init__(name)
        self.name, self.node = name, node


@dataclass(eq=False)
class Scope:
    """One Python scope. `local_names` are the names Python makes local to a function: assigned somewhere in it, so
    read before their assignment they raise, whatever an outer scope binds."""
    parent: 'Scope | None'
    kind: str                 # program, helper, comprehension, module, library
    names: dict = field(default_factory=dict)
    local_names: frozenset = frozenset()
    module: dict | None = None   # module: its globals
    closure: dict | None = None  # module: the function's closure, by name
    source: object = None        # module, library: the ModuleSource its code is in


@dataclass(frozen=True)
class TableInfo:
    name: str                 # the MARBLE name
    dims: int                 # the subscripts it takes
    integer: bool             # an Integer (MARBLE Index) table
    graph: tuple = ()         # selectors for a table whose rows are shared
    shape: tuple = ()         # its lengths, outermost first


@dataclass(eq=False)
class Declarations:
    """One declaration list, the program's or a library class's: its declarations, the names it declares and the names
    its bound variables avoid, and the module objects translated into it (a function's helper, a list's table, a
    range's index set), by id. A list sees only its own declarations, so a module object used in two lists is
    declared in each."""
    decls: list = field(default_factory=list)
    declared: set = field(default_factory=set)
    reserved: set = field(default_factory=set)
    objects: dict = field(default_factory=dict)


@dataclass
class Translation:
    """A program translated: its declarations other than the inputs, its result and the libraries it defines in
    Python."""
    decls: list
    result: A.Expr
    libraries: dict


class Translator(Expressions, Calls, Statements, Tables, Helpers, Libraries, Arrays):
    def __init__(self, program, budget):
        self.program = program
        self.budget = budget                # compile's limits: a module value the body reads is entered within them
        self.source = program._source
        self.current_source = self.source   # the module of the code being translated (a helper's, a method's)
        self.sources = Sources()
        self.sources.add(self.source.file, self.source.text)
        self.declaring = Declarations()    # the list being declared into: the program's, or a library's
        self.libraries: dict = {}          # MARBLE library name -> A.Library
        self.library_infos: dict = {}      # id(class) -> LibraryInfo
        self.library_names: set = set()    # the MARBLE names given to library classes, one a class
        self.translating: list = []        # the helpers being translated, innermost last (a cycle is refused)
        self.reads: list = []              # per helper being translated: the program locals it read, each binding once
        self.calls: list = []              # per helper being translated: the versions of the helpers it called
        self.version_log: list = []        # helpers given a version while a definition-time attempt runs
        self.readers: dict = {}            # (id(scope), name) -> the versions that read the name there
        taken = {i.marble for i in program._signature.inputs} | set(KEYWORDS)
        self.fresh = FreshNames(taken, self.source.index().names)  # every name given out is taken here, so a fresh
                                                                  # name repeats none
        self.generated: set = set()        # the names made fresh: a name kept as written never repeats one
        self.bound: set = set()            # the names given to bound variables and parameters: no declaration takes one
        self.writer = Writer(self.fresh)   # one substitution for the whole translation: a shared term written once
        self.first_equal_node = tree.share_equal_nodes(A.Node)
        self.sequences: dict = {}          # a named tuple of numbers' MARBLE name -> 'integers' or 'numbers'
        self.read_numpy = False            # whether the program read a numpy function or a module's numpy array
        self.array_tables: dict = {}       # a table read from a module's numpy array -> whether it is a mask
        self.python_lists: dict = {}       # a table's MARBLE name -> the Python list it is: (its text, its lengths)

    # ------------------------------------------------------------ the declaration list being declared into

    @property
    def decls(self) -> list:
        return self.declaring.decls

    @property
    def declared(self) -> set:
        """The MARBLE names the list declares so far."""
        return self.declaring.declared

    @property
    def reserved(self) -> set:
        """The MARBLE names the list declares or will: a bound variable avoids them."""
        return self.declaring.reserved

    @property
    def module_objects(self) -> dict:
        """id(object) -> (object, what it is in this list): a module's list, range or function, read once a list."""
        return self.declaring.objects

    # ------------------------------------------------------------ names

    def fresh_name(self, python: str) -> str:
        stripped = python.lstrip('_')
        base = stripped if _MARBLE_NAME.match(stripped) else 'name'  # a keyword keeps its spelling: `sum` is `sum_1`
        name = self.fresh.fresh(base)
        self.generated.add(name)
        return name

    def kept_name(self, python: str, *taken: set) -> str:
        """`python` itself where MARBLE can spell it and it is in none of `taken` and no name made fresh before, else a
        fresh one; either way taken from now on, so that no fresh name repeats it."""
        if marble_name_ok(python) and python not in self.generated and not any(python in t for t in taken):
            self.fresh.taken.add(python)
            return python
        return self.fresh_name(python)

    def decl_name(self, python: str, fresh: bool = False) -> str:
        """The MARBLE name of a new declaration of `python`: its own the first time (unless `fresh`), a fresh one
        after; never a bound variable's or a parameter's, which would take its uses inside their scopes."""
        out = self.fresh_name(python) if fresh else self.kept_name(python, self.declared, self.bound)
        self.declared.add(out)
        self.reserved.add(out)
        return out

    def bound_name(self, python: str) -> str:
        """A parameter's or a bound variable's MARBLE name: its own unless the program declares it or MARBLE cannot
        spell it."""
        out = self.kept_name(python, self.reserved)
        self.bound.add(out)
        return out

    def binder_name(self, python: str, scope: Scope) -> str:
        """A bound variable's MARBLE name: its own, unless MARBLE would refuse it (a declared name, a variable bound
        around it, `_`, or a name MARBLE cannot spell)."""
        outer = scope
        while outer is not None and outer.kind == 'comprehension':
            if python in outer.names:
                return self.fresh_name(python)
            outer = outer.parent
        return self.bound_name(python)

    def lookup(self, name: str, node, scope: Scope) -> Binding:
        """What `name` refers to at `node`, by Python's scopes."""
        s = scope
        while s is not None:
            if s.kind == 'module':
                return self.module_binding(name, node, s)
            if name in s.names:
                binding = s.names[name]
                if s.kind in ('program', 'helper') and self.reads and s is not self.reading_scope():
                    self.reads[-1].setdefault((id(s), name, id(binding)), (s, name, binding))
                return binding
            if name in s.local_names:
                raise Unbound(name, node)
            s = s.parent
        raise error_at('def', f'`{name}` is not defined', self.span(node))

    def reading_scope(self):
        """The scope of the helper being translated, whose own names are no free reads."""
        return self.translating[-1].current_scope if self.translating else None

    def module_binding(self, name: str, node, scope: Scope) -> Binding:
        if scope.closure is not None and name in scope.closure:
            if scope.closure[name] is EMPTY_CELL:
                raise error_at('def', f'`{name}` is a variable of the enclosing function with no value when the '
                                      f'program is compiled (Python raises NameError here): give it its value before '
                                      f'compiling', self.span(node))
            return Binding('object', obj=scope.closure[name])
        if name in scope.module:
            return Binding('object', obj=scope.module[name])
        if hasattr(builtins, name):
            return Binding('object', obj=getattr(builtins, name))
        raise error_at('def', f'`{name}` is not defined', self.span(node))

    # ------------------------------------------------------------ locations and refusals

    def span(self, node, source=None):
        """Where a Python syntax node is written (in the code being translated, or in `source`); None for no node."""
        return (source or self.current_source).span(node) if node is not None else None

    def text(self, node) -> str:
        return self.current_source.segment(node)

    def not_read(self, node, what: str | None = None, write: str | None = None) -> MarbleError:
        """The refusal of Python a program does not read, ending with what to write instead: `write`, or what the
        syntax alone says (advice.py); nothing where there is no other spelling."""
        shown = what or f'`{self.text(node)}`'
        return advice.not_read(shown, write or advice.instead(node, self.text), self.span(node))
