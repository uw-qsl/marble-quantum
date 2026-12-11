"""MARBLE: the language front end. Source text to a typed core program, its domain, its denotation and index ranges;
and MARBLE from Python, `@marble.program` (marble.python).

The pipeline:
    parse_file -> expand_file (definitions, libraries, notation) -> check_file (types, subsets as guards, domain)
    -> evaluate (the denotation at concrete parameter and const values)
and `marble.analysis.ranges.range_of` for the range of an index expression.
"""
from __future__ import annotations

import sys
from pathlib import Path

from marble_quantum.cycle_collection import without_cycle_collection
from marble_quantum.diagnostics import MarbleError, Sources, render
from marble_quantum.python.exact import Exact, conjugate, exp, i, log, pi, root_of_unity, sqrt
from marble_quantum.python.names import (Integer, Library, Matrix, Number, Size, block_diag, conjugate_transpose, kron,
                                         program, require, transpose)

if sys.version_info < (3, 12):
    raise ImportError('MARBLE needs Python 3.12 or later (see README.md)')

# Exact integers and decimals of any length are printed and read: a size such as Qubits 15000, or a scale 2^-5000
# written as a decimal. Python limits int <-> str conversion to 4300 digits by default, which protects services that
# parse untrusted input; MARBLE's printer guards its own output against sizes that cannot fit in memory.
sys.set_int_max_str_digits(0)

__all__ = ['MarbleError', 'Sources', 'render', 'parse_file', 'expand_file', 'check_file', 'check_source',
           'evaluate', 'evaluate_with_doubles', 'type_from_text', 'show_type',
           # MARBLE from Python (marble.python): the decorator, the kinds of input, the names a program writes, and
           # exact values outside a program
           'program', 'Size', 'Integer', 'Number', 'Exact', 'Matrix', 'Library', 'require', 'kron', 'block_diag',
           'transpose', 'conjugate_transpose', 'sqrt', 'exp', 'log', 'conjugate', 'root_of_unity', 'pi', 'i']


def _read(path, sources: Sources | None):
    from marble_quantum.syntax.parser import parse_program
    sources = sources if sources is not None else Sources()
    display = str(path)
    text = Path(path).read_text()
    sources.add(display, text)
    return parse_program(text, display), sources


@without_cycle_collection
def parse_file(path, sources: Sources | None = None):
    """The surface AST of a program file."""
    return _read(path, sources)[0]


@without_cycle_collection
def expand_file(path, lib_dirs=(), sources: Sources | None = None, fixed_sizes: bool = False):
    """The expanded program: definitions, libraries and notation expanded (marble.expand.defs.Expanded). A closed
    argument that reaches a Range of a definition is a parameter whose size the program gives (marble.expand.given),
    unless `fixed_sizes`."""
    from marble_quantum.expand.defs import expand
    prog, sources = _read(path, sources)
    return expand(prog, sources, path, lib_dirs, fixed_sizes)


@without_cycle_collection
def check_source(text: str, name: str = '<program>', lib_dirs=(), sources: Sources | None = None, path=None,
                 fixed_sizes: bool = False):
    """Parse, expand and type-check program text (marble.types.check.CheckedProgram)."""
    from marble_quantum.expand.defs import expand
    from marble_quantum.syntax.parser import parse_program
    from marble_quantum.types.check import check
    sources = sources if sources is not None else Sources()
    sources.add(name, text)
    return check(expand(parse_program(text, name), sources, path, lib_dirs, fixed_sizes))


@without_cycle_collection
def check_file(path, lib_dirs=(), sources: Sources | None = None, fixed_sizes: bool = False):
    """The checked program: typed core AST, tables, parameters and domain constraints."""
    from marble_quantum.types.check import check
    return check(expand_file(path, lib_dirs, sources, fixed_sizes))


def evaluate(checked, params: dict, consts: dict | None = None):
    """The denotation: the dense matrix of a checked program at concrete parameter and const values, a parameter whose
    size the program gives at that size unless `params` names it. Each cell is a native closed ExactExpression."""
    from marble_quantum.semantics.exact_evaluation import evaluate as denote
    return denote(checked, {**checked.given_values(), **params}, consts or {})


def evaluate_with_doubles(checked, params: dict, consts: dict | None = None):
    """The denotation as evaluate gives it, but an entry an irrational value reaches is its double, computed in floating
    point and marked in the result's `inexact`: for a comparison within a tolerance, never as an exact reference."""
    from marble_quantum.semantics.denotation import evaluate_with_doubles as denote
    return denote(checked, {**checked.given_values(), **params}, consts or {})


def type_from_text(text: str):
    """A register type written as text, with Qubits expanded (no aliases), as an rtype: a subset is kept."""
    from marble_quantum.expand.defs import Expander
    from marble_quantum.expand.scope import Env, Info, Scope, free_names
    from marble_quantum.syntax.parser import parse_type
    from marble_quantum.types.check import read_register_type
    t = parse_type(text)
    scope = Scope('<type>', None, None, frozenset(), frozenset())
    for n in sorted(free_names(t)):
        scope.visible[n] = Info('param', n, None)
    return read_register_type(Expander(Sources(), None).type_(t, Env(scope)))


def show_type(rtype) -> str:
    from marble_quantum.types.rtypes import show
    return show(rtype)
