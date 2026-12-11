"""Python's scopes as a decorated function sees them: its closure (a cell with no value kept as such), the names its
enclosing functions and classes bind (where its annotations and defaults are evaluated), a dotted name resolved by
those scopes, and its annotations as Python evaluates them."""
from __future__ import annotations

import ast
import builtins

EMPTY_CELL = object()  # a closure cell with no value: its read raises NameError in Python


def closure_cells(fn) -> dict:
    """The function's closure, by name: each cell's value, or EMPTY_CELL for a cell with none (a variable of the
    enclosing function assigned only later, or deleted)."""
    out = {}
    for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
        try:
            out[name] = cell.cell_contents
        except ValueError:
            out[name] = EMPTY_CELL
    return out


def enclosing_names(source, node) -> frozenset:
    """The names bound in the function and class scopes `node` is written in: there its annotations and defaults are
    evaluated, at values a later reader cannot know."""
    from marble_quantum.python.definitions import _arguments
    from marble_quantum.python.translate_statements import _assigned_names
    out, scope = set(), source.parent(node)
    while scope is not None:
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            out |= set(_arguments(scope))
            out |= _assigned_names(scope.body if isinstance(scope.body, list) else [scope.body])
        elif isinstance(scope, ast.ClassDef):
            out |= _assigned_names(scope.body)
        scope = source.parent(scope)
    return frozenset(out)


def resolve(node, fn, hidden: frozenset = frozenset()):
    """The object a dotted name denotes when the function is decorated, by Python's scopes: the function's closure,
    its module, the builtins. A name of `hidden` is bound in a scope whose value is not known here (for the body, the
    function's own locals; for its annotations and defaults, the enclosing functions' names); None for such a name, an
    empty closure cell, or a name that denotes nothing."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id in hidden:
        return None
    cells = closure_cells(fn)
    if node.id in cells:
        obj = cells[node.id]
        if obj is EMPTY_CELL:
            return None
    elif node.id in fn.__globals__:
        obj = fn.__globals__[node.id]
    elif hasattr(builtins, node.id):
        obj = getattr(builtins, node.id)
    else:
        return None
    for attr in reversed(parts):
        if not hasattr(obj, attr):
            return None
        obj = getattr(obj, attr)
    return obj


def evaluated_annotations(fn) -> dict:
    """The annotations as Python evaluates them in the function's defining scope (a factory's local alias among them);
    a string, or a name Python cannot resolve, stays a string or a forward reference."""
    try:
        import annotationlib
    except ImportError:  # before Python 3.14 annotations are evaluated when the function is defined
        return dict(getattr(fn, '__annotations__', None) or {})
    return annotationlib.get_annotations(fn, format=annotationlib.Format.FORWARDREF)
