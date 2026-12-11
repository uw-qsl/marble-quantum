"""A function's or a class's definition, found in its module's source by name and line, then checked against the
function's code object: the text, compiled, must give that very code, so that what is read is what runs.

Verified source is kept with the code objects of that module run. Equal code can have been made from different
spellings of a float, so source.py checks bytecode provenance before reading an exact decimal from its text.
"""
from __future__ import annotations

import ast
import inspect
import linecache
import os
from copy import copy
from pathlib import Path

from marble_quantum.diagnostics import MarbleError, Span
from marble_quantum.python.source import ModuleSource, first_line, module_source, nested_codes

# id(code object) -> (the module's code, kept alive so that the ids stay theirs; the text loaded with it)
_loaded: dict[int, tuple] = {}


def _no_source(name: str) -> MarbleError:
    return MarbleError('usage', f'`{name}` has no source to read (a function made by `exec`, or typed at a plain '
                                f'interactive prompt): define it in a module or a notebook cell')


def _text_of(obj, name: str) -> tuple[str, list]:
    """The file an object is defined in, and its lines as linecache holds them (checked against the file first)."""
    try:
        file = inspect.getsourcefile(obj) or inspect.getfile(obj)
    except (TypeError, OSError):
        raise _no_source(name) from None
    module = inspect.getmodule(obj)
    linecache.checkcache(file)
    lines = linecache.getlines(file, module.__dict__ if module is not None else None)
    if not lines:
        raise _no_source(name)
    return file, lines


def _changed(name: str, file: str, span: Span | None = None) -> MarbleError:
    return MarbleError('usage', f'the source of `{name}` in {file} has changed since it was imported: re-import the '
                                f'module', span)


def _arguments(node: ast.FunctionDef) -> list[str]:
    a = node.args
    names = [x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs)]
    names += [x.arg for x in (a.vararg, a.kwarg) if x is not None]
    return names


def _source_of(fn, name: str, code, running) -> ModuleSource:
    """Find the source and retain a verified text for every code object in an active module."""
    kept = _loaded.get(id(code))
    if kept is not None:
        return kept[1]
    file, text = _text_of(fn, name)
    line = code.co_firstlineno
    source = module_source(file, text, Span(file, line, 1, line, 2, 0, 0))
    globals_ = fn.__globals__
    owner, top = None, None
    while running is not None:
        if running.f_globals is globals_:
            candidate = running.f_code
            if owner is None and any(child is code for child in candidate.co_consts):
                owner = candidate  # this code evaluated the default before creating the function
            if candidate.co_name == '<module>':
                top = candidate
                break
        running = running.f_back
    owner_changed = owner is not None and not source.runs_as(owner)
    verified = not owner_changed and source.is_verified(code, globals_.get('__cached__'), top)
    if verified or owner_changed:
        source.index()  # both readings of the same text use its one index
        source = copy(source)
        source.verified = verified
        source.default_owner_changed = owner_changed
    if verified:
        for made in nested_codes(top) if top is not None else (code,):
            _loaded[id(made)] = (made, source)
    return source


_PACKAGE = str(Path(__file__).resolve().parent.parent)


def caller_frame():
    """The first frame outside the marble package: the code that applied the decorator."""
    frame = inspect.currentframe()
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE + os.sep):
        frame = frame.f_back
    return frame


def _code_arguments(code) -> list[str]:
    """A code object's argument names, in the order a `def` writes them (positional, keyword-only, *args, **kwargs)."""
    count = code.co_argcount + code.co_kwonlyargcount
    count += bool(code.co_flags & inspect.CO_VARARGS) + bool(code.co_flags & inspect.CO_VARKEYWORDS)
    return list(code.co_varnames[:count])


def find_function(fn, running=None) -> tuple[ModuleSource, ast.FunctionDef]:
    """The function's module and its `def` in it, checked against the code object. `running`: the frame that defined
    the function, where it is decorated as it is defined (its module's text is then kept: see the module's
    docstring)."""
    name = getattr(fn, '__qualname__', getattr(fn, '__name__', repr(fn)))
    code = getattr(fn, '__code__', None)
    if code is None:
        raise _no_source(name)
    source = _source_of(fn, name, code, running)
    file, line = source.file, code.co_firstlineno
    index = source.index()
    if fn.__name__ == '<lambda>':  # a lambda, found by its line and its arguments
        found = [node for node in index.lambdas.get(code.co_firstlineno, [])
                 if _arguments(node) == _code_arguments(code)]
        if len(found) > 1:
            raise MarbleError('usage', f'{len(found)} lambdas with these arguments are written on line '
                                       f'{code.co_firstlineno} of {file}: write the function with `def`',
                              source.span(found[0]))
    else:
        found = index.functions.get((fn.__name__, code.co_firstlineno), [])[:1]
    if not found or not source.runs_as(code):
        raise _changed(name, file, source.span(found[0]) if found else source.line_span(line))
    return source, found[0]


def find_class(cls) -> tuple[ModuleSource, ast.ClassDef]:
    """A class's module and its `class` statement in it, found by name and, where Python records it, its first line
    (its methods are read each from its own definition: find_function)."""
    name = cls.__qualname__
    file, text = _text_of(cls, name)
    source = module_source(file, text)
    first = getattr(cls, '__firstlineno__', None)
    found = [node for node in source.index().classes.get(cls.__name__, [])
             if first is None or first_line(node) == first]
    if len(found) != 1:
        raise _changed(name, file)
    return source, found[0]
