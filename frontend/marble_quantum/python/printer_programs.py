"""A program, and the libraries it uses, as a Python module (the round trip's other half, marble.python.printer for
expressions): its libraries as classes, then the decorated function, in the canonical form (python_form.py)."""
from __future__ import annotations

from marble_quantum.python.printer import NoPythonForm, _Printer
from marble_quantum.python.python_form import canonical, canonical_library
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.text_parts import render_text


def _table(d: A.TableDecl, p: _Printer) -> str:
    sizes = []
    t = d.index_type
    for axis in (t.components if isinstance(t, A.TProduct) else (t,)):
        if not (isinstance(axis, A.TRange) and isinstance(axis.size, A.Num)):
            raise NoPythonForm(f'the table `{d.name}` is indexed by a type whose size is no literal: a Python list has '
                               f'a fixed length')
        sizes.append(axis.size.value)
    total = 1
    for k in sizes:
        total *= k
    if total != len(d.entries):
        raise NoPythonForm(f'the table `{d.name}` has {len(d.entries)} entries for {total} values: a Python list holds '
                           f'one entry a value')
    entries = [render_text(p.wrap(x, 0)) for x in d.entries]
    for k in reversed(sizes[1:]):
        entries = ['[' + ', '.join(entries[i:i + k]) + ']' for i in range(0, len(entries), k)]
    return f'{d.name} = [' + ', '.join(entries) + ']'


def _type_decl(d: A.TypeDecl, p: _Printer, taken: set) -> str:
    if isinstance(d.type, A.TProduct):
        k, names = 1, []
        for _ in d.type.components:
            while f'{d.name.lower()}{k}' in taken:
                k += 1
            names.append(f'{d.name.lower()}{k}')
            k += 1
        clauses = ''.join(f' for {n} in {render_text(p.index_set(c))}' for n, c in zip(names, d.type.components))
        return f'{d.name} = [({", ".join(names)}){clauses}]'
    return f'{d.name} = {render_text(p.index_set(d.type))}'


def _decl(d, p: _Printer, indent: str, taken: set) -> list[str]:
    match d:
        case A.TableDecl():
            return [indent + _table(d, p)]
        case A.TypeDecl():
            return [indent + _type_decl(d, p, taken)]
        case A.DefDecl(name=n, params=None, body=body):
            return [indent + f'{n} = {render_text(p.wrap(body, 0))}']
        case A.DefDecl(name=n, params=ps, body=body):
            return [indent + f'def {n}({", ".join(ps)}):', indent + f'    return {render_text(p.wrap(body, 0))}']
        case A.UseDecl(name=n, args=args, qualifier=q):
            types = ', '.join(render_text(p.index_set(t)) for t in args)
            return [indent + f'{q} = {n}({types})']
    raise NoPythonForm(f'{type(d).__name__} has no Python form here')


def library_text(lib: A.Library) -> tuple[list[str], set]:
    lib = canonical_library(lib)
    p = _Printer(library=lib)
    lines = [f'class {lib.name}(marble.Library):', f'    def __init__(self, {", ".join(lib.params)}):']
    lines += [f'        self.{x} = {x}' for x in lib.params] or ['        pass']
    for d in lib.decls:
        if not isinstance(d, A.DefDecl):
            raise NoPythonForm(f'a library\'s {type(d).__name__} has no Python form (a library class holds methods)')
        params = ', '.join(('self',) + (d.params or ()))
        lines += ['', f'    def {d.name}({params}):', f'        return {render_text(p.wrap(d.body, 0))}']
    return lines, p.used


def program_text(program: A.Program, name: str = 'program', library_of=None) -> str:
    """The program as a Python module: its libraries as classes, then the decorated function. `library_of(name)` gives
    a used library's AST."""
    exposed = (lambda n: [d.name for d in library_of(n).decls]) if library_of is not None else None
    prog = canonical(program, exposed)
    p = _Printer()
    taken = set(program.names_written)
    inputs, requires, body = [], [], []
    for d in prog.decls:
        if isinstance(d, A.ParamDecl):
            inputs.append(f'{d.names[0]}: marble.Size')
            if d.minimum is not None:
                requires.append(f'    marble.require({d.names[0]} >= {d.minimum})')
        elif isinstance(d, A.ConstDecl):
            inputs.append(f'{d.names[0]}: marble.Number')
        else:
            body += _decl(d, p, '    ', taken)
    result = render_text(p.wrap(prog.result, 0))
    classes, used = [], set(p.used)
    seen = []
    for d in prog.decls:
        if isinstance(d, A.UseDecl) and d.name not in seen and library_of is not None:
            seen.append(d.name)
            lines, lib_used = library_text(library_of(d.name))
            classes += lines + ['', '']
            used |= lib_used
    head = [f'import {m}' for m in ('itertools', 'math') if m in used] + ['import marble_quantum as marble']
    if 'Fraction' in used:
        head = ['from fractions import Fraction'] + head
    lines = head + ['', ''] + classes + ['@marble.program', f'def {name}({", ".join(inputs)}):'] + requires + body
    lines.append(f'    return {result}')
    return '\n'.join(lines) + '\n'
