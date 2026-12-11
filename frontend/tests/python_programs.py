"""Helpers for the tests of `@marble.program` (marble.python): a program is read from its module's source, so each test
writes a module and imports it."""
import importlib.util
import itertools
import sys
import textwrap
from pathlib import Path

from marble_quantum.diagnostics import MarbleError
from marble_quantum.expand.libraries import REPO_LIB
from marble_quantum.python.python_form import canonical
from marble_quantum.syntax.parser import parse_library, parse_program

_count = itertools.count()


def load(directory: Path, source: str, name: str | None = None):
    """The module of `source` (dedented), written in `directory` and imported."""
    module = name or f'marble_python_test_{next(_count)}'
    path = Path(directory) / f'{module}.py'
    path.write_text(textwrap.dedent(source))
    spec = importlib.util.spec_from_file_location(module, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[module] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def program_of(directory: Path, body: str, signature: str = 'n: marble.Size', header: str = ''):
    """A program `p` with this signature and body (the body's lines indented by four spaces)."""
    text = ('import itertools\nimport math\nfrom fractions import Fraction\nimport marble_quantum as marble\n'
            + textwrap.dedent(header))
    text += f'\n\n@marble.program\ndef p({signature}):\n' + textwrap.indent(textwrap.dedent(body), '    ')
    return load(directory, text).p


def library_of(name: str, beside: Path | None = None):
    for d in ([beside] if beside else []) + [REPO_LIB]:
        path = d / f'{name}.mb'
        if path.exists():
            return parse_library(path.read_text(), str(path))
    raise FileNotFoundError(name)


def exposed(libraries=None):
    def members(name):
        library = libraries[name] if libraries is not None and name in libraries else library_of(name)
        return [d.name for d in library.decls]

    return members


def translated(program) -> 'marble_quantum.syntax.ast.Program':
    """The program as the decorator translates it, inputs declared by kind, in canonical form."""
    surface, libraries, *_ = program._surface()
    return canonical(surface, exposed(libraries))


def marble_program(text: str, *, libraries=None):
    """MARBLE text's program in canonical form."""
    return canonical(parse_program(textwrap.dedent(text).strip() + '\n'), exposed(libraries))


def refusal(call) -> MarbleError:
    """The MarbleError `call()` raises."""
    try:
        call()
    except MarbleError as err:
        return err
    raise AssertionError('no MarbleError was raised')


def entries(matrix):
    """A matrix of exact values as Fractions where rational (else the value's text), for comparison."""
    out = []
    for row in matrix:
        out.append([x.value.rational() if x.value.rational() is not None else repr(x) for x in row])
    return out
