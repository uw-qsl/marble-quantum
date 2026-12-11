"""A module's source: its text, read and parsed once (Python's `ast`), indexed by one walk of its tree, with the offsets
that turn Python's byte columns into a Span (definitions.py finds a function or a class in it).

Spans are in the .py file: Python's syntax tree gives UTF-8 byte columns on physical lines (which end at \n, \r\n or
\r only), and a Span holds 1-based character columns and character offsets (marble.diagnostics.Span), converted from
each line's text. A decimal whose value is in the text alone is read when that text is verified against the running code.
"""
from __future__ import annotations

import ast
import bisect
import importlib.util
import io
import math
import os
import re
import tokenize
import types
from dataclasses import dataclass, field
from fractions import Fraction

from marble_quantum.diagnostics import MarbleError, Span, error_at
from marble_quantum.syntax.printer import exact_decimal


@dataclass(eq=False)
class ModuleSource:
    """One module's text and syntax tree, with the offsets that turn Python's byte columns into a Span."""
    file: str
    text: str
    tree: ast.Module
    line_starts: list[int] = field(default_factory=list)
    verified: bool = False    # evidence ties this text to the running code
    default_owner_changed: bool = False

    def __post_init__(self):
        self.lines = None              # the list of lines linecache gave for this text, while it holds it
        self._codes = None
        self._statements_added = False  # runs_as: the top-level statements' code, each compiled alone, is in _codes
        self._top = None
        self._index = None
        self._lines = _PHYSICAL_LINE.findall(self.text)
        self._columns: dict = {}       # a line that is not ASCII: the byte offset where each character starts
        starts, offset = [], 0
        for line in self._lines:
            starts.append(offset)
            offset += len(line)
        starts.append(offset)
        self.line_starts = starts

    def _column(self, line: int, byte_offset: int) -> int:
        """The character column of a UTF-8 byte offset in a line: the offset itself on an ASCII line, else read from
        the line's map of byte offsets, made once."""
        text = self._lines[line - 1] if 0 < line <= len(self._lines) else ''
        if text.isascii():
            return byte_offset
        starts = self._columns.get(line)
        if starts is None:
            starts, offset = [], 0
            for character in text:
                starts.append(offset)
                offset += len(character.encode('utf-8'))
            starts.append(offset)
            self._columns[line] = starts
        return bisect.bisect_right(starts, byte_offset) - 1

    def span(self, node) -> Span | None:
        """The Span of a syntax node (anything with Python's line and column attributes)."""
        line = getattr(node, 'lineno', None)
        if line is None:
            return None
        end_line = getattr(node, 'end_lineno', None) or line
        col = self._column(line, node.col_offset)
        end_col = self._column(end_line, node.end_col_offset if node.end_col_offset is not None else node.col_offset)
        start = self.line_starts[line - 1] + col
        end = self.line_starts[end_line - 1] + end_col
        return Span(self.file, line, col + 1, end_line, end_col + 1, start, end)

    def segment(self, node) -> str:
        """The text a node is written as."""
        span = self.span(node)
        return self.text[span.start:span.end] if span is not None else ''

    def line_span(self, line: int) -> Span:
        """The Span of the first character of a line."""
        start = self.line_starts[min(max(line, 1), len(self.line_starts)) - 1]
        return Span(self.file, line, 1, line, 2, start, start + 1)

    def decimal(self, text: str, at, budget=None) -> Fraction:
        """A decimal literal's exact value (`at`: where it is written). One its float does not hold (more digits than a
        float keeps, or past a float's range) has its value in this text alone, and is read only from verified text."""
        value = exact_decimal(text, at, budget)
        if not self.verified:
            near = float(text)
            if not math.isfinite(near) or Fraction(repr(near)) != value:
                module = os.path.basename(self.file)
                raise error_at('type', f'`{text}` is not exactly a Python float (Python reads {near!r}), so its exact '
                                       f'value requires the source that ran, and the text of {module} could have '
                                       f'changed: write it as `Fraction("{text}")`, which '
                                       f'Python keeps exactly', at)
        return value

    def runs_as(self, code) -> bool:
        """Whether compiling this text gives `code` (a function's code object, compared as Python compares them: its
        instructions, constants, names and lines): the text is the code that runs. The text is compiled whole, as
        Python imports a module, and if that gives other code, each top-level statement alone, as IPython runs a
        notebook cell: the compiler's code can depend on what else it compiles at once (since Python 3.14, a call of
        `marble.f(...)` loads `f` differently once `import marble_quantum as marble` is in view)."""
        if self._codes is None:
            self._codes = {}
            try:
                top = compile(self.text, self.file, 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT, dont_inherit=True)
            except (SyntaxError, ValueError):
                top = None
            self._top = top
            self._add_codes(top)
        key = (code.co_firstlineno, code.co_name)
        if any(made == code for made in self._codes.get(key, ())):
            return True
        if self._top is not None and not self._statements_added:
            self._statements_added = True
            tree = compile(self.text, self.file, 'exec', flags=ast.PyCF_ONLY_AST | ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
                           dont_inherit=True)
            for statement in tree.body if len(tree.body) > 1 else ():
                self._add_codes(compile(ast.Module([statement], []), self.file, 'exec',
                                        flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT, dont_inherit=True))
            return any(made == code for made in self._codes.get(key, ()))
        return False

    def _add_codes(self, top) -> None:
        for made in nested_codes(top) if top is not None else ():
            self._codes.setdefault((made.co_firstlineno, made.co_name), []).append(made)

    def is_verified(self, code, cached, running) -> bool:
        """Evidence for the exact spelling: a cache file whose source hash is this text's; while the module is being
        imported (`running`), the cache header Python has just checked against the file, or with no cache the
        module's own code. A cache's timestamp and size are no evidence once the import is over: a later edit of the
        same length within the same second leaves them as they were. Code equality alone only verifies the Python
        values it contains."""
        if not self.runs_as(code):
            return False
        if cached:
            try:
                with open(cached, 'rb') as stream:
                    header = stream.read(16)
            except OSError:
                header = b''
            if len(header) == 16 and header[:4] == importlib.util.MAGIC_NUMBER:
                try:
                    with open(self.file, 'rb') as stream:
                        info = os.fstat(stream.fileno())
                        raw = stream.read()
                    encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
                    current = raw.decode(encoding).replace('\r\n', '\n').replace('\r', '\n')
                except (OSError, SyntaxError, UnicodeError):
                    return False
                if current and not current.endswith('\n'):
                    current += '\n'  # as linecache holds a file whose last line has no newline (self.text)
                if current != self.text:
                    return False
                flags = int.from_bytes(header[4:8], 'little')
                if flags & 1:
                    return header[8:16] == importlib.util.source_hash(raw)
                if running is None:
                    return False
                stamp = int.from_bytes(header[8:12], 'little')
                size = int.from_bytes(header[12:16], 'little')
                mask = (1 << 32) - 1  # the pyc header's timestamp and size are unsigned 32-bit fields
                return stamp == int(info.st_mtime) & mask and size == info.st_size & mask
        return running is not None and self._top == running

    def parent(self, node):
        """The syntax node `node` is written in (None for the module)."""
        return self.index().parents.get(id(node))

    def index(self) -> ModuleIndex:
        """What a decorator looks up in the module, from one walk of its tree, made once."""
        if self._index is None:
            self._index = ModuleIndex(self.tree)
        return self._index


class ModuleIndex:
    """One walk of a module's tree: each node's parent, the names it writes, and its functions, lambdas and classes by
    where they are found (a function by its name and first line, a decorator's included)."""

    def __init__(self, tree: ast.Module):
        self.parents: dict = {}
        self.names: set = set()
        self.functions: dict = {}
        self.lambdas: dict = {}
        self.classes: dict = {}
        pending = [tree]
        while pending:
            n = pending.pop()
            if isinstance(n, ast.Name):
                self.names.add(n.id)
            elif isinstance(n, ast.arg):
                self.names.add(n.arg)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.names.add(n.name)
                self.functions.setdefault((n.name, first_line(n)), []).append(n)
            elif isinstance(n, ast.ClassDef):
                self.names.add(n.name)
                self.classes.setdefault(n.name, []).append(n)
            elif isinstance(n, ast.Lambda):
                self.lambdas.setdefault(n.lineno, []).append(n)
            for child in ast.iter_child_nodes(n):
                self.parents[id(child)] = n
                pending.append(child)


def nested_codes(code) -> list:
    """A code object and every code object it holds, nested functions' and classes' too."""
    out, pending = [], [code]
    while pending:
        made = pending.pop()
        out.append(made)
        pending.extend(c for c in made.co_consts if isinstance(c, types.CodeType))
    return out


def first_line(node) -> int:
    """A definition's first line, its decorators' included (where Python's code object starts it)."""
    decorators = getattr(node, 'decorator_list', [])
    return min([d.lineno for d in decorators] + [node.lineno])


_PHYSICAL_LINE = re.compile(r'[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+\Z')  # Python's physical lines, each with its end
_modules: dict[str, ModuleSource] = {}


def module_source(file: str, text, at: Span | None = None) -> ModuleSource:
    """The module's text parsed once: the same text is parsed again only after it changed. `text` is the text, or the
    list of its lines linecache holds, which linecache keeps (the same list) until the file changes: the same list is
    the same text, joined and compared no more."""
    known = _modules.get(file)
    if known is not None and (known.lines is text or known.text == text):
        return known
    lines = text if isinstance(text, list) else None
    text = ''.join(text) if lines is not None else text
    if known is not None and known.text == text:
        known.lines = lines
        return known
    try:
        tree = ast.parse(text, file)
    except SyntaxError as err:
        line = err.lineno or 1
        col = err.offset or 1
        span = Span(file, line, col, line, col + 1, 0, 0)
        raise MarbleError('parse', f'Python cannot read this module: {err.msg}', span) from None
    except (RecursionError, MemoryError):
        raise MarbleError('parse', 'this module nests deeper than Python\'s own parser can read', at) from None
    known = _modules[file] = ModuleSource(file, text, tree)
    known.lines = lines
    return known
