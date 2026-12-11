"""Diagnostics: source spans, the error type, and the rustc-style renderer.

Every error has a code (parse, def, type, table-size, table-length, domain, too-large, undecided, and usage for the
command line) and, when it comes from source text, a span. An error inside an expanded definition is reported at the
outermost use, with the chain of definitions that led to it as notes. A message writes a number of the program as
number_in_message does, so that its length does not grow with the number.
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from fractions import Fraction

from marble_quantum import faults
from marble_quantum.limits import DIGITS_KEPT_AT_EACH_END, MOST_DIGITS_IN_FULL
from marble_quantum.syntax.representation import structural_repr
from marble_quantum.syntax.traversal import Stack, iterative

CODES = ('parse', 'def', 'type', 'table-size', 'table-length', 'domain', 'too-large', 'undecided', 'usage')


def number_in_message(value: int | Fraction) -> str:
    """A number as a message writes it: in full up to MOST_DIGITS_IN_FULL digits; past them, by its first and last
    DIGITS_KEPT_AT_EACH_END digits and its count of digits, so that the message does not grow with the number (a table
    over Range (2^20000) needs 3980276840...3406309376 (6021 digits) entries); a fraction as its numerator over its
    denominator, each so written."""
    if isinstance(value, Fraction) and value.denominator != 1:
        return f'{number_in_message(value.numerator)}/{number_in_message(value.denominator)}'
    digits = str(abs(int(value)))
    if len(digits) <= MOST_DIGITS_IN_FULL:
        return str(value)
    sign = '-' if value < 0 else ''
    return f'{sign}{digits[:DIGITS_KEPT_AT_EACH_END]}...{digits[-DIGITS_KEPT_AT_EACH_END:]} ({len(digits)} digits)'


# A number too long to write in full in a printed size or formula: digits that are neither part of a name (x1, log2)
# nor next to a decimal point.
_LONG_NUMBER = re.compile(rf'(?<![\w.])\d{{{MOST_DIGITS_IN_FULL + 1},}}(?![\w.])')


def shorten_long_numbers(text: str) -> str:
    """A size, a type, a range or a formula as printed (marble.types.sizes and rtypes, or a value of the compile
    report), as a message writes it: each number in it as number_in_message writes it. `Range (n - 2^20000)` is printed
    with all 6021 digits of 2^20000."""
    return _LONG_NUMBER.sub(lambda found: number_in_message(int(found[0])), text)


@dataclass(frozen=True)
class Span:
    """A region of one source file. Lines and columns are 1-based; end_col is exclusive; start and end are offsets."""
    file: str
    line: int
    col: int
    end_line: int
    end_col: int
    start: int
    end: int

    def to(self, other: 'Span | None') -> 'Span':
        """The span from the start of self to the end of other."""
        if other is None or other.file != self.file:
            return self
        return Span(self.file, self.line, self.col, other.end_line, other.end_col, self.start, other.end)

    def where(self) -> str:
        return f'{self.file}:{self.line}:{self.col}'


@dataclass(frozen=True)
class Frame:
    """One step of a definition chain: the definition `name` was used at `use`."""
    name: str
    use: Span


@structural_repr
@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Uses:
    """A path of definition uses with shared prefixes or suffixes."""

    first: Uses | tuple[Frame, ...]
    last: Uses | tuple[Frame, ...]

    @staticmethod
    def join(first, last):
        if not first:
            return last
        if not last:
            return first
        return Uses(first, last)

    def __iter__(self):
        pending = Stack([self])
        while pending:
            part = pending.pop()
            if isinstance(part, Uses):
                pending.extend((part.last, part.first))
            else:
                yield from part


class Sources:
    """The text of every file read while processing a program, by display name, for rendering snippets."""

    def __init__(self):
        self._texts: dict[str, str] = {}

    def add(self, name: str, text: str) -> None:
        self._texts[name] = text

    def get(self, name: str) -> str | None:
        return self._texts.get(name)


class MarbleError(Exception):
    """A diagnostic. `span` is where the problem is written; `origin` is the definition chain that brought it there,
    found from `node`, the node it is about, when it leaves the pass that raised it (`placed`), along `path`, the nodes
    that pass was in when it raised, innermost first, where the pass records them.

    Subclasses with another `severity` (warning, refusal) share everything but the header `severity[code]` and their
    list of codes."""
    severity = 'error'
    codes = CODES

    def __init__(self, code: str, message: str, span: Span | None = None, notes: tuple[str, ...] = (),
                 origin: tuple[Frame, ...] = (), node=None, label: str = '', helps: tuple[str, ...] = ()):
        assert code in self.codes, code
        super().__init__(f'{self.severity}[{code}]: {message}')
        self.code = code
        self.message = message
        self.span = span
        self.notes = tuple(notes)
        self.origin = tuple(origin)
        self.node = node
        self.kind: str | None = None      # a refusal's kind: see `refusal`
        self.resource: str | None = None  # for one out of a resource, its name,
        self.used: int | None = None      # the amount needed, where known,
        self.allowed: int | None = None   # and the amount allowed
        self.site: str | None = None      # and its site, its row in tests/ledger/refusal_sites.tsv
        self.label = label    # what the carets say, after them
        self.helps = tuple(helps)  # what to do about it, rendered as `= help:` lines after the notes
        self.path: list = []

    @property
    def header(self) -> str:
        return f'{self.severity}[{self.code}]'

    def located(self) -> Span | None:
        """Where the error is reported: the outermost use of a definition when there is one, else its own span."""
        if self.origin:
            return self.origin[0].use
        return self.span

    def all_notes(self) -> list[str]:
        notes = []
        if self.origin:
            for k, frame in enumerate(self.origin):
                if k == 0:
                    notes.append(f'in the expansion of `{frame.name}`, used here')
                else:
                    notes.append(f'in the expansion of `{frame.name}`, used at {frame.use.where()}')
            if self.span is not None:
                notes.append(f'the expression is at {self.span.where()}')
        notes.extend(self.notes)
        return notes


KINDS = ('outside a target', 'undecided', 'out of a resource')


def resource_text(resource: str, used: int | None, allowed: int) -> str:
    """The kind and the amounts of a refusal out of a resource, as a message ends (the shape of marble_math's
    `refusal_text`, math/include/marble/math/Error.h): " [out of a resource: bits: used 70000, allowed 65536]"."""
    if faults.on('refusal-no-kind'):
        return ''
    amount = 'used more' if used is None else f'used {number_in_message(used)}'
    return f' [out of a resource: {resource}: {amount}, allowed {number_in_message(allowed)}]'


def refusal(site: str, resource: str, used: int | None, allowed: int, message: str, node=None,
            *, from_math: bool = False) -> MarbleError:
    """error[too-large]: the front end ran out of a resource (the oracle's: the evaluator's caps; or the printer's text
    budget). `site` is its row in tests/ledger/refusal_sites.tsv (tests/test_refusal_sites.py)."""
    if not from_math:
        if site == 'fe.text' and not faults.on('refusal-no-kind'):
            from marble_quantum._native import math
            message += '. ' + math.budget_advice(resource, allowed, str(used) if used is not None else None)
        message += resource_text(resource, used, allowed)
    err = error_at('too-large', message, node)
    if not faults.on('refusal-no-kind'):
        err.kind, err.resource, err.used, err.allowed, err.site = KINDS[2], resource, used, allowed, site
    return err


def refuse_undecided(site: str, message: str, node=None) -> MarbleError:
    """error[undecided]: the front end cannot decide what it was asked (the oracle: a value it does not hold exactly,
    where only that value would settle the answer). `site` is its row in tests/ledger/refusal_sites.tsv."""
    err = error_at('undecided', message + ('' if faults.on('refusal-no-kind') else ' [undecided]'), node)
    if not faults.on('refusal-no-kind'):
        err.kind, err.site = KINDS[1], site
    return err


def error_at(code: str, message: str, node, notes: tuple[str, ...] = (), label: str = '',
             helps: tuple[str, ...] = ()) -> MarbleError:
    """An error located at an AST node (anything with `span` and `frames`), or at a Span (a place in a source with no
    node of MARBLE's, as in a Python program's text)."""
    if isinstance(node, Span):
        return MarbleError(code, message, node, notes, label=label, helps=helps)
    return MarbleError(code, message, getattr(node, 'span', None), notes, node=node, label=label, helps=helps)


def origins(roots, targets, children) -> dict[int, tuple[Frame, ...]]:
    """Each target node's origin, the chain of definition uses that brought it in: the frames along the first path from
    `roots` to it, in preorder, or to a node with its span (a node built in a node's place, as the type checker's,
    shares its span). A node is visited once however many paths reach it, so this is linear in the term, shared or
    not."""
    by_id = {id(t): t for t in targets}
    by_span = {}
    for t in targets:
        if getattr(t, 'span', None) is not None:
            by_span.setdefault(id(t.span), []).append(t)
    found: dict[int, Uses | tuple[Frame, ...]] = {}
    spanned: dict[int, Uses | tuple[Frame, ...]] = {}
    seen: set[int] = set()
    stack = [(r, ()) for r in reversed(list(roots))]
    remaining = len(by_id)
    while stack and remaining:
        n, path = stack.pop()
        node_id = id(n)
        if node_id in seen:
            continue
        seen.add(node_id)
        path = Uses.join(path, getattr(n, 'frames', ()))
        if node_id in by_id:
            found[node_id] = path
            remaining -= 1
        span = getattr(n, 'span', None)
        for t in by_span.get(id(span), ()) if span is not None else ():
            spanned.setdefault(id(t), path)
        stack.extend((c, path) for c in reversed(list(children(n))))
    return {k: tuple(found.get(k, spanned.get(k, getattr(t, 'frames', ())))) for k, t in by_id.items()}


def walked(step):
    """A pass's step on a node (its first argument after self), which records the node in the path of an error raised
    inside it, innermost first: the way the pass went, which places the error (placed).
    The wrapped step is a generator, and this wrapper and that step share one traversal frame."""
    @iterative
    @functools.wraps(step)
    def recorded(self, node, *args, **kwargs):
        try:
            return (yield from step(self, node, *args, **kwargs))
        except MarbleError as err:
            err.path.append(node)
            raise
    return recorded


def placed(err: MarbleError, roots, children) -> MarbleError:
    """err with its chain of uses, where it has a node and no chain yet: the frames along its path, the way the pass
    that raised it went, then down from the innermost of them to the node; else found in the term `roots` (origins).
    A node shared by two uses is placed by the use the pass was in; placing it by the first path in preorder instead
    would put the error of a body shared under two binders at the first binder's use even when the second raised it."""
    if err.node is not None and not err.origin:
        inner = err.path[:1] or list(roots)
        outer = tuple(f for n in reversed(err.path[1:]) for f in getattr(n, 'frames', ()))
        err.origin = outer + origins(inner, [err.node], children)[id(err.node)]
    err.node = None
    err.path = []
    return err


def render(err: MarbleError, sources: Sources | None = None) -> str:
    """The rustc-style rendering of an error."""
    lines = [f'{err.header}: {err.message}']
    span = err.located()
    notes = err.all_notes()
    text = sources.get(span.file) if (span is not None and sources is not None) else None
    width = len(str(span.line)) if span is not None else 1
    shown = False  # whether the source line is shown
    if span is not None:
        lines.append(' ' * (width + 1) + f'--> {span.where()}')
    if span is not None and text is not None:
        src_lines = text.split('\n')
        if 1 <= span.line <= len(src_lines):
            src = src_lines[span.line - 1].rstrip('\r')
            if span.end_line == span.line:
                n = max(1, span.end_col - span.col)
            else:
                n = max(1, len(src) - span.col + 1)
            prefix = ''.join(c if c == '\t' else ' ' for c in src[:span.col - 1])
            shown = True
            lines.append(' ' * (width + 2) + '|')
            lines.append(' ' + str(span.line).rjust(width) + ' | ' + src)
            lines.append(' ' * (width + 2) + '| ' + prefix + '^' * n + (' ' + err.label if err.label else ''))
    margin = ' ' * (width + 2)
    if shown and (notes or err.helps):
        lines.append(margin + '|')
    for kind, entries in (('note', notes), ('help', err.helps)):
        for entry in entries:  # a long entry is written in lines, the later ones under the first's text
            lines.append(margin + f'= {kind}: ' + entry.replace('\n', '\n' + margin + ' ' * len(f'= {kind}: ')))
    return '\n'.join(lines)
