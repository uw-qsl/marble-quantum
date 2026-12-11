"""A compiler diagnostic rendered as the front end renders its own.

The compiler reports an error at the location of the operation it concerns, `file.mb:3:5: error: message`, which is
the source span `marble core` printed on the operation (marble.syntax.core_mlir). An operation from an expanded
definition has a call-site location, which MLIR prints as the error and a note `called from` for each use, the
innermost first; here those are the chain of uses (`MarbleError.origin`) that a diagnostic of the front end has, so the
two kinds render alike: the source line and a caret under the construct, and the definitions that led to it. A
diagnostic at a position in no source of ours (`<marble>:3:10`, the text the compiler was given) renders without a
snippet; MLIR's `see current operation` note, which dumps IR, is left out.
"""
from __future__ import annotations

import re

from marble_quantum.diagnostics import Frame, MarbleError, Sources, Span, render

_LINE = re.compile(r'^(?P<file>.+?):(?P<line>\d+):(?P<col>\d+): (?P<kind>error|warning|remark|note): (?P<message>.*)$')
_CARET = re.compile(r'^\s*~*\^~*\s*$')
_NAME = re.compile(r'\w+(?:\.\w+)?|\[\|')  # a name, qualified or not, or a comprehension's opening bracket
# The codes of the obligations' diagnostics, each the prefix of its message, rendered as `warning[zero]: ...`.
OBLIGATION_CODES = ('zero', 'modulus', 'shift', 'position', 'lookup', 'parity', 'power')
CODES = ('compiler', *OBLIGATION_CODES)
# The end of a refusal's message (marble_math's Error.h): its kind, and for a resource its name and amounts.
_REFUSAL = re.compile(r' \[(?:out of a resource: (?P<name>[^:\]]+): (?:used (?P<used>\d+)|used more), allowed '
                      r'(?P<allowed>\d+)|(?P<kind>undecided|outside a target))\]$')


def refusal_kind(message: str) -> tuple[str | None, re.Match | None]:
    """The kind a refusal's message ends with (its first line; a snippet may follow): 'out of a resource', 'undecided',
    'outside a target', or None for a message that is no refusal; and the match, with a resource's name and amounts."""
    found = _REFUSAL.search(message.partition('\n')[0])
    if found is None:
        return None, None
    return ('out of a resource' if found['name'] is not None else found['kind']), found


def is_compiler_fault(message: str) -> bool:
    """Whether a compiler error's text reports a fault the compiler found in itself, never a refusal: the code its one
    renderer writes (`error.internal: MARBLE found a compiler fault during ...`), or the words of a diagnostic that
    still says `internal error` (the dev builds' normalization checks: `internal error (error.internal): ...`). A
    budget's refusal, an undecided answer and a rejected request say neither."""
    return 'error.internal' in message or 'internal error' in message


class CompilerDiagnostic(MarbleError):
    """A diagnostic of the compiler: its severity is MLIR's (error, warning, remark), its code `compiler`."""
    codes = CODES

    def __init__(self, severity: str, message: str, span: Span, origin: tuple[Frame, ...], notes: tuple[str, ...]):
        code, _, rest = message.partition(': ')
        if code not in OBLIGATION_CODES:
            code, rest = 'compiler', message
        super().__init__(code, rest, span, notes, origin)
        message = rest
        self.severity = severity
        kind, found = refusal_kind(message)
        if kind == 'out of a resource':
            self.kind, self.resource = kind, found['name']
            self.used = int(found['used']) if found['used'] is not None else None
            self.allowed = int(found['allowed'])
        elif kind is not None:
            self.kind = kind


def _span(file: str, line: int, col: int, sources: Sources) -> Span:
    """The span of the token at line:col (the construct's first), with offsets when the file is known."""
    text = sources.get(file)
    lines = text.split('\n') if text is not None else []
    rest = lines[line - 1][col - 1:] if 1 <= line <= len(lines) else ''
    token = _NAME.match(rest)
    width = len(token.group()) if token else 1
    start = sum(len(entry) + 1 for entry in lines[:line - 1]) + col - 1 if lines else 0
    return Span(file, line, col, line, col + width, start, start + width)


def _frame(span: Span, sources: Sources) -> Frame:
    """The use at `span`, named by the definition written there."""
    text = sources.get(span.file)
    lines = text.split('\n') if text is not None else []
    rest = lines[span.line - 1][span.col - 1:] if 1 <= span.line <= len(lines) else ''
    token = _NAME.match(rest)
    return Frame(token.group() if token else '?', span)


def diagnostics(text: str, sources: Sources) -> list[CompilerDiagnostic]:
    """The diagnostics in the compiler's output `text`: each error, warning or remark, with the notes `called from`
    that follow it as its chain of uses, and any other note as a note."""
    out: list[tuple] = []  # (severity, message, span, callers, notes)
    skipping = False  # the lines of a note's IR dump
    for raw in text.splitlines():
        m = _LINE.match(raw)
        if m is None:
            if out and not skipping and raw.strip():
                severity, message, span, callers, notes = out[-1]
                if _CARET.match(raw):  # MLIR's own snippet (the source line, then a caret): ours is rendered instead
                    shown = (sources.get(span.file) or '').split('\n')[span.line - 1:span.line]
                    if shown and message.endswith('\n' + shown[0]):
                        out[-1] = (severity, message[:-len(shown[0]) - 1], span, callers, notes)
                    continue
                out[-1] = (severity, message + '\n' + raw, span, callers, notes)
            continue
        file, line, col = m.group('file'), int(m.group('line')), int(m.group('col'))
        span = _span(file, line, col, sources)
        if m.group('kind') != 'note':
            skipping = False
            out.append((m.group('kind'), m.group('message'), span, [], []))
        elif not out:
            continue
        elif m.group('message') == 'called from':
            out[-1][3].append(span)
        elif m.group('message').startswith('see current operation'):
            skipping = True
        else:
            skipping = True  # a note's own continuation lines are not the message's
            out[-1][4].append(m.group('message'))
    return [CompilerDiagnostic(severity, message, span, tuple(_frame(use, sources) for use in reversed(callers)),
                               tuple(notes))
            for severity, message, span, callers, notes in out]


def render_compiler(text: str, sources: Sources) -> str:
    """`text`, the compiler's diagnostics, as the front end renders its own; a text with none of that form as it is."""
    found = diagnostics(text, sources)
    return '\n'.join(render(d, sources) for d in found) if found else text
