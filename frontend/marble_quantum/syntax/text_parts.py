"""Build text in pieces so an enclosing expression needn't copy its children's text."""

from marble_quantum.syntax.traversal import Stack


def separated(separator, parts):
    text = []
    for part in parts:
        if text:
            text.append(separator)
        text.append(part)
    return tuple(text)


def render_text(parts) -> str:
    pending = Stack([parts])
    words = []
    while pending:
        part = pending.pop()
        if isinstance(part, str):
            words.append(part)
        else:
            pending.visit(part)
    return ''.join(words)
