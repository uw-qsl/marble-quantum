"""The marble dialect's text as tokens, for its reader (core_mlir_read): MLIR's strings, words and punctuation, and its
types, inline or by their aliases. Locations (`loc(...)` after an operation, and the aliases `#loc1 = loc(...)`) are not
tokens: the reader reads the program, and the compiler keeps the locations."""
from __future__ import annotations

import json
import re

from marble_quantum.diagnostics import MarbleError

_TOKEN = re.compile(r'''
    (?P<space>\s+|//[^\n]*)
  | (?P<string>"(?:[^"\\]|\\.)*")
  | (?P<word>[%@!#]?[A-Za-z_0-9][\w.$-]*|->)
  | (?P<punct>[{}()\[\]<>,:=])
''', re.VERBOSE)


def error(message: str) -> MarbleError:
    return MarbleError('parse', f'marble dialect text: {message}')


def prefix(words: set[str], first: str) -> str:
    """`first`, repeated until no word starts with it."""
    out = first
    while any(w.startswith(out) for w in words):
        out += first
    return out


def range_type(sizes: list[str]) -> str:
    return ' * '.join(f'Range ({s})' for s in sizes) if sizes else 'Unit'


def without_locations(raw: list[str]) -> list[str]:
    """`raw` without the locations: `loc` and its parenthesized text, and an alias defined as one, `#loc1 = loc(...)`."""
    out: list[str] = []
    i = 0
    while i < len(raw):
        if raw[i] == 'loc' and raw[i + 1:i + 2] == ['(']:
            if out[-2:-1] and out[-1] == '=' and out[-2].startswith('#'):
                del out[-2:]
            depth = 0
            i += 1  # past `loc`
            while i < len(raw):
                depth += (raw[i] == '(') - (raw[i] == ')')
                i += 1
                if depth == 0:
                    break
        else:
            out.append(raw[i])
            i += 1
    return out


class Tokens:
    def __init__(self, text: str):
        raw = []
        pos = 0
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if m is None:
                raise error(f'unexpected {text[pos:pos + 20]!r}')
            if m.lastgroup != 'space':
                raw.append(m.group())
            pos = m.end()
        self.tokens = without_locations(raw)
        self.at = 0
        self.aliases: dict[str, object] = {}

    def peek(self) -> str | None:
        return self.tokens[self.at] if self.at < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        t = self.peek()
        if t is None or (expected is not None and t != expected):
            raise error(f'expected {expected or "more"}, not {t!r}')
        self.at += 1
        return t

    def string(self) -> str:
        """An MLIR string's value: JSON's escapes, and MLIR's two-digit hex ones."""
        t = self.take()
        if not t.startswith('"'):
            raise error(f'expected a string, not {t!r}')
        return json.loads(re.sub(r'\\([0-9A-Fa-f]{2})', lambda m: f'\\u00{m.group(1)}', t))

    def strings(self) -> list[str]:
        self.take('[')
        out = []
        while self.peek() != ']':
            out.append(self.string())
            if self.peek() == ',':
                self.take(',')
        self.take(']')
        return out

    def type_(self):
        """A matrix type as (rows, cols), or a shape as a list of sizes, inline or by its alias."""
        t = self.take()
        if t in self.aliases:
            return self.aliases[t]
        if t not in ('!marble.matrix', '!marble.shape'):
            raise error(f'expected a marble type, not {t!r}')
        self.take('<')
        out = self.strings()
        if t == '!marble.matrix':
            self.take(',')
            out = (out, self.strings())
        self.take('>')
        return out

    def typed(self):
        """`: type`, and `-> type` after it if there is one; the last type."""
        self.take(':')
        if self.peek() == '(':  # a variadic operation's functional type
            self.take('(')
            while self.take() != ')':
                pass
        out = self.type_() if self.peek() != '->' else None
        if self.peek() == '->':
            self.take('->')
            out = self.type_()
        return out
