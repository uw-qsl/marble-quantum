"""The contexts and sizes of the integration oracle (integration.py). A bug found in a program P alone was often really a
bug of P under a sign, a phase, one more control or a sum: `contexts` wraps a program of square shape in those, by text.
The program's last line is its result expression, its shape is read from the `use pauli(T)` line or from its first
comprehension's binders (`i, j : T`); a program whose shape cannot be read, or whose last line is not an expression, has
no contexts. A variant that does not check (a shape misread, a name taken) is dropped by `contexts`, never reported:
the oracle compares each variant with its own denotation, so a variant needs only to be a program.

`sizes` gives a program's target sizes: the domain's minimum and the next, a size that is not a power of 2 where the
program takes a modulus, and, for claims only, one large size."""
from __future__ import annotations

import re

import corpus_compile as C
import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError

IDENTITY, PROGRAM = 'IdentityCtx', 'ProgramCtx'
KEYWORDS = ('def ', 'param ', 'use ', 'type ', 'table ', 'const ', 'import ')
# variant name -> the result expression over P (the program) and I (the identity of its shape)
VARIANTS = {
    'neg': '-P',
    'phase': 'im * P',
    'difference': '0.5 * P - 2 * P',
    'plus identity': 'P + I',
    'two controls': '2 * ((P + 3 * I) @ (P + 5 * I))',
    'three controls': 'P + 2 * ((P + 3 * I) @ (P + 5 * I) + 7 * I)',
    'sum': 'sum d : Range 2. (d + 1) * P',
}


def split_top(text: str, sep: str = ',') -> list[str]:
    """`text` cut at the separators outside brackets."""
    out, depth, start = [], 0, 0
    for k, ch in enumerate(text):
        depth += (ch in '([') - (ch in ')]')
        if ch == sep and depth == 0:
            out.append(text[start:k])
            start = k + 1
    return [x.strip() for x in out + [text[start:]]]


def shape_of(source: str) -> str | None:
    """The type T of the square result `source` (`use pauli(T)`, else the first comprehension's `i, j : T`), or None."""
    if m := re.search(r'^use\s+pauli\((.*)\)\s*$', source, re.M):
        return m[1]
    end = source.find('|]')
    start = source.rfind(' | ', 0, end)
    if end < 0 or start < 0:
        return None
    binders, pending = [], []  # (names, type) groups
    for item in split_top(source[start + 3:end]):
        name, colon, shape = item.partition(':')
        pending.append(name.strip())
        if colon:
            binders.append((pending, shape.strip()))
            pending = []
    if pending or sum(len(names) for names, _ in binders) != 2 or len({shape for _, shape in binders}) != 1:
        return None
    return binders[0][1]


def declarations(source: str) -> tuple[list[str], str]:
    """(the leading declarations, the result expression): a declaration starts with a keyword and runs to balanced
    brackets, and the expression is all that follows, comments and blank lines aside."""
    lines = [line for line in source.splitlines() if line.strip() and not line.lstrip().startswith('#')]
    head, k = [], 0
    while k < len(lines) and lines[k].startswith(KEYWORDS):
        text = lines[k]
        while text.count('(') + text.count('[') > text.count(')') + text.count(']') and k + 1 < len(lines):
            k += 1
            text += '\n' + lines[k]
        head.append(text)
        k += 1
    return head, '\n'.join(lines[k:])


def contexts(source: str) -> list[tuple[str, str]]:
    """(name, source) of each variant of `source` that checks; empty where the shape or the result is not readable."""
    head, body = declarations(source)
    shape = shape_of(source)
    if not body or shape is None or IDENTITY in source or PROGRAM in source:
        return []
    head += [f'def {IDENTITY} = [| [i == j] | i, j : {shape} |]', f'def {PROGRAM} = (\n{body}\n)']
    out = []
    for name, expr in VARIANTS.items():
        text = '\n'.join(head + [re.sub(r'\bP\b', PROGRAM, re.sub(r'\bI\b', IDENTITY, expr))]) + '\n'
        try:
            marble.check_source(text)
        except MarbleError:
            continue
        out.append((name, text))
    return out


def sizes(source: str, large: int | None = None) -> list[dict]:
    """The domain's minimum and the next size; with a modulus in the text, a size no parameter of which is a power of 2;
    with `large` = k, all parameters at 2^k as well (claims only: too big to simulate)."""
    prog = marble.check_source(source)
    out = C.points(prog)[:2]
    if prog.parameters and re.search(r'\bmod\s*\(*\s*[A-Za-z]', source):
        out += [p for p in (_odd(prog, s) for s in range(1, 64)) if p and p not in out][:1]
    if large and prog.parameters:
        out.append(_checked(prog, {p: 2 ** large for p in prog.parameters}) or {})
    return [p for p in out if p or not prog.parameters]


def _checked(prog, point: dict) -> dict | None:
    try:
        prog.domain().check(point)
    except MarbleError:
        return None
    return point


def _odd(prog, shift: int) -> dict | None:
    """Every parameter at its minimum + `shift`, if that is in the domain and no value is a power of 2."""
    minima = prog.domain().minima
    point = {p: minima.get(p, 0) + shift for p in prog.parameters}
    return None if any(v & (v - 1) == 0 for v in point.values()) else _checked(prog, point)
