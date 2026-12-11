"""The count formulas of a compile report, for tools/compare_builds.py: whether a formula is a closed form, and its
exact value at a size.

A report gives each frontier member's T, R, qubits and gates as an expression in the program's parameters
(math/lib/ExactExprText.cpp writes them): numbers, the parameters, + - * / ^, and the functions of that printer. A
closed form uses only those. An opaque call is any other function applied (a named function of the compiler's, whose
value only the compiler can compute), a value found by lowering (`max|u_k|`), or no expression at all ("unknown").

A count's value is computed exactly (fractions, integers of any size) for the integer functions a count uses: w (the
register's width, ceil(log2 m), w(1) = 0), tz (trailing zeros), popcount, positive (1 for a value at least 1, else 0),
mod (the floor's remainder, a mod 0 = a), max and abs. A formula that uses another function (exp, tcount, ...) or that
would build a number past MAX_BITS is not evaluated (NotEvaluated), and the comparison says so."""
from __future__ import annotations

import re
from fractions import Fraction

# The functions the report's printer writes (math/lib/ExactExprText.cpp: XOp's calls); any other name applied is an
# opaque call.
PRINTED = frozenset({'max', 'abs', 'sqrt', 'arccos', 'arctan', 'cos', 'sin', 'exp', 'log', 'conj', 'arg', 'w', 'tz',
                     'mod', 'popcount', 'tcount', 'rcount', 'positive'})
CONSTANTS = frozenset({'pi', 'I'})
FOUND = re.compile(r'max\|u_\d+\|')  # a bound found by lowering (XOp::found): no closed form
MAX_BITS = 1 << 16  # the largest number an evaluation builds: a count at 2^100 needs a few hundred bits
TOKEN = re.compile(r'\s*(?:(?P<number>\d+(?:\.\d+)?)|(?P<name>[A-Za-z_][A-Za-z_0-9]*)|(?P<op>[-+*/^(),]))')


class NotEvaluated(ValueError):
    """The formula has no exact value here: a function a count does not use, or a number past MAX_BITS."""


def calls(text: str) -> set[str]:
    """The names applied in `text` (a name followed by an opening parenthesis)."""
    return set(re.findall(r'([A-Za-z_][A-Za-z_0-9]*)\s*\(', text))


_DEFINITION = re.compile(r' \((#\d+) = ')


def shared_parts(text: str) -> tuple[str, list[tuple[str, str]]]:
    """A formula as the report prints it (math's readable_text): a tree, or the spelling with each shared part written
    once and named, `root (#1 = ...) (#2 = ...)`, a part reading only earlier ones. The root and the parts in order;
    a tree is its own root with no parts."""
    first = _DEFINITION.search(text)
    if first is None:
        return text, []
    parts, at, rest = [], 0, text[first.start():]
    while at < len(rest):
        opening = _DEFINITION.match(rest, at)
        if opening is None:
            raise ValueError(f'not a formula with named parts: {text[:200]}')
        depth, end = 1, opening.end()
        while depth:  # the part's closing parenthesis
            depth += {'(': 1, ')': -1}.get(rest[end], 0)
            end += 1
        parts.append((opening.group(1), rest[opening.end():end - 1]))
        at = end
    return text[:first.start()], parts


def _named(text: str) -> str:
    """A part's name read as a parameter: #3 as shared_3."""
    return re.sub(r'#(\d+)', r'shared_\1', text)


def closed(text: str | None) -> bool:
    """Whether `text` is a closed form: an expression that applies only the printer's functions (in its root and in
    every named part)."""
    if not text or text == 'unknown' or FOUND.search(text):
        return False
    root, parts = shared_parts(text)
    return all(calls(_named(piece)) <= PRINTED for piece in (root, *(definition for _, definition in parts)))


def _width(m: int) -> int:
    if m < 0:
        raise NotEvaluated('w of a negative number')
    return (m - 1).bit_length() if m > 1 else 0


def _tz(m: int) -> int:
    if m == 0:
        raise NotEvaluated('tz(0)')
    return (m & -m).bit_length() - 1


def _mod(a: int, m: int) -> int:
    return a if m == 0 else a % m


FUNCTIONS = {'w': (1, _width), 'tz': (1, _tz), 'popcount': (1, lambda m: bin(abs(m)).count('1')),
             'positive': (1, lambda v: 1 if v >= 1 else 0), 'mod': (2, _mod), 'abs': (1, abs),
             'max': (None, lambda *v: max(v))}
INTEGER_ONLY = {'w', 'tz', 'popcount', 'mod'}


def _big(v: Fraction) -> Fraction:
    if v.numerator.bit_length() > MAX_BITS or v.denominator.bit_length() > MAX_BITS:
        raise NotEvaluated(f'a number of more than {MAX_BITS} bits')
    return v


class _Reader:
    """A recursive-descent reader of the printer's grammar, evaluating as it reads:
    sum := product (('+'|'-') product)*; product := unary (('*'|'/') unary)*; unary := '-' unary | power;
    power := operand ('^' unary)?; operand := number | name | name '(' sum (',' sum)* ')' | '(' sum ')'."""

    def __init__(self, text: str, at: dict[str, int]):
        self.tokens, self.k, self.at = [], 0, at
        pos = 0
        while pos < len(text):
            m = TOKEN.match(text, pos)
            if not m or m.end() == pos:
                if text[pos:].strip() == '':
                    break
                raise NotEvaluated(f'cannot read {text[pos:pos + 20]!r}')
            pos = m.end()
            self.tokens.append(next((kind, value) for kind, value in m.groupdict().items() if value is not None))

    def peek(self) -> str | None:
        return self.tokens[self.k][1] if self.k < len(self.tokens) else None

    def take(self, want: str | None = None):
        kind, value = self.tokens[self.k] if self.k < len(self.tokens) else (None, None)
        if want is not None and value != want:
            raise NotEvaluated(f'expected {want!r}, read {value!r}')
        self.k += 1
        return kind, value

    def whole(self) -> Fraction:
        v = self.sum()
        if self.k != len(self.tokens):
            raise NotEvaluated(f'cannot read past {self.peek()!r}')
        return v

    def sum(self) -> Fraction:
        v = self.product()
        while self.peek() in ('+', '-'):
            v = _big(v + self.product() if self.take()[1] == '+' else v - self.product())
        return v

    def product(self) -> Fraction:
        v = self.unary()
        while self.peek() in ('*', '/'):
            if self.take()[1] == '*':
                v = _big(v * self.unary())
            else:
                d = self.unary()
                if d == 0:
                    raise NotEvaluated('a division by 0')
                v = _big(v / d)
        return v

    def unary(self) -> Fraction:
        if self.peek() == '-':
            self.take()
            return -self.unary()
        return self.power()

    def power(self) -> Fraction:
        base = self.operand()
        if self.peek() != '^':
            return base
        self.take()
        exponent = self.unary()
        if exponent.denominator != 1:
            raise NotEvaluated('a fractional power')
        e = exponent.numerator
        bits = max(base.numerator.bit_length(), base.denominator.bit_length())
        # the power's larger part has more than abs(e) * (bits - 1) bits whatever the base is (a fraction below 1
        # grows its denominator as a base above 1 grows its numerator): refused here, before it is built
        if (abs(base) > 1 and abs(e) * bits > MAX_BITS) or abs(e) * (bits - 1) >= MAX_BITS:
            raise NotEvaluated(f'a power of more than {MAX_BITS} bits')
        if base == 0 and e < 0:
            raise NotEvaluated('0 to a negative power')
        return _big(base ** e)

    def operand(self) -> Fraction:
        kind, value = self.take()
        if kind == 'number':
            return Fraction(value)
        if value == '(':
            v = self.sum()
            self.take(')')
            return v
        if kind != 'name':
            raise NotEvaluated(f'cannot read {value!r}')
        if self.peek() != '(':
            if value not in self.at:
                raise NotEvaluated(f'{value} has no value here')
            return Fraction(self.at[value])
        self.take('(')
        args = [self.sum()]
        while self.peek() == ',':
            self.take()
            args.append(self.sum())
        self.take(')')
        if value not in FUNCTIONS:
            raise NotEvaluated(f'{value} is not a function a count uses')
        arity, function = FUNCTIONS[value]
        if arity is not None and len(args) != arity:
            raise NotEvaluated(f'{value} takes {arity} arguments')
        if value in INTEGER_ONLY:
            if any(a.denominator != 1 for a in args):
                raise NotEvaluated(f'{value} of a fraction')
            args = [a.numerator for a in args]
        return _big(Fraction(function(*args)))


def value(text: str, at: dict[str, int]) -> Fraction:
    """The exact value of the formula `text` with each parameter at its size in `at`."""
    if not closed(text):
        raise NotEvaluated('not a closed form')
    root, parts = shared_parts(text)
    known: dict[str, Fraction | int] = dict(at)
    for name, definition in parts:  # each part once, in order: a part reads only earlier ones
        known[_named(name)] = _Reader(_named(definition), known).whole()
    return _Reader(_named(root), known).whole()
