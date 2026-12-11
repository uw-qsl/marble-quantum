"""Read and compare exact reported values and independently supplied closed forms."""

from dataclasses import dataclass, field
from fractions import Fraction
from functools import cache
import operator
import re

from marble_quantum._native import math

TOKEN = re.compile(r'\s*(?:(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|([A-Za-z_][A-Za-z_0-9]*)|(.))')
FUNCTIONS = {'sqrt': 'sqrt', 'exp': 'exp', 'log': 'log', 'ln': 'log', 'conj': 'conjugate'}


class NotClosed(ValueError):
    pass


class Undecided(ValueError):
    pass


def compare(left, right):
    """Return −1, 0, 1, or None when exact arithmetic cannot establish an order."""
    if left.equals(right) == math.Tri.true_:
        return 0
    if left.real_less(right) == math.Tri.true_:
        return -1
    if right.real_less(left) == math.Tri.true_:
        return 1
    return None


def extreme(values, *, greatest):
    best, *rest = values
    for value in rest:
        order = compare(best, value)
        if order is None:
            raise Undecided('an extremum has no proved larger operand')
        if order == (-1 if greatest else 1):
            best = value
    return best


BINARY = {'+': operator.add, '-': operator.sub, '*': operator.mul, '/': operator.truediv,
          '^': lambda base, exponent: base.power(exponent)}
PRECEDENCE = {'+': 1, '-': 1, '*': 2, '/': 2, 'neg': 3, '^': 4}


@dataclass
class ExpressionFrame:
    closing: str = ''
    function: str = ''
    operators: list = field(default_factory=list)
    values: list = field(default_factory=list)
    arguments: list = field(default_factory=list)

    def reduce(self):
        operation = self.operators.pop()
        right = self.values.pop()
        value = -right if operation == 'neg' else BINARY[operation](self.values.pop(), right)
        self.values.append(value)

    def binary(self, operation):
        while self.operators:
            earlier = PRECEDENCE[self.operators[-1]]
            current = PRECEDENCE[operation]
            if earlier < current or (earlier == current and operation == '^'):
                break
            self.reduce()
        self.operators.append(operation)

    def value(self):
        while self.operators:
            self.reduce()
        return self.values.pop()

    def finish(self):
        value = self.value()
        if self.function in ('max', 'min'):
            return extreme([*self.arguments, value], greatest=self.function == 'max')
        if self.arguments:
            raise NotClosed(f'{self.function} expects one argument')
        if self.function == 'abs':
            return extreme([value, -value], greatest=True)
        return getattr(value, FUNCTIONS[self.function])() if self.function else value


def literal(arena, token, names):
    if token[0].isdigit():
        mantissa, marker, exponent = token.lower().partition('e')
        value = arena.number(Fraction(mantissa))
        return value * arena.number(10).power(arena.number(int(exponent))) if marker else value
    if token == 'pi':
        return arena.pi()
    if token in names:
        return arena.number(Fraction(names[token]))
    raise NotClosed(f'{token} has no value')


def read_tokens(arena, text, names):
    # One frame per open delimiter. Operators within a frame reduce in precedence order.
    frames = [ExpressionFrame()]
    tokens = [(n or w or s) for n, w, s in TOKEN.findall(text.replace('·', '*'))]
    index = 0
    need_operand = True
    while index < len(tokens):
        token = tokens[index]
        index += 1
        frame = frames[-1]
        if not need_operand:
            if token == frame.closing:
                value = frames.pop().finish()
                frames[-1].values.append(value)
                continue
            if token == ',' and frame.function and frame.closing == ')':
                frame.arguments.append(frame.value())
                need_operand = True
                continue
            if token in BINARY:
                frame.binary(token)
                need_operand = True
                continue
            if token == 'for' or (not token[0].isalnum() and token not in ('(', '|')):
                raise NotClosed('expected an operator or the end')
            frame.binary('*')  # juxtaposition
            need_operand = True
        if token == '-':
            frame.operators.append('neg')
        elif token == '(':
            frames.append(ExpressionFrame(closing=')'))
        elif token == '|':
            frames.append(ExpressionFrame(closing='|', function='abs'))
        elif token in FUNCTIONS or token in ('max', 'min', 'abs'):
            if index == len(tokens) or tokens[index] != '(':
                raise NotClosed(f'expected an argument to {token}')
            index += 1
            frames.append(ExpressionFrame(closing=')', function=token))
        else:
            frame.values.append(literal(arena, token, names))
            need_operand = False
    if len(frames) != 1 or need_operand:
        raise NotClosed('incomplete expression')
    return frames[0].finish()


def read(arena, text, names=None):
    if text in (None, '', 'unknown'):
        raise NotClosed('no value')
    if 'e' not in text.lower():
        try:
            return arena.number(Fraction(text))
        except ValueError:
            pass
    return read_tokens(arena, text, names or {})


@cache
def order(left, right):
    """Compare the exact values at a target, without using a printed decimal preview."""
    if left == right:  # one exact expression is one value, decided or not (an algebraic number's order may not be)
        return 0
    if isinstance(left, str) and isinstance(right, str) and 'e' not in (left + right).lower():
        try:
            a, b = Fraction(left), Fraction(right)
            return int(a > b) - int(a < b)
        except (ValueError, ZeroDivisionError):
            pass
    try:
        arena = math.ExactExpressions()
        return compare(read(arena, left), read(arena, right))
    except (ValueError, ZeroDivisionError, math.EvaluationError):
        return None
