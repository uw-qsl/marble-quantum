"""Generated sums and products: the compiler's value of each is the sum (the product) of its points.

A random scalar S is built from `sum` and `prod` binders over what the closed forms of marble_math read (ExactBinders.h):
polynomials, powers of a number, brackets and conditionals that cut the range, div / mod / shifts / bits, quotients,
fractions and negative numbers, a second parameter in the bounds and the cuts, a binder inside a binder. It is compiled
as (1 + S)·I and as (-1 + S)·I on two points at every size of a ladder; alpha is |1 + S| and |-1 + S|, which give S
with its sign. The oracle is the front end's own evaluation (marble.evaluate), which adds the points one by one in
Python: no binder is read there, so none of the closed forms. A binder's points are visited by the compiler too where
its body has at least as many nodes as it has points, so the ladder goes to 257 points.

With `conventions` the bodies reach the language's conventions (s / 0 = 0, e div 0 = 0, e mod 0 = e, a shift by a
negative amount, a bit outside its operand) and the compile is the lenient one. Each case is its generator's seed, so a
failure names the program. MARBLE_LONG=1 runs ten times the cases."""
import ast
import json
import os
import random
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

SIZES = list(range(1, 25)) + [31, 32, 33, 47, 64, 100, 257]
PRODUCT_SIZES = list(range(1, 15))  # a product's values grow as a factorial does
SECOND = [1, 2, 3, 5, 8, 13, 21, 34]
RATIOS = ['2', '3', '(1/2)', '(1/3)', '(-2)', '(-1/2)', '(3/2)', '(-3/2)', '0.5', '1.5', '(-1)', '1', '(2/3)', '5']
CASES = 400 if os.environ.get('MARBLE_LONG') else 40
WIDE = str(int('1011' * 80, 2))  # a number of 320 bits: its digits at every position the ladder reaches


class Maker:
    """One random scalar: `binder` gives its text and whether it holds a product."""

    def __init__(self, rng, conventions):
        self.rng = rng
        self.conventions = conventions
        self.variables = []  # the binders' variables in scope, innermost last
        self.product = False

    def pick(self, *options):
        return self.rng.choice(options)

    def variable(self):
        return self.rng.choice(self.variables)

    def number(self):
        if self.rng.random() < 0.8:
            return str(self.pick(0, 1, 1, 2, 2, 3, 4, 5, 7, 8, 11, 16, 23, 30, 37))
        return str(self.rng.randint(-9, 40))

    def operand(self):
        r = self.rng.random()
        if r < 0.5:
            return self.variable()
        if r < 0.8:
            return f'(-{self.number()})' if self.rng.random() < 0.2 else self.number()
        return self.pick('n', 'm', 'n', '(n - 1)', '(m + 1)')

    def linear(self):
        """a·k + b: what an exponent or a cut usually is."""
        form = self.pick('{k}', '({k} + {b})', '({k} - {b})', '({a} * {k})', '(({a} * {k}) + {b})',
                         '(({a} * {k}) - {b})', '({b} - {k})', '({k} - m)', '(n - {k})', '(n - 1 - {k})')
        return form.format(k=self.variable(), a=self.pick(2, 2, 3, 4), b=self.pick(1, 1, 2, 3, 4, 5, 7, 12))

    def amount(self):
        """A shift's amount: negative at some points only with the conventions."""
        forms = ['{k}', '({k} + {b})', '({a} * {k})', '({k} mod 3)', '({k} div 2)', '1', '2', '3']
        if self.conventions:
            forms += ['({k} - {b})', '({b} - {k})', '({k} - m)', '(n - 3 - {k})', '(-1)']
        return self.rng.choice(forms).format(k=self.variable(), a=self.pick(2, 3), b=self.pick(1, 2, 5))

    def condition(self, depth):
        left = self.index(depth - 1) if self.rng.random() < 0.4 else self.linear()
        right = self.pick(self.number(), self.number(), 'm', 'n', '(n - 2)', '(2 * m)', self.operand())
        return f'{left} {self.pick("<", "<=", "==", "!=", ">=", ">")} {right}'

    def index(self, depth):
        if depth <= 0 or self.rng.random() < 0.2:
            return self.operand() if self.rng.random() < 0.7 else self.linear()
        kind = self.rng.choices(['add', 'sub', 'mul', 'div', 'mod', 'shl', 'shr', 'and', 'xor', 'pow', 'ipow', 'if',
                                 'bracket', 'digit', 'growing'], [14, 10, 10, 9, 9, 3, 5, 4, 4, 5, 6, 6, 9, 4, 5])[0]
        if kind == 'growing':  # a digit over a growing power: the dividend is another number on each piece of the range
            k = self.variable()
            return f'((({WIDE} >> {k}) & {self.pick(1, 1, 3)}) {self.pick("div", "mod")} ({self.pick(2, 2, 3)} ^ {k}))'
        a = self.index(depth - 1)
        if kind in ('add', 'sub'):
            return f'({a} {"+" if kind == "add" else "-"} {self.index(depth - 1)})'
        if kind == 'mul':
            return f'({a} * {self.operand()})'
        if kind in ('div', 'mod'):
            k = self.variable()
            by = ['2', '2', '3', '4', '5', '7', '(-2)', '(-3)', '1', '(-1)', 'n', '(-n)', 'm', '16', '(n + m)',
                  f'(2 ^ {k})', f'(2 ^ {k})', f'(3 ^ {k})', f'(2 ^ ({k} + 1))', f'(2 ^ ({k} div 2))']
            if self.conventions:
                by += ['0', '0', f'({self.variable()} - 2)', '(n - 4)', f'({self.variable()} mod 3)']
            return f'({a} {kind} {self.rng.choice(by)})'
        if kind in ('shl', 'shr'):
            return f'({a} {"<<" if kind == "shl" else ">>"} {self.pick("1", "2", "3", self.amount())})'
        if kind in ('and', 'xor'):
            return f'({a} {"&" if kind == "and" else "xor"} {self.pick("1", "3", "5", "7", "12", self.operand())})'
        if kind == 'pow':  # a small power of an index expression
            return f'({a} ^ {self.pick(2, 2, 3, 4)})'
        if kind == 'ipow':  # a number to an index: 2^k, 3^(k div 2)
            k = self.variable()
            return f'({self.pick(2, 2, 3, 5, "(-2)", "(-1)", 1, 0)} ^ {self.pick(k, f"({k} div 2)", f"({k} mod 3)", f"(2 * {k})")})'
        if kind == 'if':
            return f'(if {self.condition(depth)} then {self.index(depth - 1)} else {a})'
        if kind == 'bracket':
            return f'([{self.condition(depth)}] * {a})'
        # a digit of a number: its position inside the number's width, or outside it with the conventions
        number, width = self.pick((1000, 9), (12345, 13), (255, 8), (699050, 19), (43690, 15))
        k = self.variable()
        positions = [f'({k} mod {width})', f'({k} mod {width - 2})', f'(({k} * 3) mod {width})',
                     f'({width - 1} - ({k} mod {width}))']
        if self.conventions:
            positions += [k, f'({k} - 2)', f'({width + 2} - {k})', f'(2 * {k})']
        return f'(({number} >> {self.rng.choice(positions)}) & {self.pick(1, 1, 3, 7)})'

    def value(self, depth):
        if depth <= 0 or self.rng.random() < 0.15:
            return self.index(1)
        kind = self.rng.choices(['index', 'add', 'sub', 'mul', 'scale', 'quot', 'geom', 'bracket', 'if', 'ipow', 'exp'],
                                [14, 14, 9, 9, 8, 6, 16, 9, 5, 5, 0.6])[0]
        if kind == 'index':
            return self.index(depth)
        a = self.value(depth - 1)
        if kind in ('add', 'sub'):
            return f'({a} {"+" if kind == "add" else "-"} {self.value(depth - 1)})'
        if kind == 'mul':
            return f'({a} * {self.value(depth - 1)})'
        if kind == 'scale':
            return f'({self.pick("(1/2)", "(-1/3)", "0.25", "(-2.5)", "(7/4)", "3", "(-1)")} * {a})'
        if kind == 'quot':
            k = self.variable()
            by = ['2', '3', '(-4)', f'({k} + 1)', f'((2 * {k}) + 1)', f'({k} + 4)', f'((3 * {k}) - 1)', '(n + 1)', 'm']
            if self.conventions:
                by += [f'({k} - 3)', f'({k} - m)', f'(({k} - 1) * ({k} - 4))', '0']
            return f'({a} / {self.rng.choice(by)})'
        if kind == 'geom':
            power = f'({self.rng.choice(RATIOS)} ^ {self.linear()})'
            return power if self.rng.random() < 0.5 else f'({self.index(1)} * {power})'
        if kind == 'bracket':
            return f'([{self.condition(depth)}] * {a})'
        if kind == 'if':
            return f'(if {self.condition(depth)} then {a} else {self.value(depth - 1)})'
        if kind == 'ipow':
            return f'({self.index(1)} ^ {self.pick(2, 3, 5)})'
        return f'exp({self.pick("(-1/2)", "0.25", "(-1)", "(1/3)")} * {self.linear()})'

    def factor(self, variable):
        """A product's body: short, so that its values stay of a size the points can be multiplied at."""
        ratio = self.rng.choice(RATIOS)
        kind = self.rng.randrange(6)
        if kind == 0:
            return self.linear()
        if kind == 1:
            return f'({ratio} ^ {self.linear()})'
        if kind == 2:
            return f'(({variable} + 1) / ({variable} + 2))'
        if kind == 3:
            return f'(1 + ({ratio} ^ {variable}))'
        if kind == 4:
            return f'({self.index(1)} * ({ratio} ^ {self.linear()}))'
        return f'(if {self.condition(1)} then {self.value(1)} else 1)'

    def binder(self, depth, nested=True):
        variable = ['k', 'l'][len(self.variables)]
        self.variables.append(variable)
        product = self.rng.random() < 0.15
        if product:
            self.product = True
            body = self.factor(variable)
        else:
            body = self.value(depth)
            if nested and len(self.variables) < 2 and self.rng.random() < 0.2:  # a binder inside, reading the outer one
                inner = self.binder(max(1, depth - 1), nested=False)
                body = self.pick(f'({body} * {inner})', f'({body} + {inner})', inner)
        self.variables.pop()
        extent = self.rng.choices(['n', '(n + 1)', '(2 * n)', '(n + m)', 'm', '7', '(n * 2 + 3)', '(n - 1 + m)', '40'],
                                  [12, 3, 3, 3, 3, 1, 1, 2, 1])[0]
        return f'({"prod" if product else "sum"} {variable} : Range {extent}. {body})'


def scalar(seed, conventions):
    """(the scalar's text, whether it holds a product, the second parameter's value) of a seed."""
    rng = random.Random(seed)
    maker = Maker(rng, conventions)
    text = maker.binder(rng.choice([1, 2, 2, 3]))
    if rng.random() >= 0.7:
        second = maker.binder(rng.choice([1, 2]))
        text = rng.choice(['({a} + {b})', '({a} - {b})', '({a} * {b})', '((1/3) * {a} - {b})']).format(a=text, b=second)
    return text, maker.product, rng.choice(SECOND)


def written_number(text):
    """The number a text of integers, + - * / ^ and parentheses writes ('14/15 + 1/15 * 16^257'), or None."""
    if not re.fullmatch(r'[0-9+\-*/^() ]+', text):
        return None

    def number(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -number(node.operand)
        if isinstance(node, ast.BinOp):
            a, b = number(node.left), number(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.Pow) and b.denominator == 1 and abs(b) <= 100000:
                return a ** int(b)
        raise ValueError('not a number written out')

    try:
        return number(ast.parse(text.replace('^', '**'), mode='eval').body)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def close(decimal, want):
    """Whether a printed decimal is the wanted number to eight digits (a Fraction past a double's range too)."""
    try:
        got = Decimal(decimal)
    except InvalidOperation:
        return False
    want = Decimal(want.numerator) / Decimal(want.denominator) if isinstance(want, Fraction) else Decimal(repr(want))
    return abs(got - want) <= Decimal('1e-8') * max(Decimal(1), abs(want))


def points_values(checked, sizes, m):
    """1 + S at each size as the front end adds its points: a Fraction, or a float where the value is not rational."""
    out = []
    for n in sizes:
        entry = marble.evaluate(checked, {'n': n, 'm': m}, {}).matrix[0][0]
        value = entry.rational()
        if value is None:  # past the size rational() gives, or not rational
            value = written_number(entry.text())
        if value is None:
            value = complex(marble.evaluate_with_doubles(checked, {'n': n, 'm': m}, {}).matrix[0][0])
            assert abs(value.imag) <= 1e-12 * max(1.0, abs(value.real)), 'the generator makes real values'
            value = value.real
        out.append(value)
    return out


@pytest.mark.parametrize('conventions', [False, True], ids=['plain', 'conventions'])
@pytest.mark.parametrize('seed', range(CASES))
def test_a_generated_sums_value_is_its_points(seed, conventions):
    text, product, m = scalar(seed, conventions)
    sizes = PRODUCT_SIZES if product else SIZES
    try:
        offsets = {offset: marble.check_source(
            f'param n >= 1\nparam m >= 1\n[| [i == j] * ({offset} + {text}) | i, j : Range 2 |]\n')
            for offset in ('1', '(-1)')}
        wanted = points_values(offsets['1'], sizes, m)
    except marble.MarbleError as err:  # a value past the front end's own size limit: nothing to compare with
        pytest.skip(f'the front end does not evaluate it: {str(err).splitlines()[0][:120]}')
    for offset, shift in (('1', 0), ('(-1)', -2)):
        targets = {'n': [str(n) for n in sizes], 'm': [str(m)]}
        lenient = conventions
        text_report, _, diagnostics, failed = compiler.compile(core_mlir.program(offsets[offset]), targets, {}, False,
                                                               lenient, False)
        if not lenient and 'reaches the convention' in diagnostics:  # this body, read as the lenient compile reads it
            lenient = True
            text_report, _, diagnostics, failed = compiler.compile(core_mlir.program(offsets[offset]), targets, {},
                                                                   False, lenient, False)
        report = json.loads(text_report)
        assert not failed and not report['refusals'] and report['frontier'], (text, diagnostics[:400])
        assert [target['n'] for target in report['targets']] == [str(n) for n in sizes]
        head = report['frontier'][0]
        compared = 0
        for at, n in enumerate(sizes):
            want = abs(wanted[at] + shift)
            alpha, decimal = head['alpha']['at'][at], head['alpha']['decimal'][at]
            where = f'{offset} + {text} at n = {n}, m = {m}'
            for member in report['frontier'][1:]:  # another member's alpha is at least the norm
                other = member['alpha']['decimal'][at]
                if other != 'unknown':
                    assert Decimal(other) >= Decimal(float(want)) * (1 - Decimal('1e-8')), (where, member['realization'])
            if alpha == 'unknown':
                continue
            exact = written_number(alpha)
            if exact is not None and isinstance(want, Fraction):
                assert exact == want, where
            elif decimal != 'unknown':
                assert close(decimal, want), f'{where}: alpha {alpha[:200]} = {decimal}, its points give {want}'
            else:
                continue
            compared += 1
            for bound in ('lo', 'hi'):  # of a scalar matrix both are alpha, where known
                value = head[bound]['decimal'][at]
                assert value == 'unknown' or head[bound]['at'][at] == alpha or close(value, want), (where, bound)
        assert 2 * compared >= len(sizes), f'{offset} + {text}: only {compared} of {len(sizes)} sizes compared'
