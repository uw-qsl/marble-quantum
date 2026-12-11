"""The marble dialect's text read back as a front-end program: any program the compiler prints,
in its custom form with MLIR's aliases, becomes MARBLE source, which the front end expands and checks as it does a
program, so its evaluator gives the denotation.

Each operation's value is a definition: `def v3 = ...` at the top, and `def v7(k) = ...` inside a sum or a dsum over
k, whose variables (outermost first) are its arguments; a value used twice is one definition, used twice, so the
program is as large as the text. Formulas are the program syntax with sigils (formula_text): `$x` is
the variable x, `$1` the variable of the formula's outermost binder (a level, as marble_math prints it), `@a` the
const a, `@t[...]` and `@u{...}` lookups. A shape's sizes are Range types, several a product, none Unit. The names the
reader makes, for values and levels, take a prefix that no name of the text has, and so do a binder whose name the
source cannot bind (a keyword, a parameter's, or a const's or a table's) and a const or a table named like a keyword or
a parameter. The parameters are those the program's domain names, every one of them (core_mlir.domain_text). Types are
read for their shapes only: the front end derives each term's type (core_mlir_tokens reads them).
"""
from __future__ import annotations

import re

from marble_quantum.syntax.traversal import call, iterative
import marble_quantum as marble
from marble_quantum.syntax.core_mlir_tokens import Tokens, error, prefix, range_type
from marble_quantum.syntax.lexer import KEYWORDS
from marble_quantum.types.program import CheckedProgram

_JOINS = {'marble.add': ' + ', 'marble.matmul': ' @ ', 'marble.kron': ' kron '}


class _Reader(Tokens):
    def __init__(self, text: str):
        super().__init__(text)
        words = set(re.findall(r'[A-Za-z_]\w*', text))
        self.value_prefix, self.level_prefix, self.binder_prefix, self.symbol_prefix = (
            prefix(words, c) for c in 'vbxs')
        self.decls: list[str] = []
        self.defs: list[str] = []
        self.params: set[str] = set()
        self.declared = {self.tokens[i + 1][1:] for i, t in enumerate(self.tokens[:-1])
                         if t in ('marble.const', 'marble.table')}

    def binder(self, name: str) -> str:
        """A binder's name in the source: as written, unless the source cannot bind it there."""
        taken = name in KEYWORDS or name in self.params or name in self.declared
        return f'{self.binder_prefix}{name}' if taken else name

    def symbol(self, name: str) -> str:
        """A const's or a table's name in the source: as written, unless the source cannot declare it (a keyword, or a
        parameter's)."""
        return f'{self.symbol_prefix}{name}' if name in KEYWORDS or name in self.params else name

    def formula(self, text: str) -> str:
        """Formula text as MARBLE source: its sigils dropped, a level as the level prefix and its number, a binder's
        variable by its name in the source, a scalar lookup's braces as brackets."""
        out = re.sub(r'@([A-Za-z_]\w*)\{', lambda m: f'@{m.group(1)}[', text).replace('}', ']')
        out = re.sub(r'\$(\d+)', lambda m: f'{self.level_prefix}{m.group(1)}', out)
        out = re.sub(r'\$([A-Za-z_]\w*)', lambda m: self.binder(m.group(1)), out)
        return re.sub(r'@([A-Za-z_]\w*)', lambda m: self.symbol(m.group(1)), out)

    # ------------------------------------------------------------ attributes and types

    def attribute(self) -> str:
        """A formula attribute's text, inline or by its alias, in parentheses."""
        self.take('(')
        t = self.take()
        match t:
            case _ if t in self.aliases:
                text = self.aliases[t]
            case '#marble.scalar' | '#marble.index':
                self.take('<')
                text = self.string()
                self.take('>')
            case _:
                raise error(f'expected a formula attribute, not {t!r}')
        self.take(')')
        return self.formula(text)

    # ------------------------------------------------------------ operations

    def program(self) -> str:
        while self.peek() is not None and self.peek()[0] in '#!':
            name = self.take()
            self.take('=')
            if name.startswith('#'):
                kind = self.take()
                self.take('<')
                self.aliases[name] = self.string()
                self.take('>')
                if kind not in ('#marble.scalar', '#marble.index'):
                    raise error(f'{name} is not a formula: {kind}')
            else:
                self.aliases[name] = self.type_()
        for word in ('module', '{', 'marble.program'):
            self.take(word)
        # the minima, each `name >= k`; a constraint on an expression is implied again by the types it came from
        minima = dict(m.groups() for item in self.string().split(',')
                      if (m := re.fullmatch(r'\s*([A-Za-z_]\w*)\s*>=\s*(\d+)\s*', item)))
        self.params = set(minima)
        self.skip_attributes()
        self.take('{')
        result = self.region({}, [], 'marble.return')
        self.take('}')
        self.take('}')
        params = [f'param {p} >= {minima[p]}' for p in sorted(minima)]
        return '\n'.join(params + self.decls + self.defs + [result, ''])

    def skip_attributes(self) -> None:
        """`attributes {given = "..."}`, the sizes a program gives, which only the obligations read."""
        if self.peek() == 'attributes':
            for word in ('attributes', '{', 'given', '='):
                self.take(word)
            self.string()
            self.take('}')

    @iterative
    def region(self, values: dict, binders: list[str], end: str) -> str:
        """The operations up to `end` (marble.return or marble.yield), each value a definition; the reference to the
        value `end` names."""
        while (t := self.take()) != end:
            match t:
                case 'marble.const':
                    self.decls.append(f'const {self.symbol(self.take()[1:])}')
                case 'marble.table':
                    name = self.take()[1:]
                    self.take(':')
                    kind = 'Index' if self.take() == 'index' else 'Value'
                    sizes = self.strings()
                    self.take('=')
                    entries = ', '.join(self.formula(e) for e in self.strings())
                    self.decls.append(f'table {self.symbol(name)} : {range_type(sizes)} -> {kind} = ({entries})')
                case _:
                    self.take('=')
                    term = yield call(self.operation, values, binders)  # a sum's region defines its values first
                    name = f'{self.value_prefix}{len(self.defs) + 1}'
                    args = f'({", ".join(map(self.binder, binders))})' if binders else ''
                    self.defs.append(f'def {name}{args} = {term}')
                    values[t] = name + args
        ref = self.ref(values)
        self.typed()
        return ref

    def ref(self, values: dict) -> str:
        value = self.take()
        if value not in values:
            raise error(f'{value} is not defined')
        return values[value]

    @iterative
    def operation(self, values: dict, binders: list[str]) -> str:
        """An operation's term, after its result's `%v =`."""
        op = self.take()
        match op:
            case 'marble.comp':
                row, _, col = self.string(), self.take(','), self.string()
                body = self.attribute()
                rows, cols = self.typed()
                return f'[| ({body}) | {self.binder(row)} : {range_type(rows)}, {self.binder(col)} : {range_type(cols)} |]'
            case _ if op in _JOINS:
                operands = [self.ref(values)]
                while self.peek() == ',':
                    self.take(',')
                    operands.append(self.ref(values))
                self.typed()
                return _JOINS[op].join(operands)
            case 'marble.sum' | 'marble.dsum':
                var = self.string()
                if var in binders:
                    raise error(f'a {op} binds "{var}", which an enclosing binder binds')
                shape = self.typed()
                self.take('{')
                body = yield call(self.region, dict(values), binders + [var], 'marble.yield')
                self.take('}')
                self.typed()
                return f'{op.removeprefix("marble.")} {self.binder(var)} : {range_type(shape)}. {body}'
            case 'marble.scale':
                factor = self.attribute()
                operand = self.ref(values)
                self.typed()
                return f'({factor}) * {operand}'
            case 'marble.adjoint' | 'marble.transpose':
                operand = self.ref(values)
                self.typed()
                return f"{operand}'" if op == 'marble.adjoint' else f'transpose({operand})'
            case _:
                raise error(f'unknown operation {op!r}')


def source(text: str) -> str:
    """The marble dialect text as MARBLE source."""
    return _Reader(text).program()


def read(text: str, name: str = '<marble dialect>') -> CheckedProgram:
    """The marble dialect text as a checked front-end program."""
    return marble.check_source(source(text), name)
