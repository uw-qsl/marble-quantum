"""The fuzzer's two original sources of programs: mutations of the test programs, and random programs that type-check
by construction. Each draws every choice from the random.Random it is given, so a program is determined by its seed.
"""
from __future__ import annotations

import random
from pathlib import Path

from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax.lexer import tokenize


# ---------------------------------------------------------------- mutations of the test programs

GROUPS = [['PLUS', 'MINUS', 'STAR'], ['EQEQ', 'LT', 'LE', 'NE', 'GT', 'GE'], ['MOD', 'DIV'], ['XOR', 'AMP'],
          ['SHL', 'SHR'], ['AND', 'OR']]
SPELL = {'PLUS': '+', 'MINUS': '-', 'STAR': '*', 'EQEQ': '==', 'LT': '<', 'LE': '<=', 'NE': '!=', 'GT': '>',
         'GE': '>=', 'MOD': 'mod', 'DIV': 'div', 'XOR': 'xor', 'AMP': '&', 'SHL': '<<', 'SHR': '>>', 'AND': 'and',
         'OR': 'or'}


class Mutator:
    """Changes to the programs under a seed directory (the fuzzer's --seeds: the repository's tests/programs/): mostly
    type-respecting (an integer for another, an operator for one of its class, a name for another of the program),
    so that most results still type-check; sometimes anything."""

    def __init__(self, seeds: Path):
        self.sources = [p.read_text() for p in sorted(seeds.rglob('*.mb'))]
        self.sources = [s for s in self.sources if not s.lstrip().startswith('library')]
        if not self.sources:
            raise ValueError(f'no programs to mutate under {seeds}')
        vocab = set()
        for s in self.sources:
            vocab.update(t.value for t in self.tokens(s))
        self.vocab = sorted(vocab | {'0', '1', '2', '-1', 'n', 'N', 'i', 'j', '(', ')', '[', ']', '.1', '.2'})

    @staticmethod
    def tokens(src: str) -> list:
        try:
            return [t for t in tokenize(src) if t.type != 'DECL_END']
        except MarbleError:
            return []

    def __call__(self, rng: random.Random) -> str:
        self.rng = rng
        out = self.rng.choice(self.sources)
        typed = self.rng.random() < 0.7
        for _ in range(self.rng.randint(1, 3)):
            out = self.typed(out) if typed else self.untyped(out)
        return out

    def typed(self, src: str) -> str:
        toks = self.tokens(src)
        names = sorted({t.value for t in toks if t.type == 'NAME'})
        cands = [t for t in toks if t.type in ('INT', 'NAME') or any(t.type in g for g in GROUPS)]
        if not cands:
            return src
        t = self.rng.choice(cands)
        if t.type == 'INT':
            new = str(self.rng.choice([0, 1, 2, 3, 4, 5, 7, 8, int(t.value) + 1, max(int(t.value) - 1, 0)]))
        elif t.type == 'NAME':
            new = self.rng.choice(names)
        else:
            new = SPELL[self.rng.choice(next(g for g in GROUPS if t.type in g))]
        return src[:t.start_pos] + new + src[t.end_pos:]

    def untyped(self, src: str) -> str:
        toks = self.tokens(src)
        if not toks:
            return src
        t = self.rng.choice(toks)
        a, b, op = t.start_pos, t.end_pos, self.rng.random()
        if op < 0.3:
            return src[:a] + src[b:]
        if op < 0.7:
            return src[:a] + self.rng.choice(self.vocab) + src[b:]
        if op < 0.85:
            return src[:b] + ' ' + self.rng.choice(self.vocab) + src[b:]
        u = self.rng.choice(toks)
        return src[:a] + src[u.start_pos:u.end_pos] + src[b:]


# ---------------------------------------------------------------- random programs

# Index types around Unit, the empty product, with their numbers of values. Unit has no axes, so a table over Unit or a
# product of Units has no index to look up, and the type check must refuse it (a program it accepts must not fail in
# the compiler, whose tables are over one axis or more); one with an axis beside its Units must compile.
INDEX_TYPES_AROUND_UNIT = {'Unit': 1, 'Unit * Unit': 1, 'Range 1': 1, 'Unit * Range 2': 2, 'Range 2 * Unit': 2}


class RandomPrograms:
    """Random programs that type-check by construction: comprehensions whose bodies use the patterns normalization
    reads (keys, comparisons, phases, parities, lookups, conditionals, sums), combined by the matrix operations.
    A type is a scalar type (a string) or a pair of them (a product). The exception: a table over a type around Unit,
    which is refused where it has no axes."""

    SCALAR = ['Range 2', 'Range 3', 'Range N', 'Range (N + 1)', 'Qubits n', 'Qubits 1', 'Range (2 * N)']

    def __call__(self, rng: random.Random) -> str:
        r = self.rng = rng
        self.fresh = 0
        decls = [r.choice(['param N', 'param N >= 1', 'param N >= 2']), r.choice(['param n', 'param n >= 1'])]
        self.tables = []
        if r.random() < 0.3:
            decls.append('table perm : Range 4 -> Index = (2, 0, 3, 1)')
            self.tables.append('perm')
        if r.random() < 0.2:
            decls.append('table w : Range 2 * Range 2 -> Value = (1, 0.5, -1, 2)')
            self.tables.append('w')
        self.const = r.random() < 0.2
        if self.const:
            decls.append('const c')
        out = self.type_()
        inp = out if r.random() < 0.6 else self.type_(product=isinstance(out, tuple))
        result = self.matrix(out, inp, 2)
        # drawn after the rest, so that the rest of each seed's program is what it was before this table
        if r.random() < 0.15:
            index_type, values = r.choice(list(INDEX_TYPES_AROUND_UNIT.items()))
            entries = ', '.join(r.choice(['1/2', '-1', '0.25', '2']) for _ in range(values))
            decls.append(f'table u : {index_type} -> Value = ({entries})')
        return '\n'.join(decls) + '\n' + result + '\n'

    def type_(self, product=None):
        product = self.rng.random() < 0.3 if product is None else product
        if product:
            return (self.rng.choice(['Range 2', 'Range 3', 'Qubits 1']), self.rng.choice(self.SCALAR))
        return self.rng.choice(self.SCALAR)

    @staticmethod
    def show(t) -> str:
        return f'{t[0]} * {t[1]}' if isinstance(t, tuple) else t

    @staticmethod
    def leaves(v: str, t) -> list:
        return [f'{v}.1', f'{v}.2'] if isinstance(t, tuple) else [v]

    def var(self) -> str:
        self.fresh += 1
        return f'v{self.fresh}'

    def matrix(self, out, inp, depth: int) -> str:
        r = self.rng
        ops = ['comp'] * 3
        if depth > 0:
            ops += ['add', 'scale', 'matmul', 'adjoint', 'transpose', 'sum']
            if isinstance(out, tuple) and isinstance(inp, tuple):
                ops += ['kron', 'kron']
                if out[0] == inp[0]:
                    ops += ['dsum']
        kind = r.choice(ops)
        if kind == 'comp':
            i, j = self.var(), self.var()
            body = self.value(self.leaves(i, out), self.leaves(j, inp), 2)
            return f'[| {body} | {i} : {self.show(out)}, {j} : {self.show(inp)} |]'
        if kind == 'add':
            return f'({self.matrix(out, inp, depth - 1)} {r.choice("+-")} {self.matrix(out, inp, depth - 1)})'
        if kind == 'scale':
            return f'{self.scalar()} * {self.matrix(out, inp, depth - 1)}'
        if kind == 'matmul':
            mid = r.choice([out, inp, self.type_()])
            return f'({self.matrix(out, mid, depth - 1)} @ {self.matrix(mid, inp, depth - 1)})'
        if kind == 'adjoint':
            return f"({self.matrix(inp, out, depth - 1)})'"
        if kind == 'transpose':
            return f'transpose({self.matrix(inp, out, depth - 1)})'
        if kind == 'sum':
            k = self.var()
            return f'(sum {k} : Range 2. ({r.choice(["1", "2"])} + {k}) * {self.matrix(out, inp, depth - 1)})'
        if kind == 'kron':
            return f'({self.matrix(out[0], inp[0], depth - 1)} kron {self.matrix(out[1], inp[1], depth - 1)})'
        k = self.var()                                                          # dsum
        return f'(dsum {k} : {out[0]}. ({k} + 1) * {self.matrix(out[1], inp[1], depth - 1)})'

    def scalar(self) -> str:
        return self.rng.choice(['2', '0.5', '-1', 'im', '(1 + im)', '(pi / 4)', 'c' if self.const else '3'])

    def index(self, li: list, lj: list, depth: int) -> str:
        r = self.rng
        if depth <= 0 or r.random() < 0.35:
            return r.choice(li + lj + li + lj + ['N', 'n', '0', '1', '2', '3'])
        a, b = self.index(li, lj, depth - 1), self.index(li, lj, depth - 1)
        op = r.choice(['+', '-', '*', 'mod', 'div', 'xor', '&', '>>', '<<', '^', 'lookup', 'neg', 'parity'])
        if op == 'lookup':
            return f'perm[({a}) mod 4]' if 'perm' in self.tables else f'(({a}) + ({b}))'
        if op == 'neg':
            return f'(-{a})'
        if op == 'parity':
            return f'parity({a})'
        if op == '^':
            return f'({a})^{r.choice(["2", "3", "n"])}'
        if op in ('>>', '<<'):
            return f'(({a}) {op} {r.choice(["1", "2", "n"])})'
        return f'(({a}) {op} ({b}))'

    def value(self, li: list, lj: list, depth: int) -> str:
        r = self.rng
        i, j = r.choice(li), r.choice(lj)
        kind = r.choice(['key', 'key', 'key', 'cmp', 'phase', 'walsh', 'bit', 'const', 'table', 'if', 'sum', 'mul',
                         'add', 'exp'])
        if depth <= 0 and kind in ('if', 'sum', 'mul', 'add'):
            kind = 'key'
        m = r.choice(['N', '2', '4', '2^n', '(N + 1)'])
        if kind == 'key':
            if len(li) == len(lj) == 2 and r.random() < 0.5:
                return ' * '.join(f'[{a} == {b}]' for a, b in zip(li, lj))
            return '[' + r.choice([f'{i} == {j}', f'{i} == ({j} + 1) mod {m}',
                                   f'({i} + {self.index(li, lj, 1)}) mod {m} == {j}',
                                   f'{i} == {j} xor {r.choice(["1", "3", "n"])}', f'{i} == N - 1 - {j}',
                                   f'{self.index(li, lj, 1)} == {self.index(li, lj, 1)}', f'{i} == 2 * {j}']) + ']'
        if kind == 'cmp':
            return f'[{self.index(li, lj, 1)} {r.choice(["<", "<=", "!="])} {self.index(li, lj, 1)}]'
        if kind == 'phase':
            return f'phase({self.index(li, lj, 2)}, {m})'
        if kind == 'walsh':
            return f'(-1)^parity({i} & {j})'
        if kind == 'bit':
            return f'(-1)^bit({r.choice([i, j])}, {r.choice(["0", "1", "n - 1"])})'
        if kind == 'const':
            return self.scalar()
        if kind == 'table':
            return f'w[({i} mod 2, {j} mod 2)]' if 'w' in self.tables else f'[{i} == {j}]'
        if kind == 'if':
            return f'(if {i} < {j} then {self.value(li, lj, depth - 1)} else {self.scalar()})'
        if kind == 'sum':
            k = self.var()
            return f'(sum {k} : Range 2. [{i} == ({j} + {k}) mod {m}] * phase({k} * {j}, 2))'
        if kind == 'mul':
            return f'{self.value(li, lj, depth - 1)} * {self.value(li, lj, depth - 1)}'
        if kind == 'add':
            return f'({self.value(li, lj, depth - 1)} + {self.value(li, lj, depth - 1)})'
        return f'exp(2 * pi * im * {self.index(li, lj, 1)} / {m})'
