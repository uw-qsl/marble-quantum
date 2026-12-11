"""The decider's answers on the corpus: every question the decider is asked about the
programs of tests/programs, as `tests/ledger/decider.tsv` records them. A refactor of the decider keeps each answer it
decided (nonneg, neg, or mixed with its witness); an unknown may become decided.

The questions, for each program that checks: the sign of the canonical form of each index subformula of its formulas
(comprehension bodies, scale factors, table entries) that reads no variable bound inside it, with the program's
variables in scope, which bounds them by their extents (the question names the scope); and the sign of each size less
1. Run as a script to write the ledger: `.venv/bin/python -I tests/decider_ledger.py`."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / 'tests' / 'ledger' / 'decider.tsv'
# The ledger's first line, prose for whoever finds the file: `recorded` skips it, the writer below writes it.
COMMENT = ("# Do not delete: the decider's answer to each question of the programs of tests/programs. Read by "
           'tests/test_decider_ledger.py; rewritten by tests/decider_ledger.py, which keeps this line.')


def recorded() -> list[str]:
    """The ledger's rows, `program <tab> question <tab> answer`, its comment left out."""
    return [line for line in LEDGER.read_text().splitlines() if not line.startswith('#')]
PROGRAMS = ROOT / 'tests' / 'programs'

import marble_quantum as marble  # noqa: E402
from marble_quantum._native import math  # noqa: E402
from marble_quantum.diagnostics import MarbleError  # noqa: E402
from marble_quantum.syntax import core as C  # noqa: E402
from marble_quantum.syntax import core_mlir, formula_shapes, formula_text  # noqa: E402
from marble_quantum.types.sizes import size_text  # noqa: E402


def open_levels(f, memo: dict) -> int:
    """The outermost binder level a formula reads outside itself: 0 when it reads none."""
    hit = memo.get(f.id)
    if hit is None:
        inner = max((open_levels(a, memo) for a in [*f.args, *f.shape]), default=0)
        hit = memo[f.id] = f.bound if f.op == 'variable' else (max(inner - 1, 0) if f.op in ('sum', 'prod') else inner)
    return hit


def answer(sign) -> str:
    if isinstance(sign, math.Error):
        return f'refused: {sign.message}'
    kind = str(sign.kind).rsplit('.', 1)[-1]
    witness = ','.join(f'{k}={v}' for k, v in sorted(sign.witness.items())) if sign.witness else ''
    return f'{kind} {witness}'.strip()


class Program:
    """One checked program's Context, its arena of formulas, and its questions."""

    def __init__(self, prog):
        self.prog = prog
        self.ctx = math.Context(math.Domain(core_mlir.domain_text(prog)))
        self.arena = math.Formulas()
        self.asked: dict[str, str] = {}
        for name in prog.constants:
            math.declare_const(self.ctx, name)
        for t in prog.tables:
            shape = [self.size(s) for s in formula_shapes.extents(t.index_type)]
            if t.kind == 'Index':  # marble_math holds an index table's entries, a scalar table's not
                math.declare_table(self.ctx, t.name, 'index', shape,
                                   [math.canonical(self.ctx, self.read(e, {})) for e in t.entries])
            else:
                math.declare_table(self.ctx, t.name, 'scalar', shape)

    def read(self, e: C.Core, types: dict):
        f = math.parse_formula(self.arena, formula_text.text(e, types))
        assert isinstance(f, math.Formula), f
        return f

    def size(self, s):
        return self.ctx.parse(size_text(s), 'index')

    def ask(self, p, scope: dict | None = None) -> None:
        """p's sign under the scope, once for each question and scope (keyed by p alone, a question asked
        under two scopes was recorded under the first)."""
        if not isinstance(p, math.Poly):
            return
        extents = '; '.join(f'${name} < {", ".join(map(str, sizes))}' for name, sizes in sorted((scope or {}).items()))
        question = f'{p} for {extents}' if extents else str(p)
        if question not in self.asked:
            self.asked[question] = answer(math.sign(p, scope))

    def formula(self, e: C.Core, types: dict) -> None:
        f = self.read(e, types)
        scope = {name: [self.size(s) for s in formula_shapes.extents(t)] for name, t in types.items()
                 if formula_shapes.extents(t)}  # a variable of no axes, Unit's, has nothing to read
        memo: dict = {}
        seen: set = set()
        stack = [f]
        while stack:
            g = stack.pop()
            if g.id in seen:
                continue
            seen.add(g.id)
            stack.extend([*g.args, *g.shape])
            if g.sort == 'index' and g.args and open_levels(g, memo) == 0:
                self.ask(math.canonical(self.ctx, g, scope), scope)

    def term(self, m: C.Core, types: dict, done: set) -> None:
        if id(m) in done:
            return
        done.add(id(m))
        if isinstance(m, C.Comp):
            for t in (m.row_type, m.col_type):
                for s in formula_shapes.extents(t):
                    self.ask(self.size(s) - 1)
            self.formula(m.body, {**types, m.row: m.row_type, m.col: m.col_type})
            return
        if isinstance(m, C.Scale):
            self.formula(m.scalar, types)
        if isinstance(m, (C.MSum, C.DSum)):
            for s in formula_shapes.extents(m.rtype):
                self.ask(self.size(s) - 1)
            return self.term(m.body, {**types, m.var: m.rtype}, done)
        for c in C.children(m):
            if isinstance(c, C.MATRIX_NODES):
                self.term(c, types, done)

    def questions(self) -> dict[str, str]:
        for t in self.prog.tables:
            for e in t.entries:
                self.formula(e, {})
        self.term(self.prog.result, {}, set())
        return self.asked


# Why each question the decider leaves unknown is unknown, by program and question:
# every unknown carries one, so that a new one, even in a program with another, is looked at.
UNKNOWN_BECAUSE = {
    ('corpus/L30.mb',  # on n >= 1, 3^(n - 1) is the power, not the atom pow(3, n - 1)
     '-3^n * div(div($j, 3^(n - 1)) - 3 * div(div($j, 3^(n - 1)), 3) + 1, 3) + $j + 3^(n - 1) for $i < 3^n; $j < 3^n'):
        "digit arithmetic: a split on an atom's value",
    ('corpus/L34.mb',
     '-N * div(iprod[m]($1 + $j), N) + iprod[m]($1 + $j) for $i < N; $j < N'):
        "the iprod dividend: the floors' bound of a product over a parameter's range",  # N >= 1
    ('corpus/W09.mb',
     '-M * div($j + 1, M) + $j + 1 for $i < N; $j < N'):
        'divisor may be 0',
    ('revision4/E05_d3q27_quadratic_shape.mb',
     ('lookup[vel]($a.1) * lookup[vel]($b.1) * lookup[vel]($b.4) + lookup[vel]($a.2) * lookup[vel]($b.2'
      ') * lookup[vel]($b.5) + lookup[vel]($a.3) * lookup[vel]($b.3) * lookup[vel]($b.6) for $a < 3, 3,'
      ' 3; $b < 3, 3, 3, 3, 3, 3')):
        'a witness past the search: 9 variables, 5^9 points',
}


def labelled(name: str, question: str, said: str) -> str:
    """An unknown answer with why, where UNKNOWN_BECAUSE says."""
    if said != 'unknown':
        return said
    why = UNKNOWN_BECAUSE.get((name, question))
    return f'unknown ({why})' if why else said


def ledger() -> list[str]:
    """`program <tab> question <tab> answer` for each question, in order."""
    lines = []
    for path in sorted(PROGRAMS.rglob('*.mb')):
        try:
            prog = marble.check_file(path)
        except MarbleError:
            continue
        name = str(path.relative_to(PROGRAMS))
        for question, said in sorted(Program(prog).questions().items()):
            lines.append(f'{name}\t{question}\t{labelled(name, question, said)}')
    return lines


if __name__ == '__main__':
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(''.join(line + '\n' for line in [COMMENT, *ledger()]))
    sys.exit(0)
