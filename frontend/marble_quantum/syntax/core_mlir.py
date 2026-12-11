"""The typed core term as the marble dialect's text, which marble-opt parses and verifies.

A program is one `marble.program` holding its domain (the parameters' minima), its consts and tables, and its result
term as operations: comprehensions, add, matmul and kron, sum and dsum (a binder and a region), scale, adjoint and
transpose. Formulas are attributes in formula text (marble.syntax.formula_text), as marble_math prints it after reading
it: chains of + and * flattened, negated literals folded, bound variables named by level; so the compiler prints a
formula as it was printed here, and the text reads back as it is. A shape is a list of sizes.

The text is as large as the program, except for formulas: a formula's text is a tree, since the text does not show
sharing inside one formula, and a formula past the text budget is refused. Equal subterms are one operation, built
once, in the outermost region whose binders they read: the operations are pure, so a term that does not read a sum's
variable is computed outside the sum, and a value used in two regions is still one value. add, matmul and kron are
flattened through an operand of the same operation used once; one used twice stays a value, since merging it into its
users would copy it. MLIR prints a formula used twice once, under an alias. The dialect has no Bool: a Bool prints as
a bracket; the conversion from Index to Value is invisible; M - M', -M, s * M and conj(M) are already add, scale,
transpose and adjoint in the core.

Every operation carries the location of its source construct, `loc("file.mb":line:col)`, which the
compiler keeps. An operation from an expanded definition carries the location in the definition's body and the
chain of its uses: `loc(callsite("lib.mb":2:13 at "file.mb":6:1))`, the outermost use last, as MLIR writes a call. A
chain of several uses shares its tail under an alias (`#loc1`), once for all the operations under the same uses. An
operation built from a node with no span of its own takes the location of the node it is built for.
"""
from __future__ import annotations

from marble_quantum._native import math
from marble_quantum.cycle_collection import without_cycle_collection
from marble_quantum.diagnostics import MarbleError, Span, placed
from marble_quantum.syntax import core as C
from marble_quantum.syntax import tree
from marble_quantum.syntax.core_mlir_ops import FLAT, Locations, Op, Region, matrix_type, position, shape, string
from marble_quantum.syntax.formula_size import formula
from marble_quantum.syntax.traversal import Stack, call, iterative, visit_all
from marble_quantum.types.program import CheckedProgram


class _Builder:
    def __init__(self, budget=None):
        self.budget = budget
        self.stack = [Region(None, {})]
        self.arena = math.Formulas()
        self.first_equal_node = tree.share_equal_nodes(C.Core)
        self.locs = Locations()
        self.uses = None  # the uses of the definitions the term being built is inside of, outermost first
        self.here = ''  # the location of the term being built, for a term built under it with no span of its own

    def depth(self, m: C.Core) -> int:
        """The region a term is built in: that of the innermost binder it reads, else the program's."""
        free = C.free_vars(m)
        if not free:
            return 0
        for d in range(len(self.stack) - 1, 0, -1):
            if self.stack[d].var in free:
                return d
        return 0

    @iterative
    def value(self, m: C.Core) -> Op:
        outer = self.uses
        self.uses = self.locs.extend(outer, (f.use for f in m.frames))
        try:
            return (yield call(self.operation, m))
        finally:
            self.uses = outer

    @iterative
    def operation(self, m: C.Core) -> Op:
        if isinstance(m, C.Kron) and len(m.factors) == 1:  # a kron of one factor is the factor
            return (yield call(self.value, m.factors[0]))
        written = m  # where it is written is this occurrence's: the shared node keeps its first occurrence's span
        m = self.first_equal_node(m)
        d = self.depth(m)
        region = self.stack[d]
        op = region.values.get(id(m))
        if op is None:
            outer = self.stack
            self.stack = outer if d + 1 == len(outer) else outer[:d + 1]  # built where it reads, whichever region asked for it
            try:
                op = yield call(self.make, m, self.locs.of(written.span, self.uses) or self.here)
            finally:
                self.stack = outer
            # Terms that differ only where the text does not show (nested and flat binder types, which print alike)
            # are one operation, as the reader takes them, so the text reads back as itself.
            key = op.text_key()
            same = region.printed.get(key)
            if same is None:
                region.ops.append(op)
                if key is not None:
                    region.printed[key] = op
            else:
                for o in op.operands:
                    o.uses -= 1
                op = same
            region.values[id(m)] = op
        return op

    def formula(self, e: C.Core, additional_bindings: dict | None = None) -> str:
        """The quoted formula text for an MLIR attribute, e.g. '"$i + 1"' for i + 1."""
        region_types = self.stack[-1].types
        variable_types = region_types | additional_bindings if additional_bindings else region_types
        return formula(self.arena, e, variable_types, self.budget)

    @iterative
    def make(self, m: C.Core, loc: str) -> Op:
        outer, self.here = self.here, loc
        try:
            op = yield call(self.build, m)
        finally:
            self.here = outer
        op.loc = loc
        return op

    def apart(self, m):
        """The binder m (a family, or a comprehension's row and column), each variable it binds renamed where an
        enclosing region binds it: no binder rebinds an enclosing one's name, the dialect's verifier's rule. The new
        name occurs nowhere in m, so nothing in it is captured."""
        in_scope = self.stack[-1].types
        for var, _ in C.bound_vars(m):
            if var in in_scope:
                names = set(in_scope) | {n.name for n in C.walk(m) if isinstance(n, C.Var)} | {
                    v for n in C.walk(m) for v, _ in C.bound_vars(n)}
                k = 1
                while f'{var}_{k}' in names:
                    k += 1
                m = C.rename_binder(m, var, f'{var}_{k}')
        return m

    @iterative
    def build(self, m: C.Core) -> Op:
        match m:
            case C.Comp():
                m = self.apart(m)
                body = self.formula(m.body, {m.row: m.row_type, m.col: m.col_type})
                return Op('comp', m.ty, head=f'{string(m.row)}, {string(m.col)} (#marble.scalar<{body}>)')
            case C.MAdd(left, right) | C.MatMul(left, right):
                kind = 'add' if isinstance(m, C.MAdd) else 'matmul'
                return Op(kind, m.ty, [(yield call(self.value, left)), (yield call(self.value, right))])
            case C.Kron(factors):
                return Op('kron', m.ty, (yield from visit_all(self.value, factors)))
            case C.MSum() | C.DSum():
                m = self.apart(m)
                region = Region(m.var, self.stack[-1].types | {m.var: m.rtype})
                self.stack.append(region)
                region.result = yield call(self.value, m.body)
                region.result.uses += 1  # the region's yield
                self.stack.pop()
                kind = 'sum' if isinstance(m, C.MSum) else 'dsum'
                return Op(kind, m.ty, head=f'{string(m.var)} : !marble.shape<{shape(m.rtype)}>', region=region)
            case C.Scale(scalar, matrix):
                return Op('scale', m.ty, [(yield call(self.value, matrix))], head=f'(#marble.scalar<{self.formula(scalar)}>)')
            case C.Adjoint(operand) | C.Transpose(operand):
                kind = 'adjoint' if isinstance(m, C.Adjoint) else 'transpose'
                return Op(kind, m.ty, [(yield call(self.value, operand))])
            case _:
                raise TypeError(f'not a matrix term: {type(m).__name__}')


class _Printer:
    def __init__(self):
        self.lines: list[str] = []
        self.count = 0
        self.aliases: dict[str, str] = {}  # each matrix type's text: its alias, defined once at the top

    def type(self, ty: C.MatT) -> str:
        text = matrix_type(ty)
        return self.aliases.setdefault(text, f'!m{len(self.aliases) or ""}')

    def operands(self, op: Op) -> list[Op]:
        """op's operands, an operand of the same flattened operation used once replaced by its own."""
        out = []
        pending = Stack(reversed(op.operands))
        while pending:
            operand = pending.pop()
            if operand.inlined:
                pending.visit(operand.operands)
            else:
                out.append(operand)
        return out

    @iterative
    def region(self, region: Region, indent: int) -> None:
        pad = '  ' * indent
        for op in region.ops:
            if op.inlined:
                continue
            op.name = f'%{self.count}'
            self.count += 1
            ty = self.type(op.ty)
            at = f' {op.loc}' if op.loc else ''
            if op.region is not None:
                self.lines.append(f'{pad}{op.name} = marble.{op.kind} {op.head} {{')
                yield call(self.region, op.region, indent + 1)
                result = op.region.result
                self.lines.append(f'{pad}  marble.yield {result.name} : {self.type(result.ty)}{at_of(result)}')
                self.lines.append(f'{pad}}} : {ty}{at}')
                continue
            parts = self.operands(op)
            names = ', '.join(o.name for o in parts)
            match op.kind:
                case 'comp':
                    self.lines.append(f'{pad}{op.name} = marble.comp {op.head} : {ty}{at}')
                case _ if op.kind in FLAT:
                    types = ', '.join(self.type(o.ty) for o in parts)
                    self.lines.append(f'{pad}{op.name} = marble.{op.kind} {names} : ({types}) -> {ty}{at}')
                case 'scale':
                    self.lines.append(f'{pad}{op.name} = marble.scale {op.head} {names} : {ty}{at}')
                case 'adjoint' | 'transpose':
                    self.lines.append(f'{pad}{op.name} = marble.{op.kind} {names} : {self.type(parts[0].ty)} -> {ty}{at}')
                case _:
                    raise TypeError(f'unknown matrix operation: {op.kind}')


def at_of(op: Op) -> str:
    """The trailing location of an operation's line: a binder's yield and the program's return take their value's."""
    return f' {op.loc}' if op.loc else ''


@iterative
def _flatten(region: Region) -> None:
    """Marks each operand of a flattened operation of the same kind that has no other use as merged into it."""
    for op in region.ops:
        if op.region is not None:
            yield call(_flatten, op.region)
        if op.kind in FLAT:
            for o in op.operands:
                if o.kind == op.kind and o.uses == 1:
                    o.inlined = True


def domain_text(prog: CheckedProgram) -> str:
    """Every parameter with its least value, as marble_math's Domain reads them ("N >= 1, n >= 0"), so the compiler
    knows the program's parameters, then each constraint the minima do not imply as the source wrote it ("0 - m + n >=
    0"): the decider reads the box of the minima, which contains the domain, and a target, a witness or an existential
    verdict the domain itself, whose constraints the core's canonical sizes can weaken (2 * 2^(n - m) is 2^(n - m + 1)).
    """
    domain = prog.domain()
    minima = [f'{p} >= {domain.minima.get(p, 0)}' for p in sorted(prog.parameters)]
    return ', '.join(minima + [c.text() for c in domain.irregular])


def program_attributes(prog: CheckedProgram, given: bool, eager_division: bool) -> str:
    """The given sizes for obligations and whether the source evaluates both operands of division."""
    attributes = []
    if given and prog.given:
        exact = ', '.join(f'{p} >= {g.value}, {g.value} - {p} >= 0' for p, g in sorted(prog.given.items()))
        attributes.append(f'given = {string(exact)}')
    if eager_division:
        attributes.append('marble.eager_division')
    return ' attributes {' + ', '.join(attributes) + '}' if attributes else ''


@without_cycle_collection
def program(prog: CheckedProgram, given: bool = True, budget=None, *, eager_division: bool = False,
            top: Span | None = None) -> str:
    """The checked program as marble dialect text: one module holding one marble.program. Without `given`, no
    attribute of the sizes it gives: a normal form is at its target, where the obligations have been read. `top` is
    where the program as a whole is written, the location of a diagnostic about all of it (no circuit at a size):
    its file's first line by default (a .mb file is one program), a Python program's own `def`."""
    try:
        return _program(prog, given, budget, eager_division, top)
    except MarbleError as err:
        raise placed(err, [prog.result, *(e for t in prog.tables for e in t.entries)], C.children) from None


def _program(prog: CheckedProgram, given: bool, budget, eager_division: bool, top: Span | None) -> str:
    builder = _Builder(budget)
    span = prog.result.span
    if top is None and span is not None:
        top = Span(span.file, 1, 1, 1, 1, 0, 0)
    top_loc = f'loc({position(top)})' if top is not None else ''
    builder.here = top_loc
    result = builder.value(prog.result)
    result.uses += 1  # marble.return
    top = builder.stack[0]
    _flatten(top)
    p = _Printer()

    def declared(at) -> str:
        loc = builder.locs.of(at, None)
        return f' {loc}' if loc else (f' {top_loc}' if top_loc else '')
    for name in prog.constants:
        p.lines.append(f'    marble.const @{name}{declared(prog.constant_spans.get(name))}')
    for t in prog.tables:
        sort = 'index' if t.kind == 'Index' else 'scalar'
        entries = ', '.join(formula(builder.arena, e, budget=budget) for e in t.entries)
        p.lines.append(f'    marble.table @{t.name} : {sort} {shape(t.index_type)} = [{entries}]{declared(t.span)}')
    p.region(top, 2)
    p.lines.append(f'    marble.return {result.name} : {p.type(result.ty)}{at_of(result)}')
    body = '\n'.join(p.lines)
    aliases = ''.join(f'{name} = {text}\n' for text, name in p.aliases.items())
    aliases += ''.join(f'{line}\n' for line in builder.locs.lines)
    end = f' {top_loc}' if top_loc else ''
    return (f'{aliases}module {{\n  marble.program {string(domain_text(prog))}{program_attributes(prog, given, eager_division)} {{\n{body}\n  }}{end}\n}}{end}\n')
