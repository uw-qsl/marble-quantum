"""The surface AST as Python: the round trip's other half, and how an exact value is shown.

Each MARBLE form has its Python spelling (tutorials/README.md, "The Python interface at a glance"): `sum k : t . e`
is `sum(e for k in t)`, a bracket `[c]` is `(c)`, `A'` is `marble.conjugate_transpose(A)`, a comprehension
`marble.Matrix([[e for j in u] for i in t])`, `bit(x, k)` is `(x >> k) & 1` and `parity(x)` is `x.bit_count() % 2`; a
library is a `class name(marble.Library)`. Parentheses follow Python's precedence. A construct with no Python form
is refused with the reason (NoPythonForm): a subset type as a matrix axis (a filter there is refused), a table whose
length is no literal or differs from its entries, a Unit variable the body reads. Programs are printer_programs.py's.
"""
from __future__ import annotations

from fractions import Fraction

from marble_quantum.syntax import ast as A
from marble_quantum.syntax.printer import decimal_places, dec_text
from marble_quantum.syntax.text_parts import render_text, separated
from marble_quantum.syntax.traversal import call, iterative

IF, OR, AND, NOT, CMP, BOR, BXOR, BAND, SHIFT, ARITH, TERM, UNARY, POWER, ATOM = range(1, 15)
_BINARY = {'+': (ARITH, '+'), '-': (ARITH, '-'), '*': (TERM, '*'), '/': (TERM, '/'), 'div': (TERM, '//'),
           'mod': (TERM, '%'), '@': (TERM, '@'), 'xor': (BXOR, '^'), '&': (BAND, '&'), '>>': (SHIFT, '>>'),
           '<<': (SHIFT, '<<')}
_FUNCTIONS = {'sqrt': 'marble.sqrt', 'exp': 'marble.exp', 'log': 'marble.log', 'conj': 'marble.conjugate',
              'transpose': 'marble.transpose', 'phase': 'marble.root_of_unity'}


class NoPythonForm(ValueError):
    """A construct of MARBLE's text that has no Python form."""


class _Printer:
    def __init__(self, inside: bool = True, library: A.Library | None = None):
        self.inside = inside        # inside a program `im` is `1j`; outside, `marble.i`
        self.library = library      # in a library class: its type parameters and definitions are `self.X`
        self.own = frozenset(d.name for d in library.decls) if library is not None else frozenset()
        self.used = set()           # the modules the text reads

    def name(self, n: str) -> str:
        return f'self.{n}' if n in self.own else n

    @iterative
    def wrap(self, e, least: int):
        parts, level = yield call(self.expr, e)
        return ('(', parts, ')') if level < least else parts

    @iterative
    def expr(self, e):
        match e:
            case A.Name(name=n):  # a library's definition is a method, called (`self.W()`, `q.W()`)
                return (f'self.{n}()' if n in self.own else f'{n}()' if '.' in n else n), ATOM
            case A.Num(value=v):
                return str(v), ATOM
            case A.Dec():
                return _decimal(e, self), ATOM
            case A.ImLit():
                return ('1j' if self.inside else 'marble.i'), ATOM
            case A.PiLit():
                return 'marble.pi', ATOM
            case A.BinOp(op='/', left=A.Num(value=a), right=A.Num(value=b)) if not self.inside:
                return f'Fraction({a}, {b})', ATOM  # outside a program, a / b of ints is a float to Python
            case A.BinOp(op='^', left=left, right=right):
                return ((yield call(self.wrap, left, POWER + 1)), ' ** ', (yield call(self.wrap, right, UNARY))), POWER
            case A.BinOp(op=op, left=left, right=right):
                level, text = _BINARY[op]
                return ((yield call(self.wrap, left, level)), f' {text} ',
                        (yield call(self.wrap, right, level + 1))), level
            case A.Kron(factors=factors):
                acc = yield call(self.wrap, factors[0], 0)
                for f in factors[1:]:
                    acc = ('marble.kron(', acc, ', ', (yield call(self.wrap, f, 0)), ')')
                return acc, ATOM
            case A.Neg(operand=operand):
                return ('-', (yield call(self.wrap, operand, UNARY))), UNARY
            case A.Compare(op=op, left=left, right=right):
                return ((yield call(self.wrap, left, CMP + 1)), f' {op} ', (yield call(self.wrap, right, CMP + 1))), CMP
            case A.Not(operand=operand):
                return ('not ', (yield call(self.wrap, operand, NOT))), NOT
            case A.And(left=left, right=right):
                return ((yield call(self.wrap, left, AND)), ' and ', (yield call(self.wrap, right, AND + 1))), AND
            case A.Or(left=left, right=right):
                return ((yield call(self.wrap, left, OR)), ' or ', (yield call(self.wrap, right, OR + 1))), OR
            case A.If(cond=cond, then=then, else_=else_):
                return ((yield call(self.wrap, then, IF + 1)), ' if ', (yield call(self.wrap, cond, IF + 1)), ' else ',
                        (yield call(self.wrap, else_, IF))), IF
            case A.Call(name=n, args=args):
                head = f'self.{n}' if n in self.own else n
                return (head, '(', (yield call(self.items, args)), ')'), ATOM
            case A.Builtin(fn='bit', args=(x, k)):
                return ('(', (yield call(self.wrap, x, SHIFT)), ' >> ', (yield call(self.wrap, k, SHIFT + 1)),
                        ') & 1'), BAND
            case A.Builtin(fn='parity', args=(x,)):
                inner = yield call(self.wrap, x, ATOM)
                if isinstance(x, (A.Num, A.Dec)):
                    inner = ('(', inner, ')')
                return (inner, '.bit_count() % 2'), TERM
            case A.Builtin(fn=fn, args=args):
                return (_FUNCTIONS[fn], '(', (yield call(self.items, args)), ')'), ATOM
            case A.Lookup(table=t, args=args):
                parts = [self.name(t)]
                for a in args:
                    parts += ['[', (yield call(self.wrap, a, 0)), ']']
                return tuple(parts), ATOM
            case A.Tuple(items=items):
                return ('(', (yield call(self.items, items)), ')'), ATOM
            case A.Proj(operand=operand, index=index):
                return ((yield call(self.wrap, operand, ATOM)), f'[{index - 1}]'), ATOM
            case A.Adjoint(operand=operand):
                return ('marble.conjugate_transpose(', (yield call(self.wrap, operand, 0)), ')'), ATOM
            case A.Bracket(cond=cond):
                return ('(', (yield call(self.wrap, cond, 0)), ')'), ATOM
            case A.Comprehension():
                return (yield call(self.comprehension, e)), ATOM
            case A.SumE(binders=bs, body=body) | A.ProdE(binders=bs, body=body):
                head = 'sum(' if isinstance(e, A.SumE) else 'math.prod('
                if isinstance(e, A.ProdE):
                    self.used.add('math')
                return (head, (yield call(self.wrap, body, IF)), (yield call(self.clauses, bs)), ')'), ATOM
            case A.DSumE(binder=b, body=body):
                return ('marble.block_diag(', (yield call(self.wrap, body, IF)), (yield call(self.clauses, (b,))),
                        ')'), ATOM
        raise NoPythonForm(f'{type(e).__name__} has no Python form')

    @iterative
    def items(self, items):
        out = []
        for x in items:
            out.append((yield call(self.wrap, x, 0)))
        return separated(', ', out)

    @iterative
    def clauses(self, binders):
        out = []
        for b in binders:
            out += [' for ', b.name, ' in ', (yield call(self.index_set, b.type))]
        return tuple(out)

    @iterative
    def index_set(self, t):
        match t:
            case A.TRange(size=s):
                return 'range(', (yield call(self.wrap, s, 0)), ')'
            case A.TQubits(size=s):
                return 'range(2 ** ', (yield call(self.wrap, s, UNARY)), ')'
            case A.TName(name=n):
                if self.library is not None and n in self.library.params:
                    return f'self.{n}'
                return n
            case A.TProduct(components=cs):
                self.used.add('itertools')
                out = []
                for c in cs:
                    out.append((yield call(self.index_set, c)))
                return 'itertools.product(', separated(', ', out), ')'
            case A.TSubset():
                raise NoPythonForm('a subset type has no Python form here (a filtered list is refused as a matrix '
                                   'axis, and a filter in a sum is written with a bracket)')
            case A.TUnit():
                raise NoPythonForm('Unit has no Python form as an index set')
        raise NoPythonForm(f'{type(t).__name__} has no Python form')

    @iterative
    def comprehension(self, e: A.Comprehension):
        body, row, col = e.body, e.row, e.col
        inner = yield call(self.wrap, body, IF)
        for b in (row, col):
            if isinstance(b.type, A.TUnit) and b.name != A.ROW_ALONE:
                raise NoPythonForm(f'the body reads the Unit variable `{b.name}`, which a Python vector does not name')
        if isinstance(col.type, A.TUnit):
            rows = ('[', inner, ' for ', row.name, ' in ', (yield call(self.index_set, row.type)), ']')
        elif isinstance(row.type, A.TUnit):
            rows = ('[[', inner, ' for ', col.name, ' in ', (yield call(self.index_set, col.type)), ']]')
        else:
            rows = ('[[', inner, ' for ', col.name, ' in ', (yield call(self.index_set, col.type)), '] for ', row.name,
                    ' in ', (yield call(self.index_set, row.type)), ']')
        return 'marble.Matrix(', rows, ')'


def _decimal(d: A.Dec, printer) -> str:
    if d.text and not d.text.isdigit():
        return d.text
    value = Fraction(d.value)
    if value.denominator == 1 or (d.text and d.text.isdigit()):
        printer.used.add('Fraction')
        return f'Fraction({value.numerator})'
    if decimal_places(value) is not None:
        return dec_text(d)
    printer.used.add('Fraction')
    return f'Fraction({value.numerator}, {value.denominator})'


def number_text(node) -> str:
    """An exact value's expression as Python writes it outside a program (`marble.sqrt(2) / 3`). Its text is a tree,
    counted on the graph first: past the text budget it names its size instead of being written."""
    from marble_quantum._native.math import Budget
    from marble_quantum.python.value_entry import written_size
    tree = written_size(node, payload=True)
    limit = Budget().text_size
    if tree > limit:
        return (f'<an exact value needing at least {tree} text nodes, past the text_size limit ({limit})>')
    printer = _Printer(inside=False)
    try:
        return render_text(printer.wrap(node, 0))
    except NoPythonForm:
        return '<an exact value whose text is unavailable>'


def expression_text(node) -> str:
    return render_text(_Printer().wrap(node, 0))
