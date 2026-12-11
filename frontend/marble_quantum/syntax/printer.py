"""The pretty-printer: surface AST to MARBLE source text that re-parses to the same AST (a number with no finite
decimal spelling, which only the Python interface makes, re-parses to the quotient of its two integers).

Parentheses are added only where the precedence table needs them. Two rules go beyond the table:
a Kronecker product is always parenthesized inside another level-4 operation (so a chain never mixes `@` and `kron`,
and a nested product stays nested), and a projection's operand is parenthesized unless it ends with a name, `)` or `]`.
Declarations are printed one per line, so every declaration ends at the end of its line.
"""
from __future__ import annotations

import os
from fractions import Fraction

from marble_quantum.diagnostics import refusal
from marble_quantum.limits import DECIMAL_WORK_BYTES_PER_DIGIT
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.text_parts import render_text, separated
from marble_quantum.syntax.traversal import call, iterative, visit_all

# Tightest first, following grammar.lark. Postfix and primary expressions occupy the first level.
_BINDING_ORDER = (
    (), ('^',), (A.Neg,), ('*', '/', 'div', 'mod', '@', A.Kron), ('+', '-'), ('<<', '>>'), ('&',), ('xor',),
    (A.Compare,), (A.Not,), (A.And,), (A.Or,), (A.If, A.SumE, A.ProdE, A.DSumE),
)
_PRECEDENCE = {form: level for level, group in enumerate(_BINDING_ORDER, start=1) for form in group}
_ATOM = 1
PROJ_OK = (A.Name, A.Proj, A.Lookup, A.Call, A.Builtin, A.Tuple, A.Bracket, A.Comprehension, A.ImLit, A.PiLit)


def level(e: A.Expr) -> int:
    """An operator's precedence; every primary and postfix expression binds as an atom."""
    if _is_quotient(e):
        return _PRECEDENCE['/']
    return _PRECEDENCE[e.op] if isinstance(e, A.BinOp) else _PRECEDENCE.get(type(e), _ATOM)


def _is_quotient(e: A.Expr) -> bool:
    """A number with no finite decimal spelling, such as the third a Python program writes as Fraction(1, 3): no
    program text parses to one, and it is printed as the quotient of its two integers, `1 / 3`."""
    return isinstance(e, A.Dec) and not e.text and decimal_places(Fraction(e.value)) is None


@iterative
def _wrap(e: A.Expr, max_level: int, force: bool = False):
    s = yield call(_expr, e)
    return ('(', s, ')') if force or level(e) > max_level else s


def operand_at_any_precedence(e: A.Expr) -> str:
    """An operand grouped even for the tightest position, such as the base of a power."""
    return render_text(_wrap(e, _ATOM))


def _moddiv_chain(e: A.Expr) -> bool:
    """A level-4 chain, printed without parentheses, that contains `mod` or `div` (it needs parentheses as an
    operand of `+` or `-`)."""
    while isinstance(e, A.BinOp) and _PRECEDENCE[e.op] == _PRECEDENCE[A.Kron]:
        if e.op in ('mod', 'div'):
            return True
        e = e.left
    return False


def exact_decimal(text: str, node=None, budget=None) -> Fraction:
    """Read a decimal literal or the two integers of a rational literal within number_bits."""
    from marble_quantum.python.values import decimal_rational
    numerator, slash, denominator = text.partition('/')
    value = decimal_rational(numerator, budget, node)
    if slash:
        divisor = decimal_rational(denominator, budget, node)
        if value is None or divisor is None or value.denominator != 1 or divisor.denominator != 1:
            raise ValueError(f'not a rational literal: {text!r}')
        value = value / divisor
    if value is None:
        raise ValueError(f'not a finite decimal literal: {text!r}')
    return value


def decimal_places(f: Fraction) -> int | None:
    """The number of digits after the point of f's finite decimal expansion: max(a, b) for a denominator 2^a 5^b;
    None when the denominator has another prime factor. There is no cap: every such rational is spelled in full."""
    den = f.denominator
    twos = (den & -den).bit_length() - 1
    fives, rest = _valuation(den >> twos, 5)
    return max(twos, fives) if rest == 1 else None


def _valuation(n: int, p: int) -> tuple[int, int]:
    """(k, n / p^k) for the largest p^k dividing n, by the squares p^(2^i): a few big divisions, where one division by
    p at a time is quadratic in n's size."""
    squares = [p]
    while n % squares[-1] == 0:
        squares.append(squares[-1] * squares[-1])
    k = 0
    for i in reversed(range(len(squares) - 1)):
        if n % squares[i] == 0:
            n //= squares[i]
            k += 1 << i
    return k, n


def _memory_bytes() -> int | None:
    try:
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    except (ValueError, OSError, AttributeError):
        return None


def dec_text(d: A.Dec) -> str:
    """A decimal literal in its shortest exact spelling, however many digits it takes."""
    if d.text:
        return d.text
    v = Fraction(d.value)
    k = decimal_places(v)
    if k is None:
        raise ValueError(f'{d.value} has no finite decimal spelling')
    size = k + abs(v.numerator).bit_length() * 0.302 + 2               # digits of the result, about
    memory = _memory_bytes()
    if memory is not None and DECIMAL_WORK_BYTES_PER_DIGIT * size > memory:
        raise OverflowError(f'a decimal of about {size:.3g} digits would not fit in memory ({memory} bytes): this is '
                            f'a bug, since no program should produce such a number')
    scaled = abs(v.numerator) * (10 ** k // v.denominator)              # exact: the denominator divides 10^k
    digits = str(scaled).rjust(k + 1, '0')
    s = digits[:len(digits) - k] + '.' + (digits[len(digits) - k:] or '0')
    return ('-' if v < 0 else '') + s


def expr(e: A.Expr) -> str:
    return render_text(_expr(e))


@iterative
def _expr(e: A.Expr):
    match e:
        case A.Name():
            return e.name
        case A.Num():
            if e.value < 0:
                raise ValueError('integer literals are nonnegative; negation is a separate node')
            return str(e.value)
        case A.Dec():
            if _is_quotient(e):
                value = Fraction(e.value)
                return f'{value.numerator} / {value.denominator}'
            return dec_text(e)
        case A.ImLit():
            return 'im'
        case A.PiLit():
            return 'pi'
        case A.BinOp(op=op, left=left, right=right):
            if op == '^':
                return (yield call(_wrap, left, _ATOM)), '^', (yield call(_wrap, right, _PRECEDENCE[A.Neg]))
            lv = _PRECEDENCE[op]
            additive = op in ('+', '-')
            left = yield call(_wrap, left, lv, force=isinstance(left, A.Kron) or (additive and _moddiv_chain(left)))
            right = yield call(_wrap, right, lv - 1, force=additive and _moddiv_chain(right))
            return left, f' {op} ', right
        case A.Kron(factors=factors):
            return separated(' kron ', (yield from visit_all(_wrap, factors, _PRECEDENCE[A.Kron] - 1)))
        case A.Neg(operand=operand):
            return '-', (yield call(_wrap, operand, _PRECEDENCE[A.Neg]))
        case A.Compare(left=left, op=op, right=right):
            return (yield call(_wrap, left, _PRECEDENCE[A.Compare] - 1)), f' {op} ', (yield call(_wrap, right, _PRECEDENCE[A.Compare] - 1))
        case A.Not(operand=operand):
            return 'not ', (yield call(_wrap, operand, _PRECEDENCE[A.Not]))
        case A.And(left=left, right=right):
            return (yield call(_wrap, left, _PRECEDENCE[A.And])), ' and ', (yield call(_wrap, right, _PRECEDENCE[A.And] - 1))
        case A.Or(left=left, right=right):
            return (yield call(_wrap, left, _PRECEDENCE[A.Or])), ' or ', (yield call(_wrap, right, _PRECEDENCE[A.Or] - 1))
        case A.If(cond=cond, then=then, else_=else_):
            return 'if ', (yield call(_expr, cond)), ' then ', (yield call(_expr, then)), ' else ', (yield call(_expr, else_))
        case A.Call(name=name, args=args):
            return f'{name}(', (yield call(_items, args)), ')'
        case A.Builtin(fn=fn, args=args):
            return f'{fn}(', (yield call(_items, args)), ')'
        case A.Lookup(table=table, args=args):
            return f'{table}[', (yield call(_items, args)), ']'
        case A.Tuple(items=items):
            return '(', (yield call(_items, items)), ')'
        case A.Proj(operand=operand, index=index):
            inner = yield call(_expr, operand)
            if not isinstance(operand, PROJ_OK):
                inner = ('(', inner, ')')
            return inner, f'.{index}'
        case A.Adjoint(operand=operand):
            return (yield call(_wrap, operand, _ATOM)), "'"
        case A.Bracket(cond=cond):
            return '[', (yield call(_expr, cond)), ']'
        case A.Comprehension(row=row, col=col, body=body):
            written = (row,) if col.name == A.ROW_ALONE else (row, col)
            return '[| ', (yield call(_expr, body)), ' | ', (yield call(_binders, written)), ' |]'
        case A.SumE(binders=variables, body=body):
            return 'sum ', (yield call(_binders, variables)), '. ', (yield call(_expr, body))
        case A.ProdE(binders=variables, body=body):
            return 'prod ', (yield call(_binders, variables)), '. ', (yield call(_expr, body))
        case A.DSumE(binder=binder, body=body):
            return 'dsum ', (yield call(_binders, (binder,))), '. ', (yield call(_expr, body))
        case _:
            raise TypeError(f"not an expression: {type(e).__name__}")


def _items(items):
    return separated(', ', (yield from visit_all(_expr, items)))


@iterative
def _binders(binders):
    parts = []
    for binder in binders:
        parts.append((f'{binder.name} : ', (yield call(_type, binder.type))))
    return separated(', ', parts)


@iterative
def _size(s: A.Expr):
    if isinstance(s, (A.Num, A.Name)):
        return (yield call(_expr, s))
    return '(', (yield call(_expr, s)), ')'


def type_(t: A.Type) -> str:
    return render_text(_type(t))


@iterative
def _type(t: A.Type):
    match t:
        case A.TRange(size=size):
            return 'Range ', (yield call(_size, size))
        case A.TQubits(size=size):
            return 'Qubits ', (yield call(_size, size))
        case A.TUnit():
            return 'Unit'
        case A.TName(name=name):
            return name
        case A.TSubset(var=var, base=base, cond=cond):
            return f'{{{var} : ', (yield call(_type, base)), ' | ', (yield call(_expr, cond)), '}'
        case A.TProduct(components=components):
            parts = []
            for component in components:
                part = yield call(_type, component)
                parts.append(('(', part, ')') if isinstance(component, A.TProduct) else part)
            return separated(' * ', parts)
        case _:
            raise TypeError(f"not a type: {type(t).__name__}")


def decl(d: A.Decl) -> str:
    match d:
        case A.ParamDecl(names=names, minimum=minimum):
            return 'param ' + ', '.join(names) + (f' >= {minimum}' if minimum is not None else '')
        case A.ConstDecl(names=names):
            return 'const ' + ', '.join(names)
        case A.TableDecl(name=name, index_type=index_type, kind=kind, entries=entries):
            return f'table {name} : {type_(index_type)} -> {kind} = (' + ', '.join(expr(x) for x in entries) + ')'
        case A.TypeDecl(name=name, type=register_type):
            return f'type {name} = {type_(register_type)}'
        case A.DefDecl(params=params, name=name, body=body):
            parameters = f'({", ".join(params)})' if params is not None else ''
            return f'def {name}{parameters} = {expr(body)}'
        case A.UseDecl(qualifier=qualifier, name=name, args=args):
            q = f' as {qualifier}' if qualifier is not None else ''
            return f'use {name}(' + ', '.join(type_(t) for t in args) + ')' + q
        case _:
            raise TypeError(f"not a declaration: {type(d).__name__}")


def program(p: A.Program) -> str:
    return ''.join(decl(d) + '\n' for d in p.decls) + expr(p.result) + '\n'


def library(lib: A.Library) -> str:
    return f'library {lib.name}({", ".join(lib.params)})\n' + ''.join(decl(d) + '\n' for d in lib.decls)


def source(node) -> str:
    """Print a program, library, declaration, type or expression."""
    match node:
        case A.Program():
            return program(node)
        case A.Library():
            return library(node)
        case _ if isinstance(node, A.Decl):
            return decl(node)
        case _ if isinstance(node, A.Type):
            return type_(node)
        case _ if isinstance(node, A.Expr):
            return expr(node)
        case _:
            raise TypeError(f'not printable source: {type(node).__name__}')
