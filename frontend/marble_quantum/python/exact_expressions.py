"""marble_math's side of an exact value (marble.python.exact): the exact expression of a closed MARBLE number
expression, made in a given arena or a new one, each shared node once (a held leaf copied in node by node); the
decisions on such expressions; and a held expression spelled as a MARBLE number expression, node by node."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from marble_quantum.diagnostics import refuse_undecided
from marble_quantum.syntax import ast as A
from marble_quantum.syntax import tree


@dataclass(frozen=True, eq=False)
class Held(A.Node):
    """A value the compiler or the denotation gave, as marble_math's exact expression in the arena that made it: a leaf
    of an exact value's expression, copied into each decision's arena (its own arena is never asked anything)."""
    value: object = None


def new_arena(budget=None):
    from marble_quantum._native import math
    return math.ExactExpressions() if budget is None else math.ExactExpressions(budget)


def math_module():
    from marble_quantum._native import math
    return math


def literal(q: Fraction) -> A.Expr:
    """A rational as a MARBLE number expression: an integer literal, a decimal, or a quotient, negated below 0."""
    magnitude = abs(q)
    if magnitude.denominator == 1:
        node = A.Num(int(magnitude))
    else:
        node = A.BinOp('/', A.Num(magnitude.numerator), A.Num(magnitude.denominator))
    return A.Neg(node) if q < 0 else node


def value_literal(q: Fraction, **at) -> A.Expr:
    """A rational as a MARBLE Value literal (a decimal, negated below 0), however a program writes it; `at`: the span
    and frames of the node it stands for."""
    dec = A.Dec(abs(q), **at)
    return A.Neg(dec, **at) if q < 0 else dec


def native_of(node: A.Expr, arena=None):
    """The exact expression of a closed number expression (no names), made in `arena` (a new one by default), each
    node once however often the expression shares it, and each after its operands."""
    return natives_of([node], arena if arena is not None else new_arena())[0]


def natives_of(nodes, arena) -> list:
    """The exact expressions of closed number expressions, made in `arena`, each node shared among them once."""
    made: dict = {}
    for node in nodes:
        for n in A.postorder(node, made):
            made[id(n)] = _made(arena, n, [made[id(c)] for c in A.children(n)])
    return [made[id(node)] for node in nodes]


def _made(x, node, operands):
    match node:
        case Held(value=value):
            return x.adopt(value)
        case A.Num(value=value) | A.Dec(value=value):
            return x.number(value)
        case A.ImLit():
            return x.imag()
        case A.PiLit():
            return x.pi()
        case A.Neg():
            return -operands[0]
        case A.BinOp(op='^'):
            return operands[0].power(operands[1])
        case A.BinOp(op=op) if op in ARITHMETIC:
            return ARITHMETIC[op](*operands)
        case A.Builtin(fn='phase'):
            return turned(x, operands[0] / operands[1])
        case A.Builtin(fn=fn) if fn in FUNCTIONS:
            return getattr(operands[0], FUNCTIONS[fn])()
    raise TypeError(f'not a closed number expression: {type(node).__name__}')


ARITHMETIC = {'+': lambda a, b: a + b, '-': lambda a, b: a - b, '*': lambda a, b: a * b, '/': lambda a, b: a / b}
FUNCTIONS = {'sqrt': 'sqrt', 'exp': 'exp', 'log': 'log', 'conj': 'conjugate'}


def turned(x, turns):
    """exp(2 pi i turns): a root of unity, exactly, for rational turns."""
    rational = turns.rational()
    if rational is not None:
        return x.root(rational)
    return (x.number(2) * x.pi() * x.imag() * turns).exp()


def parts_of(x):
    parts = x.parts()
    if parts is None:
        raise refuse_undecided('py.undecided', 'the real and imaginary parts of this value are not decided exactly')
    return parts


def real_of(x, what: str):
    re_, im = parts_of(x)
    if not decided(im.is_zero(), f'{what} is real'):
        raise TypeError(f'{what} is not real, and only real numbers are ordered')
    return re_


def power_of(base, exponent):
    """base ** exponent as Python's: 0 to a negative or complex power raises ZeroDivisionError; 0 ** 0 is 1."""
    if decided(base.is_zero(), 'the base is 0'):
        x = base.arena
        if decided(exponent.is_zero(), 'the exponent is 0'):
            return x.number(1)
        re_, im = parts_of(exponent)
        if not decided(im.is_zero(), 'the exponent is real') or decided(re_.real_less(x.number(0)),
                                                                          'the exponent is below 0'):
            raise ZeroDivisionError('0 cannot be raised to a negative or complex power')
    return base.power(exponent)


def decided(answer, what: str) -> bool:
    math = math_module()
    if answer == math.Tri.unknown:
        raise refuse_undecided('py.undecided', f'whether {what} is not decided exactly')
    return answer == math.Tri.true_


def spelled(node: A.Expr) -> A.Expr | None:
    """`node` with each held leaf spelled as a MARBLE number expression, node by node (a shared node once, shared);
    `node` itself where it holds none, None where a held leaf has no spelling (an operation MARBLE does not write)."""
    if not any(isinstance(n, Held) for n in A.walk(node)):
        return node
    made: dict = {}
    for n in A.postorder(node, made):
        made[id(n)] = _held_spelling(n.value) if isinstance(n, Held) else A.map_children(n, lambda c: made[id(c)])
        if made[id(n)] is None:
            return None
    return made[id(node)]


def _held_spelling(held) -> A.Expr | None:
    """A held expression as a MARBLE number expression of the same operations, its graph's nodes each once (shared);
    None where it holds an operation MARBLE does not write (an arccos, a maximum, ...)."""
    made: dict = {}
    for x in tree.postorder(lambda x: x.node()[1], held, made, key=lambda x: x.node()[3]):
        op, operands, number, key = x.node()
        made[key] = node = _marble_node(op, [made[o.node()[3]] for o in operands], number)
        if node is None:
            return None
    return made[held.node()[3]]




def _marble_node(op: str, args: list, number) -> A.Expr | None:
    """One held node as the MARBLE node of the same operation on its operands' nodes; None for one MARBLE does not
    write."""
    match op:
        case 'number':
            return literal(Fraction(number))
        case 'pi':
            return A.PiLit()
        case 'root':  # exp(2 pi i r), MARBLE's phase(p, q) for r = p / q
            r = Fraction(number)
            return A.ImLit() if r == Fraction(1, 4) else A.Builtin('phase', (A.Num(r.numerator), A.Num(r.denominator)))
        case 'add' | 'mul':
            out = args[0]
            for a in args[1:]:
                out = A.BinOp('+' if op == 'add' else '*', out, a)
            return out
        case 'quotient':
            return A.BinOp('/', args[0], args[1])
        case 'pow':  # a number base is a Value, so that an integer exponent is a Value's power
            base = args[0]
            if isinstance(base, A.Num):
                base = value_literal(Fraction(base.value))
            elif isinstance(base, A.Neg) and isinstance(base.operand, A.Num):
                base = value_literal(-Fraction(base.operand.value))
            return A.BinOp('^', base, args[1])
        case 'sqrt' | 'exp' | 'log' | 'conj':
            return A.Builtin(op, (args[0],))
        case 'abs':  # |z| = sqrt(z conj(z))
            return A.Builtin('sqrt', (A.BinOp('*', args[0], A.Builtin('conj', (args[0],))),))
    return None
