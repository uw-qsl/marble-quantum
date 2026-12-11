"""An independent oracle of MARBLE's numbers: a program's matrix, from its expanded surface program
(marble.expand, which inlines definitions, libraries and notation, and shares nothing with the type checker or the
denotation), by the semantics as mathematics states it.

Every scalar is a number: exact (a rational, or a Gaussian rational a + b·i) wherever its value is, a complex double
past that (π, sqrt, exp, log, phase, a power to a non-integer exponent). The operations:

- +, -, *, / and integer powers are the field's: 2^(-k) is 1/2^k; 1/0 = 0, so 0^(-k) = 0; at a position (an operand of
  an integer operation or a comparison, a table's index) a power is an Index's, and a negative exponent reads 0 but for
  the bases 1 and -1, as s / 0 reads 0: a convention the compiler refuses to reach;
- a power to a non-integer exponent is the principal one, exp(t·log a); 0^0 = 1 and 0^t = 0 for every other t;
- div and mod are floors: a div m = floor(Re(a/m)), a mod m = a - m·(a div m), so a div 0 = 0 (a/0 = 0) and
  a mod 0 = a; of real numbers the floors of the real line, of others by the real part of a/m;
- the bitwise operations, shifts and parity read integers: an operand that is none is its floor, floor(Re a); a
  negative shift amount shifts the other way; parity reads |a|;
- <, <=, >, >= compare the real parts; = and != are exact; a lookup outside its table, or at a non-integer, is 0;
- a complex double is within TOLERANCE of what it is: equal to a value that close, an integer that close to one.
- sqrt and log are principal, log 0 = 0; phase(e, m) = exp(2πi·e/m), 1 for m = 0.

    from numbers_oracle import matrix
    matrix(path_or_text, params={'n': 3}, consts={'J': Fraction(1)})   # a complex numpy array, rows by the order of 3.1
"""
from __future__ import annotations

import cmath
import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

import marble_quantum as marble
from marble_quantum.syntax import ast as A

# ---------------------------------------------------------------- numbers

TOLERANCE = 1e-13  # a double's rounding near 1 at the battery's sizes: 2^0.5 * 2^0.5 is 2, 2^0.5 is sqrt(2)
RELATIVE = 1e-12  # and of a large value, about a thousand doubles' spacing
INTEGER_CAP = 0.25  # an integer's reach, at most: past 1/2 a floor would be a rounding (the front end's, numbers.py)


def close(a: float, b: float) -> bool:
    return abs(a - b) <= max(TOLERANCE, RELATIVE * max(abs(a), abs(b)))


@dataclass(frozen=True)
class GQ:
    """A Gaussian rational re + im·i, im nonzero (one with im = 0 is a Fraction)."""
    re: Fraction
    im: Fraction


def gq(re, im) -> Fraction | GQ:
    re, im = Fraction(re), Fraction(im)
    return re if im == 0 else GQ(re, im)


def parts(x) -> tuple:
    """(re, im) of an exact number."""
    return (x.re, x.im) if isinstance(x, GQ) else (Fraction(x), Fraction(0))


def exact(x) -> bool:
    return isinstance(x, (Fraction, GQ))


def to_complex(x) -> complex:
    if isinstance(x, GQ):
        return complex(float(x.re), float(x.im))
    return complex(x)


def principal(x) -> complex:
    """x as a double for a principal branch: an imaginary part within a rounding of 0, or a negative zero, made +0, so
    that a negative real is on the cut's upper side (sqrt(-2) is +i·sqrt(2) however -2 was made, exp(-i pi) too)."""
    z = to_complex(x) + 0j
    return complex(z.real, 0.0) if abs(z.imag) <= max(TOLERANCE, RELATIVE * abs(z)) else z


def is_zero(x) -> bool:
    return x == 0 if not isinstance(x, GQ) else False


def add(a, b):
    if exact(a) and exact(b):
        (ar, ai), (br, bi) = parts(a), parts(b)
        return gq(ar + br, ai + bi)
    return to_complex(a) + to_complex(b)


def neg(a):
    if exact(a):
        r, i = parts(a)
        return gq(-r, -i)
    return -a


def mul(a, b):
    if exact(a) and exact(b):
        (ar, ai), (br, bi) = parts(a), parts(b)
        return gq(ar * br - ai * bi, ar * bi + ai * br)
    return to_complex(a) * to_complex(b)


def div(a, b):
    """a / b, with a/0 = 0."""
    if is_zero(b) or (not exact(b) and b == 0):
        return Fraction(0)
    if exact(a) and exact(b):
        br, bi = parts(b)
        norm = br * br + bi * bi
        return mul(a, gq(br / norm, -bi / norm))
    return to_complex(a) / to_complex(b)


def integer_of(x) -> int | None:
    """x as an int where it is an exact integer."""
    if isinstance(x, Fraction) and x.denominator == 1:
        return int(x)
    return None


def power(a, e):
    k = integer_of(e)
    if k is None and not exact(e):  # a double within its rounding of an integer is that integer (log 4 - 2 log 2 is 0)
        z = to_complex(e)
        if close(z, complex(round(z.real), 0)) and abs(z.real - round(z.real)) <= INTEGER_CAP:
            k = round(z.real)
    if k is not None:
        if k < 0:
            return div(Fraction(1), power(a, Fraction(-k)))
        out, base = Fraction(1), a
        while k:
            if k & 1:
                out = mul(out, base)
            base = mul(base, base)
            k >>= 1
        return out
    if (exact(a) and is_zero(a)) or (not exact(a) and a == 0):
        return Fraction(0)  # 0^t = 0 for every t but 0, which is an integer
    return cmath.exp(to_complex(e) * cmath.log(principal(a)))


def real_part(x):
    """The real part, exact where x is (the `real` obligation's convention for a non-real operand)."""
    if isinstance(x, GQ):
        return x.re
    if isinstance(x, Fraction):
        return x
    return x.real


def floor_of(x) -> int:
    """floor(Re x): exact of an exact number, of a double the integer within TOLERANCE where there is one."""
    r = real_part(x)
    if isinstance(r, Fraction):
        return math.floor(r)
    k = round(r)
    # a rounding of an integer, never past a quarter of it: the relative reach of a large value would make a floor a
    # rounding (floor(e^32) is 78962960182680, its fraction 0.7 resolved by the double)
    return k if close(r, k) and abs(r - k) <= INTEGER_CAP else math.floor(r)


def floor_div(a, m):
    return Fraction(floor_of(div(a, m)))  # a / 0 = 0


def floor_mod(a, m):
    return add(a, neg(mul(m, floor_div(a, m))))


def shift(a: int, k: int, left: bool) -> int:
    if k < 0:
        k, left = -k, not left
    return a << k if left else a >> k  # Python's >> is the floor


def sqrt(x):
    if exact(x):
        r, i = parts(x)
        if i == 0 and r >= 0:
            n, d = r.numerator, r.denominator
            sn, sd = math.isqrt(n), math.isqrt(d)
            if sn * sn == n and sd * sd == d:
                return Fraction(sn, sd)
    return cmath.sqrt(principal(x))


def log(x):
    if (exact(x) and is_zero(x)) or (not exact(x) and x == 0):
        return Fraction(0)
    if exact(x) and x == 1:
        return Fraction(0)
    return cmath.log(principal(x))


def exp(x):
    if exact(x) and is_zero(x):
        return Fraction(1)
    return cmath.exp(to_complex(x))


def conj(x):
    if exact(x):
        r, i = parts(x)
        return gq(r, -i)
    return x.conjugate()


def phase(e, m):
    if is_zero(m) or (not exact(m) and m == 0):
        return Fraction(1)
    t = div(e, m)
    if exact(t):
        r, i = parts(t)
        if i == 0:
            t = r - math.floor(r)
            if t == 0:
                return Fraction(1)
            if t == Fraction(1, 2):
                return Fraction(-1)
            if t == Fraction(1, 4):
                return GQ(Fraction(0), Fraction(1))
            if t == Fraction(3, 4):
                return GQ(Fraction(0), Fraction(-1))
    return cmath.exp(2j * cmath.pi * to_complex(t))


def equal(a, b) -> bool:
    if isinstance(a, tuple) or isinstance(b, tuple):
        return isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) and all(
            equal(x, y) for x, y in zip(a, b))
    if exact(a) and exact(b):
        return parts(a) == parts(b)
    x, y = to_complex(a), to_complex(b)
    return abs(x - y) <= max(TOLERANCE, RELATIVE * max(abs(x), abs(y)))


def less(a, b) -> bool:
    x, y = real_part(a), real_part(b)
    if isinstance(x, Fraction) and isinstance(y, Fraction):
        return x < y
    return x < y and not close(float(x), float(y))


# ---------------------------------------------------------------- types and values


class Oracle:
    def __init__(self, program: A.Program, params: dict, consts: dict):
        self.params = {k: Fraction(v) for k, v in params.items()}
        self.consts = {k: (v if isinstance(v, (Fraction, GQ, complex)) else Fraction(v)) for k, v in consts.items()}
        self.tables = {}
        self.positions = 0  # how many positions e is inside: an Index is needed there
        for d in program.decls:
            if isinstance(d, A.TableDecl):
                values = self.values(d.index_type, {})
                read = self.at_position if d.kind == 'Index' else self.scalar
                entries = [read(x, {}) for x in d.entries]
                self.tables[d.name] = (values, entries)
        self.result = program.result

    def size(self, e: A.Expr, env: dict) -> int:
        v = self.scalar(e, env)
        k = integer_of(v)
        if k is None or k < 0:
            raise ValueError(f'a size is no natural number: {v}')
        return k

    def values(self, t: A.Type, env: dict) -> list:
        """V(t), in the order of 3.1."""
        if isinstance(t, (A.TRange,)):
            return [Fraction(x) for x in range(self.size(t.size, env))]
        if isinstance(t, A.TQubits):
            return [Fraction(x) for x in range(2 ** self.size(t.size, env))]
        if isinstance(t, A.TUnit):
            return [()]
        if isinstance(t, A.TProduct):
            return [tuple(c) for c in itertools.product(*(self.values(c, env) for c in t.components))]
        if isinstance(t, A.TSubset):  # laid out as its base, the rows its condition excludes zero (5.5)
            return self.values(t.base, env)
        raise ValueError(f'a type the oracle does not read: {type(t).__name__}')

    def admits(self, t: A.Type, v, env: dict) -> bool:
        """v is a value of t: in a subset, its condition holds (at every level, and in a product's components)."""
        if isinstance(t, A.TSubset):
            return self.admits(t.base, v, env) and self.truth(t.cond, {**env, t.var: v})
        if isinstance(t, A.TProduct):
            return all(self.admits(c, x, env) for c, x in zip(t.components, v))
        return True

    # ------------------------------------------------------------ evaluation

    def truth(self, e: A.Expr, env: dict) -> bool:
        if isinstance(e, A.Compare):
            a, b = self.at_position(e.left, env), self.at_position(e.right, env)
            return {'==': lambda: equal(a, b), '!=': lambda: not equal(a, b), '<': lambda: less(a, b),
                    '<=': lambda: less(a, b) or equal(real_part(a), real_part(b)),
                    '>': lambda: less(b, a), '>=': lambda: less(b, a) or equal(real_part(a), real_part(b))}[e.op]()
        if isinstance(e, A.And):
            return self.truth(e.left, env) and self.truth(e.right, env)
        if isinstance(e, A.Or):
            return self.truth(e.left, env) or self.truth(e.right, env)
        if isinstance(e, A.Not):
            return not self.truth(e.operand, env)
        raise ValueError(f'not a condition: {type(e).__name__}')

    def at_position(self, e: A.Expr, env: dict):
        """e where an Index is needed: its powers are the Index's."""
        self.positions += 1
        try:
            return self.eval(e, env)
        finally:
            self.positions -= 1

    def index_power(self, a, b):
        """A power at a position: 0 at a negative exponent, the bases 1 and -1 keeping their values."""
        k = integer_of(b)
        if k is not None and k < 0 and not (exact(a) and (equal(a, Fraction(1)) or equal(a, Fraction(-1)))):
            return Fraction(0)
        return power(a, b)

    def scalar(self, e: A.Expr, env: dict):
        v = self.eval(e, env)
        if isinstance(v, np.ndarray):
            raise ValueError('a matrix where a number was expected')
        return v

    def eval(self, e: A.Expr, env: dict):
        """A number, a tuple of numbers, or a matrix (a complex array)."""
        if isinstance(e, A.Num):
            return Fraction(e.value)
        if isinstance(e, A.Dec):
            return Fraction(e.value)
        if isinstance(e, A.ImLit):
            return GQ(Fraction(0), Fraction(1))
        if isinstance(e, A.PiLit):
            return complex(math.pi)
        if isinstance(e, A.Name):
            for scope in (env, self.params, self.consts):
                if e.name in scope:
                    return scope[e.name]
            raise ValueError(f'unbound name {e.name}')
        if isinstance(e, A.Tuple):
            return tuple(self.at_position(x, env) for x in e.items)
        if isinstance(e, A.Proj):
            return self.eval(e.operand, env)[e.index - 1]
        if isinstance(e, A.Neg):
            v = self.eval(e.operand, env)
            return -v if isinstance(v, np.ndarray) else neg(v)
        if isinstance(e, A.Bracket):
            return Fraction(1 if self.truth(e.cond, env) else 0)
        if isinstance(e, A.If):
            return self.eval(e.then if self.truth(e.cond, env) else e.else_, env)
        if isinstance(e, A.BinOp):
            return self.binop(e, env)
        if isinstance(e, A.Builtin):
            return self.builtin(e, env)
        if isinstance(e, A.Lookup):
            return self.lookup(e, env)
        if isinstance(e, A.Comprehension):
            rows = self.values(e.row.type, env)
            cols = self.values(e.col.type, env)
            out = np.zeros((len(rows), len(cols)), dtype=complex)
            for r, x in enumerate(rows):
                for c, y in enumerate(cols):
                    if self.admits(e.row.type, x, env) and self.admits(e.col.type, y, env):
                        out[r, c] = to_complex(self.scalar(e.body, {**env, e.row.name: x, e.col.name: y}))
            return out
        if isinstance(e, A.Kron):
            out = np.ones((1, 1), dtype=complex)
            for f in e.factors:
                out = np.kron(out, self.eval(f, env))
            return out
        if isinstance(e, A.Adjoint):
            return self.eval(e.operand, env).conj().T
        if isinstance(e, (A.SumE, A.ProdE)):
            return self.binder(e, env)
        if isinstance(e, A.DSumE):
            blocks = []
            for v in self.values(e.binder.type, env):
                block = self.eval(e.body, {**env, e.binder.name: v})
                blocks.append(block if self.admits(e.binder.type, v, env) else 0 * block)
            r = sum(b.shape[0] for b in blocks)
            c = sum(b.shape[1] for b in blocks)
            out = np.zeros((r, c), dtype=complex)
            i = j = 0
            for b in blocks:
                out[i:i + b.shape[0], j:j + b.shape[1]] = b
                i, j = i + b.shape[0], j + b.shape[1]
            return out
        raise ValueError(f'an expression the oracle does not read: {type(e).__name__}')

    def binder(self, e, env: dict):
        tuples = [()]
        for b in e.binders:
            tuples = [t + (v,) for t in tuples for v in self.values(b.type, {**env, **dict(zip((x.name for x in e.binders), t))})]
        acc = None
        for t in tuples:
            inner = {**env, **{b.name: x for b, x in zip(e.binders, t)}}
            if not all(self.admits(b.type, x, inner) for b, x in zip(e.binders, t)):
                continue
            v = self.eval(e.body, inner)
            if acc is None:
                acc = v
            elif isinstance(e, A.SumE):
                acc = acc + v if isinstance(acc, np.ndarray) or isinstance(v, np.ndarray) else add(acc, v)
            else:
                acc = mul(acc, v)
        if acc is None:
            return Fraction(0) if isinstance(e, A.SumE) else Fraction(1)
        return acc

    def binop(self, e: A.BinOp, env: dict):
        op = e.op
        read = self.at_position if op in ('div', 'mod', 'xor', '&', '<<', '>>') else self.eval
        a, b = read(e.left, env), read(e.right, env)
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            if op == '@':
                return a @ b
            if op == '+':
                return a + b
            if op == '-':
                return a - b
            if op == '*':
                return (to_complex(a) * b) if not isinstance(a, np.ndarray) else (a * to_complex(b))
            raise ValueError(f'`{op}` on a matrix')
        if op == '+':
            return add(a, b)
        if op == '-':
            return add(a, neg(b))
        if op == '*':
            return mul(a, b)
        if op == '/':
            return div(a, b)
        if op == '^':
            return self.index_power(a, b) if self.positions else power(a, b)
        if op == 'div':
            return floor_div(a, b)
        if op == 'mod':
            return floor_mod(a, b)
        x, y = floor_of(a), floor_of(b)
        if op == 'xor':
            return Fraction(x ^ y)
        if op == '&':
            return Fraction(x & y)
        if op == '<<':
            return Fraction(shift(x, y, True))
        if op == '>>':
            return Fraction(shift(x, y, False))
        raise ValueError(f'an operator the oracle does not read: {op}')

    def builtin(self, e: A.Builtin, env: dict):
        fn = e.fn
        args = [(self.at_position if fn == 'parity' else self.eval)(a, env) for a in e.args]
        if fn == 'parity':
            return Fraction(bin(abs(floor_of(args[0]))).count('1') % 2)
        if fn == 'phase':
            return phase(args[0], args[1])
        if fn == 'transpose':
            return args[0].T
        if fn == 'conj':
            return args[0].conj() if isinstance(args[0], np.ndarray) else conj(args[0])
        return {'sqrt': sqrt, 'exp': exp, 'log': log}[fn](args[0])

    def lookup(self, e: A.Lookup, env: dict):
        values, entries = self.tables[e.table]
        key = tuple(self.at_position(a, env) for a in e.args)
        key = key[0] if len(key) == 1 else key
        for v, entry in zip(values, entries):
            if equal(v, key):
                return entry
        return Fraction(0)


def matrix(source, params: dict | None = None, consts: dict | None = None, lib_dirs=()) -> np.ndarray:
    """The program's matrix by the oracle; `source` a path or the program's text."""
    from marble_quantum.expand.defs import expand
    from marble_quantum.syntax.parser import parse_program
    from marble_quantum.diagnostics import Sources
    if isinstance(source, Path) or (isinstance(source, str) and '\n' not in source and source.endswith('.mb')):
        expanded = marble.expand_file(source, lib_dirs)
    else:
        sources = Sources()
        sources.add('<oracle>', source)
        expanded = expand(parse_program(source, '<oracle>'), sources, None, lib_dirs)
    out = Oracle(expanded.program, params or {}, consts or {}).eval(expanded.program.result, {})
    if not isinstance(out, np.ndarray):
        raise ValueError("the program's result is not a matrix")
    return out
