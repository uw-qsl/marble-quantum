"""The numpy functions a program reads, one row each: the function, recognised by identity with the attribute of the
numpy the program imported (numpy is never imported here, nor called), and its model, which writes the MARBLE form of
what the function means (marble_quantum/python/arrays.py). A model's signature is numpy's, so arguments bind by Python's
own rule (`np.eye(N, k=1)` and `np.eye(N, N, 1)` alike); an argument a model does not read is not part of its signature,
so a program that gives one is refused. Adding a function is adding a row.

Every other numpy or scipy function is refused with the translation's one statement (arrays.unavailable).
"""
from __future__ import annotations

import inspect
import sys
from dataclasses import replace

from marble_quantum.python import arrays as R
from marble_quantum.python.translated import Site, Translated, TranslatedNumber, TranslatedTuple, number
from marble_quantum.syntax import ast as A

MODELS: dict = {}       # numpy attribute name -> model
SCIPY: dict = {}        # (scipy module, attribute name) -> model
CONSTANTS = {'pi': lambda: A.PiLit(), 'e': lambda: A.Builtin('exp', (A.Num(1),)),
             'tau': lambda: A.BinOp('*', A.Num(2), A.PiLit())}
_NO_EFFECT = {'float', 'complex', 'float64', 'float32', 'double', 'complex128', 'complex64', 'cdouble'}


def model(*names, module: str = 'numpy', sequences=()):
    """Register a model under numpy's attribute paths (`eye`, `linalg.matrix_power`) or a scipy module's names.
    `sequences` are its parameters that take a literal list of arrays (`np.block([[A, B], [C, D]])`), read as one."""
    def register(f):
        f.sequences = frozenset(sequences)
        for name in names:
            if module == 'numpy':
                MODELS[name] = f
            else:
                SCIPY[module, name] = f
        return f
    return register


def numpy_module():
    return sys.modules.get('numpy')


def attribute(module, path: str):
    for part in path.split('.'):
        module = getattr(module, part, None)
        if module is None:
            return None
    return module


def found(obj):
    """The (written name, model) of a numpy or scipy function the translation reads, by identity; None for any other
    object."""
    if obj is None:
        return None
    numpy = numpy_module()
    if numpy is not None:
        hit = next((('np.' + name, f) for name, f in MODELS.items() if attribute(numpy, name) is obj), None)
        if hit is not None:
            return hit
    for (module_name, name), f in SCIPY.items():
        module = sys.modules.get(module_name)
        if module is not None and getattr(module, name, None) is obj:
            return f'{module_name}.{name}', f
    return None


def constant(obj):
    """The MARBLE number of a constant of numpy, math or cmath (`np.pi`, `math.e`, `math.tau`), by identity; None for
    any other object."""
    if not isinstance(obj, float):
        return None
    for module in (numpy_module(), sys.modules.get('math'), sys.modules.get('cmath')):
        for name, made in CONSTANTS.items():
            if module is not None and getattr(module, name, None) is obj:
                return made()
    return None


def cmath_function(obj):
    """The model of a cmath function (`cmath.sqrt`, ...), by identity: of a number only, as cmath reads one; None for
    any other object. Its principal value is MARBLE's (math's own functions raise where cmath's do not, so they keep
    their advice)."""
    cmath = sys.modules.get('cmath')
    if cmath is None:
        return None
    return next((model for name, model in CMATH.items() if getattr(cmath, name, None) is obj), None)


def is_numpy_object(obj) -> bool:
    """Whether `obj` is numpy's or scipy's (read by a model, or refused: never translated as a helper): a function or
    a type of theirs, one of their modules, or a ufunc and its methods (`np.add.outer`)."""
    if inspect.ismodule(obj):
        return obj.__name__.split('.')[0] in ('numpy', 'scipy')
    module = getattr(obj, '__module__', None) or ''
    if module.split('.')[0] in ('numpy', 'scipy'):
        return True
    numpy = numpy_module()
    ufunc = getattr(numpy, 'ufunc', ()) if numpy is not None else ()
    return isinstance(obj, ufunc) or isinstance(getattr(obj, '__self__', None), ufunc)


def call(at: Site, f, args, kwargs) -> Translated:
    """A model called with the translated arguments, bound by its (numpy's) signature."""
    try:
        bound = inspect.signature(f).bind(at, *args, **kwargs)
    except TypeError:
        raise R.unavailable(at) from None
    return f(*bound.args, **bound.kwargs)


# ---------------------------------------------------------------- reading arguments

def is_none(t) -> bool:
    return t is None or isinstance(t, Translated) and t.form == 'object' and t.obj is None


def length(at: Site, t):
    """A length (a number's expression)."""
    if isinstance(t, int) and not isinstance(t, bool):
        return A.Num(t)
    if isinstance(t, TranslatedNumber) and not isinstance(t.node, A.Tuple):
        return t.node
    raise R.unavailable(at)


def read_shape(at: Site, t) -> tuple:
    """numpy's shape argument: a length, or a tuple of one or two."""
    if isinstance(t, TranslatedTuple) and isinstance(t.node, A.Tuple):
        if not 1 <= len(t.node.items) <= 2:
            raise R.unavailable(at)
        return tuple(t.node.items)
    return (length(at, t),)


def integer(at: Site, t) -> int:
    """A literal integer."""
    if isinstance(t, int) and not isinstance(t, bool):
        return t
    if isinstance(t, TranslatedNumber) and R.literal_int(t.node) is not None:
        return R.literal_int(t.node)
    raise R.unavailable(at)


def offset(at: Site, t):
    """An offset or a shift: its literal value, or its expression where it is not written as a literal."""
    if isinstance(t, int) and not isinstance(t, bool):
        return t
    if not isinstance(t, TranslatedNumber) or isinstance(t.node, A.Tuple):
        raise R.unavailable(at)
    found = R.literal_int(t.node)
    return found if found is not None else t.node


def read_axis(at: Site, t, ndim: int) -> int | None:
    if is_none(t):
        return None
    k = integer(at, t)
    if not -ndim <= k < ndim:
        raise R.unavailable(at)
    return k % ndim


def no_dtype(at: Site, t) -> None:
    """A dtype argument: float and complex change nothing (an entry is an exact complex number); any other is
    refused."""
    if is_none(t):
        return
    obj = t.obj if isinstance(t, Translated) else t
    name = obj if isinstance(obj, str) else getattr(obj, '__name__', None)
    if name not in _NO_EFFECT:
        raise R.unavailable(at)


def array(at: Site, t) -> R.TranslatedArray:
    """An argument read as an array (a list of rows, a marble.Matrix, a module list, a condition)."""
    out = R.from_value(at, t) if isinstance(t, Translated) else None
    if out is None and isinstance(t, Translated) and t.form == 'table':
        out = at.translator.table_array(t.obj, at)
    if out is None:
        raise R.unavailable(at)
    return out


def operand(at: Site, t):
    """An argument of an elementwise function: an array, or a number."""
    if isinstance(t, TranslatedNumber) and not isinstance(t.node, A.Tuple):
        return t
    if isinstance(t, int) and not isinstance(t, bool):
        return number(A.Num(t))
    return array(at, t)


def band(i, j, k):
    """`j == i + k` as a hand-written program writes it: `i == j` on the diagonal, `i == j + d` below it."""
    if k == 0:
        return A.Compare('==', i, j)
    if isinstance(k, int):
        return A.Compare('==', j, A.BinOp('+', i, A.Num(k))) if k > 0 else \
            A.Compare('==', i, A.BinOp('+', j, A.Num(-k)))
    return A.Compare('==', j, A.BinOp('+', i, k))


def shifted(i, k):
    """`i + k`, a negative literal written as a difference."""
    if k == 0:
        return i
    if isinstance(k, int):
        return A.BinOp('+', i, A.Num(k)) if k > 0 else A.BinOp('-', i, A.Num(-k))
    return A.BinOp('+', i, k)


# ---------------------------------------------------------------- making arrays

@model('eye')
def eye(at, N, M=None, k=0, dtype=None):
    no_dtype(at, dtype)
    rows = length(at, N)
    cols = rows if is_none(M) else length(at, M)
    d = offset(at, k)
    return R.open_array((rows, cols), lambda i, j: A.Bracket(band(i, j, d)))


@model('identity')
def identity(at, n, dtype=None):
    return eye(at, n, dtype=dtype)


@model('zeros')
def zeros(at, shape, dtype=None):
    no_dtype(at, dtype)
    return R.open_array(read_shape(at, shape), lambda *v: A.Num(0))


@model('ones')
def ones(at, shape, dtype=None):
    no_dtype(at, dtype)
    return R.open_array(read_shape(at, shape), lambda *v: A.Num(1))


@model('arange')
def arange(at, start, stop=None, dtype=None):
    """The positions 0, 1, ..., stop - 1, or start, start + 1, ..., stop - 1."""
    no_dtype(at, dtype)
    if is_none(stop):
        start, stop = 0, start
    first = A.Num(start) if isinstance(start, int) else length(at, start)
    end = length(at, stop)
    if first == A.Num(0):
        return R.open_array((end,), lambda i: i)
    c = R.literal_int(first)
    size = A.BinOp('+', end, A.Num(-c)) if c is not None and c < 0 else A.BinOp('-', end, first)
    return R.open_array((size,), lambda i: A.BinOp('+', first, i))


@model('array')
def as_array(at, object, dtype=None):
    no_dtype(at, dtype)
    return array(at, object)


@model('diag')
def diag(at, v, k=0):
    """Of a vector, the matrix with it along a diagonal; of a square matrix, its diagonal."""
    v = array(at, v)
    d = integer(at, k)
    if R.has_pairs(v):
        raise R.unavailable(at)
    if v.ndim == 1:
        n = v.shape[0]
        size = n if d == 0 else A.BinOp('+', n, A.Num(abs(d)))

        def entry(i, j):
            value = R.entry_at(at, v, [i if d >= 0 else j])
            on = band(i, j, d)
            return A.And(on, R.as_condition(value)) if v.boolean else A.BinOp('*', A.Bracket(on), R.as_number(value))
        return R.open_array((size, size), entry)
    if v.ndim == 2 and at.translator.same_size(v.shape[0], v.shape[1]):
        n = v.shape[0]
        size = n if d == 0 else A.BinOp('-', n, A.Num(abs(d)))
        return R.open_array((size,), lambda i: R.entry_at(at, v, [i, shifted(i, d)] if d >= 0 else
                                                            [shifted(i, -d), i]))
    raise R.unavailable(at)


# ---------------------------------------------------------------- moving and choosing entries

@model('roll')
def roll(at, a, shift, axis=None):
    """Each entry moved by `shift` along an axis, around its end. A matrix is rolled along an axis only: numpy's roll of
    a matrix with no axis moves its flat positions."""
    a = array(at, a)
    k = read_axis(at, axis, a.ndim)
    if k is None:
        if a.ndim != 1:
            raise R.unavailable(at)
        k = 0
    s = offset(at, shift)
    if s == 0:
        return a
    size = a.shape[k]

    def moved(*v):
        back = A.BinOp('-', v[k], A.Num(s)) if isinstance(s, int) and s > 0 else \
            A.BinOp('+', v[k], A.Num(-s)) if isinstance(s, int) else A.BinOp('-', v[k], s)
        return tuple(A.BinOp('mod', back, size) if m == k else x for m, x in enumerate(v))
    return R.at_indices(at, a, moved)


@model('outer')
def outer(at, a, b):
    """The outer product of two vectors: entry a[i] b[j]."""
    a, b = array(at, a), array(at, b)
    if a.ndim != 1 or b.ndim != 1 or R.has_pairs(a) or R.has_pairs(b):
        raise R.unavailable(at)

    def entry(i, j):
        x, y = R.entry_at(at, a, [i]), R.entry_at(at, b, [j])
        if a.boolean and b.boolean:
            return A.And(R.as_condition(x), R.as_condition(y))
        return A.BinOp('*', R.as_number(x), R.as_number(y))
    return R.open_array((a.shape[0], b.shape[0]), entry)


@model('where')
def where(at, condition, x, y, /):
    """The choice of x where the condition holds and y elsewhere: `[c] * x + [not c] * y`, of two masks a mask (its
    entries 0 or 1)."""
    operands = (operand(at, condition), operand(at, x), operand(at, y))
    masks = all(isinstance(o, R.TranslatedArray) and o.boolean for o in operands[1:])

    def chosen(entries):
        c = R.as_condition(entries[0])
        terms = []
        for kept, value in ((c, R.as_number(entries[1])), (A.Not(c), R.as_number(entries[2]))):
            if value == A.Num(0):
                continue
            terms.append(A.Bracket(kept) if value == A.Num(1) else A.BinOp('*', A.Bracket(kept), value))
        if not terms:
            return A.Num(0)
        return terms[0] if len(terms) == 1 else A.BinOp('+', terms[0], terms[1])
    made = R.elementwise(at, operands, chosen)
    return replace(made, mask=True) if masks and not R.is_condition(made.entry) else made


# ---------------------------------------------------------------- products

@model('matmul')
def matmul(at, x1, x2, /):
    return R.matmul(at, array(at, x1), array(at, x2))


@model('dot')
def dot(at, a, b):
    return R.matmul(at, array(at, a), array(at, b))


@model('kron')
def kron(at, a, b):
    return R.kron(at, array(at, a), array(at, b))


@model('linalg.matrix_power')
def matrix_power(at, a, n):
    a = array(at, a)
    k = integer(at, n)
    if a.ndim != 2 or k < 0 or not at.translator.same_size(a.shape[0], a.shape[1]):
        raise R.unavailable(at)
    if k == 0:
        return eye(at, number(a.shape[0]))
    return R.power(at, a, k)


# ---------------------------------------------------------------- functions of each entry

def _unary(make):
    def apply(at, x, /):   # a ufunc's operand is positional, as numpy's
        x = operand(at, x)
        if isinstance(x, TranslatedNumber):
            return number(make(x.node))
        return R.applied(at, x, make)
    return apply


def _exp(x):
    return A.Builtin('exp', (x,))


def _cos(x):
    turn = A.BinOp('*', A.ImLit(), x)
    return A.BinOp('/', A.BinOp('+', _exp(turn), _exp(A.Neg(turn))), A.Num(2))


def _sin(x):
    turn = A.BinOp('*', A.ImLit(), x)
    return A.BinOp('/', A.BinOp('-', _exp(turn), _exp(A.Neg(turn))), A.BinOp('*', A.Num(2), A.ImLit()))


def _abs(x):
    return A.Builtin('sqrt', (A.BinOp('*', x, A.Builtin('conj', (x,))),))


def _absolute(at, x, /):
    """Each entry's modulus; of a mask the mask itself."""
    x = operand(at, x)
    if isinstance(x, R.TranslatedArray) and x.boolean:
        return x
    return number(_abs(x.node)) if isinstance(x, TranslatedNumber) else R.applied(at, x, _abs)


MODELS.update({'exp': _unary(_exp), 'sqrt': _unary(lambda x: A.Builtin('sqrt', (x,))), 'cos': _unary(_cos),
               'sin': _unary(_sin), 'abs': _absolute, 'absolute': _absolute})


def _number_only(make):
    def apply(at, x):
        if isinstance(x, R.TranslatedArray) and x.ndim == 0:   # an entry read off an array: a number
            x = R.scalar_value(x)
            x = number(R.as_number(x.node))
        if not isinstance(x, TranslatedNumber) or isinstance(x.node, A.Tuple):
            raise at.refused(f'`{at.text}`: a `cmath` function takes a number (Python raises TypeError on anything '
                             f'else)')
        return number(make(x.node))
    return apply


CMATH = {'sqrt': _number_only(lambda x: A.Builtin('sqrt', (x,))), 'exp': _number_only(_exp),
         'log': _number_only(lambda x: A.Builtin('log', (x,))), 'cos': _number_only(_cos),
         'sin': _number_only(_sin)}


# ---------------------------------------------------------------- blocks and sums

@model('block', sequences=('arrays',))
def block(at, arrays):
    """A grid of blocks of one shape (a list of rows of blocks, or one row)."""
    if not isinstance(arrays, list) or not arrays:
        raise R.unavailable(at)
    rows = arrays if all(isinstance(row, list) for row in arrays) else [arrays]
    if any(isinstance(x, list) for row in rows for x in row):
        raise R.unavailable(at)
    return R.block(at, [[array(at, x) for x in row] for row in rows])
block.depths = {'arrays': 2}


@model('sum')
def total(at, a, axis=None, dtype=None):
    """The sum over an axis (over every axis where none is given)."""
    no_dtype(at, dtype)
    a = operand(at, a)
    if isinstance(a, TranslatedNumber):
        return a
    axes = list(range(a.ndim)) if is_none(axis) else [read_axis(at, axis, a.ndim)]
    return R.reduced_over(at, a, axes)


# ---------------------------------------------------------------- scipy.linalg

@model('toeplitz', module='scipy.linalg')
def toeplitz(at, c, r=None):
    """Constant along each diagonal: first column c, first row r (the conjugate of c by default; r[0] is not read)."""
    c = array(at, c)
    r = R.conjugated(at, c) if is_none(r) else array(at, r)
    if c.ndim != 1 or r.ndim != 1 or R.has_pairs(c) or R.has_pairs(r):
        raise R.unavailable(at)

    def entry(i, j):
        below, above = R.entry_at(at, c, [A.BinOp('-', i, j)]), R.entry_at(at, r, [A.BinOp('-', j, i)])
        return A.If(A.Compare('>=', i, j), R.as_number(below), R.as_number(above))
    made = R.open_array((c.shape[0], r.shape[0]), entry)
    return replace(made, mask=c.boolean and r.boolean)   # of masks, a mask
