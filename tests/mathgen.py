"""Random expressions for marble_math's property tests, rendered four ways from one
tree: built through marble_math's API, as sympy, as the front end's core AST (for its evaluator of the denotation), and as text in
marble_math's syntax.

A tree is a tuple:
  ('int', v) | ('param', name) | ('var', name, path) | ('bound', depth_from_innermost, path)
  ('add', a, b) | ('sub', a, b) | ('mul', a, b) | ('neg', a) | ('powk', a, k)          k a natural constant
  ('power', base, exponent)    base an int >= 1 or a parameter name; exponent a tree in parameters, nonneg
  ('op', name, args)           mod, div, xor, and, shr, shl, parity, pow, lookup
  ('isum' | 'iprod', extents, body)   extents a tuple of ints; body refers to the binder through 'bound'
"""
from __future__ import annotations

from fractions import Fraction

import sympy
from hypothesis import strategies as st

PARAMS = ('N', 'M', 'L')
VARS = ('i', 'j')                  # scalar variables
TUPLE_VAR = 'u'                    # a variable of a product of two ranges, used through $u.1 and $u.2
OPS2 = ('mod', 'div', 'xor', 'and', 'shr', 'shl', 'pow')
TABLE = (3, -1, 4, 1, -5)          # the table t on Range 5; 0 outside it
# ---------------------------------------------------------------------------------------------- strategies


def _leaf(params, variables, bound):
    options = [st.builds(lambda v: ('int', v), st.integers(-6, 6))]
    if params:
        options.append(st.builds(lambda p: ('param', p), st.sampled_from(params)))
    if variables:
        options.append(st.builds(lambda v: ('var', v, ()), st.sampled_from(variables)))
        options.append(st.builds(lambda k: ('var', TUPLE_VAR, (k,)), st.integers(1, 2)))
    if bound:
        options.append(st.builds(lambda d: ('bound', d, ()), st.integers(1, bound)))
    return st.one_of(options)


# Power bases. sympy, the oracle of the ring laws, multiplies 2^m * 3^m into 6^m and then cannot expand 6^m back,
# so its expansion of a difference can miss 0 when two primes share an exponent; the sympy tests use bases that are
# powers of 2 and a parameter (SYMPY_BASES), and the other tests use several primes (ALL_BASES).
SYMPY_BASES = (2, 4, 8, 'N')
ALL_BASES = (2, 3, 4, 6, 12, 'N')


@st.composite
def polynomials(draw, depth=3, powers=True, bases=SYMPY_BASES):
    """A polynomial in the parameters (no opaque symbol), possibly with power symbols c^m and N^m."""
    if depth == 0 or draw(st.integers(0, 3)) == 0:
        leaf = draw(st.sampled_from(['int', 'param', 'power'] if powers else ['int', 'param']))
        if leaf == 'int':
            return ('int', draw(st.integers(-5, 5)))
        if leaf == 'param':
            return ('param', draw(st.sampled_from(PARAMS)))
        base = draw(st.sampled_from(bases))
        exponent = draw(exponents())
        return ('power', base, exponent)
    kind = draw(st.sampled_from(['add', 'sub', 'mul', 'neg', 'powk']))
    if kind == 'neg':
        return ('neg', draw(polynomials(depth - 1, powers, bases)))
    if kind == 'powk':
        return ('powk', draw(polynomials(depth - 1, powers, bases)), draw(st.integers(0, 3)))
    return (kind, draw(polynomials(depth - 1, powers, bases)), draw(polynomials(depth - 1, powers, bases)))


@st.composite
def exponents(draw):
    """An exponent with nonnegative coefficients in the parameters: c * p + d, or c * p * q + d."""
    p = draw(st.sampled_from(PARAMS))
    term = ('mul', ('int', draw(st.integers(1, 3))), ('param', p))
    if draw(st.booleans()):
        term = ('mul', term, ('param', draw(st.sampled_from(PARAMS))))
    return ('add', term, ('int', draw(st.integers(0, 3))))


@st.composite
def index_expressions(draw, depth=3, bound=0):
    """An Index expression with opaque operations, binders and lookups, for evaluate against the front end's denotation."""
    if depth == 0 or draw(st.integers(0, 4)) == 0:
        return draw(_leaf(PARAMS, VARS, bound))
    kind = draw(st.sampled_from(['add', 'sub', 'mul', 'neg', 'op', 'op', 'parity', 'lookup', 'binder', 'powk']))
    if kind == 'neg':
        return ('neg', draw(index_expressions(depth - 1, bound)))
    if kind == 'powk':
        return ('powk', draw(index_expressions(depth - 1, bound)), draw(st.integers(0, 3)))
    if kind == 'parity':
        return ('op', 'parity', (draw(index_expressions(depth - 1, bound)),))
    if kind == 'lookup':
        return ('op', 'lookup', (draw(index_expressions(depth - 1, bound)),))
    if kind == 'op':
        name = draw(st.sampled_from(OPS2))
        a = draw(index_expressions(depth - 1, bound))
        if name in ('shr', 'shl', 'pow'):  # small amounts and exponents, of both signs
            b = draw(st.one_of(st.builds(lambda v: ('int', v), st.integers(-4, 6)), index_expressions(0, bound)))
        else:
            b = draw(index_expressions(depth - 1, bound))
        return ('op', name, (a, b))
    if kind == 'binder':
        extents = tuple(draw(st.lists(st.integers(1, 3), min_size=1, max_size=2)))
        body = draw(index_expressions(depth - 1, bound + 1))
        return (draw(st.sampled_from(['isum', 'iprod'])), extents, body)
    return (kind, draw(index_expressions(depth - 1, bound)), draw(index_expressions(depth - 1, bound)))


# ---------------------------------------------------------------------------------------------- marble_math


def build(ctx, tree, binders=()):
    """The tree through marble_math's API. `binders` names the enclosing binders' variables, innermost last."""
    kind = tree[0]
    if kind == 'int':
        return ctx.constant(tree[1])
    if kind == 'param':
        return ctx.param(tree[1])
    if kind == 'var':
        return ctx.var(tree[1], list(tree[2]))
    if kind == 'bound':
        name, count = binders[-tree[1]]
        return ctx.var(name, _bound_path(tree[2], count))
    if kind in ('add', 'sub', 'mul'):
        a, b = build(ctx, tree[1], binders), build(ctx, tree[2], binders)
        return a + b if kind == 'add' else a - b if kind == 'sub' else a * b
    if kind == 'neg':
        return -build(ctx, tree[1], binders)
    if kind == 'powk':
        return ctx.pow(build(ctx, tree[1], binders), tree[2])
    if kind == 'power':
        from marble_quantum._native import math
        base = tree[1] if isinstance(tree[1], int) else ctx.param(tree[1])
        return ctx.power(base, build(ctx, tree[2]))
    if kind == 'op':
        args = [build(ctx, a, binders) for a in tree[2]]
        return ctx.opaque(tree[1], args, 't' if tree[1] == 'lookup' else '')
    if kind in ('isum', 'iprod'):
        name = f'b{len(binders)}'
        body = build(ctx, tree[2], binders + ((name, len(tree[1])),))
        return ctx.bind(kind, name, list(tree[1]), body)
    raise AssertionError(kind)


def _bound_path(path, count):
    """A bound variable's path: none for a binder over one range, a component (1 if the tree gave none) otherwise."""
    if count == 1:
        return []
    return [min(path[0] if path else 1, count)]


# ---------------------------------------------------------------------------------------------- sympy

SYMBOLS = {name: sympy.Symbol(name, integer=True, nonnegative=True) for name in PARAMS}


def to_sympy(tree):
    kind = tree[0]
    if kind == 'int':
        return sympy.Integer(tree[1])
    if kind == 'param':
        return SYMBOLS[tree[1]]
    if kind in ('add', 'sub', 'mul'):
        a, b = to_sympy(tree[1]), to_sympy(tree[2])
        return a + b if kind == 'add' else a - b if kind == 'sub' else a * b
    if kind == 'neg':
        return -to_sympy(tree[1])
    if kind == 'powk':
        return to_sympy(tree[1]) ** tree[2]
    if kind == 'power':
        base = tree[1]
        exponent = to_sympy(tree[2])
        if isinstance(base, int):  # split into primes, as marble_math does (sympy's expand does not)
            out = sympy.Integer(1)
            for p, a in sympy.factorint(base).items():
                out *= sympy.Integer(p) ** (a * exponent)
            return out
        return SYMBOLS[base] ** exponent
    raise AssertionError(kind)


def expand(e):
    return sympy.expand(e, power_exp=True)


def poly_to_sympy(text):
    """marble_math's text of a polynomial in the parameters, read by sympy."""
    return sympy.sympify(text.replace('^', '**'), locals=dict(SYMBOLS))


# ---------------------------------------------------------------------------------------------- text form


def to_text(tree, binders=0):
    """The tree in marble_math's text syntax, as written (not canonical)."""
    kind = tree[0]
    if kind == 'int':
        return str(tree[1]) if tree[1] >= 0 else f'(-{-tree[1]})'
    if kind == 'param':
        return tree[1]
    if kind == 'var':
        return '$' + tree[1] + ''.join(f'.{k}' for k in tree[2])
    if kind == 'bound':
        raise ValueError('bound variables need their binder; use to_text on the binder')
    if kind in ('add', 'sub', 'mul'):
        op = {'add': ' + ', 'sub': ' - ', 'mul': ' * '}[kind]
        return f'({to_text(tree[1], binders)}{op}{to_text(tree[2], binders)})'
    if kind == 'neg':
        return f'(-{to_text(tree[1], binders)})'
    if kind == 'powk':
        return f'({to_text(tree[1], binders)})^{tree[2]}'
    if kind == 'power':
        return f'{tree[1]}^({to_text(tree[2])})'
    if kind == 'op':
        args = ', '.join(to_text(a, binders) for a in tree[2])
        return f'lookup[t]({args})' if tree[1] == 'lookup' else f'{tree[1]}({args})'
    if kind in ('isum', 'iprod'):
        body = _text_with_bound(tree[2], binders + 1, len(tree[1]), stack=[len(tree[1])])
        return f'{kind}[{", ".join(map(str, tree[1]))}]({body})'
    raise AssertionError(kind)


def _text_with_bound(tree, depth, count, stack):
    """A binder's body as text: bound variables become de Bruijn indices $k."""
    kind = tree[0]
    if kind == 'bound':
        components = stack[-tree[1]]
        path = _bound_path(tree[2], components)
        return f'${tree[1]}' + ''.join(f'.{k}' for k in path)
    if kind in ('isum', 'iprod'):
        body = _text_with_bound(tree[2], depth + 1, len(tree[1]), stack + [len(tree[1])])
        return f'{kind}[{", ".join(map(str, tree[1]))}]({body})'
    if kind in ('int', 'param', 'var', 'power'):
        return to_text(tree)
    if kind in ('add', 'sub', 'mul'):
        op = {'add': ' + ', 'sub': ' - ', 'mul': ' * '}[kind]
        return f'({_text_with_bound(tree[1], depth, count, stack)}{op}{_text_with_bound(tree[2], depth, count, stack)})'
    if kind == 'neg':
        return f'(-{_text_with_bound(tree[1], depth, count, stack)})'
    if kind == 'powk':
        return f'({_text_with_bound(tree[1], depth, count, stack)})^{tree[2]}'
    if kind == 'op':
        args = ', '.join(_text_with_bound(a, depth, count, stack) for a in tree[2])
        return f'lookup[t]({args})' if tree[1] == 'lookup' else f'{tree[1]}({args})'
    raise AssertionError(kind)


def table_lookup(name, index):
    assert name == 't'
    i = index[0]
    return TABLE[i] if 0 <= i < len(TABLE) else 0


def as_fraction(value):
    return value if isinstance(value, Fraction) else Fraction(value)
