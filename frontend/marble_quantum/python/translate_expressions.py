"""The translator's expressions (translate.py): Python's expression syntax to MARBLE's surface AST, by form; calls
and loops are translate_calls.py's.

A condition used where a number is read becomes MARBLE's bracket `[c]`, as Python reads `(i == j) * x`; literals are
read from the source text (`0.1` is 1/10, `2j` is 2i), never from Python's values. `x.bit_count() % 2` is MARBLE's
parity and `(x >> k) & 1` its bit. On two conditions `&`, `|` and `^` are Python's logic on bools, MARBLE's `and`,
`or` and `!=`; on integers they are bit operations. Index sets (what a loop runs over) are MARBLE types: `range(N)` is `Range N`,
`range(2 ** n)` is `Qubits n`, `itertools.product(...)` a product.
"""
from __future__ import annotations

import ast
import fractions
import inspect
import math
import types
from dataclasses import replace
from decimal import Decimal

from marble_quantum.diagnostics import MarbleError, error_at
from marble_quantum.python import advice
from marble_quantum.python import arrays as R
from marble_quantum.python import exact as X
from marble_quantum.python import numpy_models
from marble_quantum.python.translated import Site, binary, translated
from marble_quantum.python.value_entry import entered
from marble_quantum.python.values import inexact_refusal
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.traversal import call, iterative

_OPS = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/', ast.FloorDiv: 'div', ast.Mod: 'mod', ast.MatMult: '@',
        ast.BitXor: 'xor', ast.BitAnd: '&', ast.RShift: '>>', ast.LShift: '<<', ast.Pow: '^'}
_PYTHON_OPS = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/', ast.FloorDiv: '//', ast.Mod: '%',
               ast.MatMult: '@', ast.BitXor: '^', ast.BitAnd: '&', ast.RShift: '>>', ast.LShift: '<<', ast.Pow: '**'}
# On two conditions (Python's bools) `&`, `|` and `^` are logic, as Python's `a and b`, `a or b` and `a != b` of
# two bools: the conditions' `and` and `or`, and `!=` of their brackets.
_LOGIC = {ast.BitAnd: lambda a, b, span: A.And(a, b, span=span),
          ast.BitOr: lambda a, b, span: A.Or(a, b, span=span),
          ast.BitXor: lambda a, b, span: A.Compare('!=', A.Bracket(a, span=span), A.Bracket(b, span=span), span=span)}
_COMPARE = {ast.Eq: '==', ast.NotEq: '!=', ast.Lt: '<', ast.LtE: '<=', ast.Gt: '>', ast.GtE: '>='}
_FUNCTIONS = {X.sqrt: 'sqrt', X.exp: 'exp', X.log: 'log', X.conjugate: 'conj'}
_MATH_FLOATS = {'pi': 'marble.pi', 'e': 'marble.exp(1)', 'tau': '2 * marble.pi', 'inf': None, 'nan': None}


def _is_int_constant(node, value=None) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int and (value is None or node.value == value)


def _is_bit_count(node) -> bool:
    """`x.bit_count()`."""
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'bit_count' and \
        not node.args and not node.keywords


class Expressions:
    """Uses the Translator's lookup, names and refusals (translate.py) and the statements' helpers and libraries
    (translate_statements.py)."""

    def translated(self, form, node=None, obj=None):
        return translated(form, node, obj)

    # ------------------------------------------------------------ entry points

    @iterative
    def expr(self, node, scope):
        method = getattr(self, 'e_' + type(node).__name__, None)
        if method is None:
            raise self.not_read(node)
        return (yield call(method, node, scope))

    @iterative
    def value(self, node, scope):
        """A value: a number (a condition as its bracket), a matrix, a list of rows or a tuple."""
        return self.as_value((yield call(self.expr, node, scope)), node)

    @iterative
    def scalar(self, node, scope, where: str = 'a number is read'):
        """A value where a number (or a matrix, a list, a tuple) is read: a numpy array of no axes (an entry read off
        one) is its number, any other array is refused. `where` says what the place reads."""
        t = yield call(self.value, node, scope)
        if t.form == 'array':
            if t.ndim != 0:
                raise R.unavailable(Site(self, node))
            return self.as_value(R.scalar_value(t), node)   # an entry read off an array, a sum of one: a number
        return t

    def as_value(self, t, node):
        from marble_quantum.python.translate import CONDITION, VALUE_FORMS
        if t.form == 'object' and numpy_models.is_numpy_object(t.obj):   # a numpy type or module where a value is read
            self.read_numpy = True
            raise R.unavailable(Site(self, node))
        if t.form == CONDITION:
            return self.translated('number', A.Bracket(t.node, span=self.span(node)))
        if t.form == 'array':
            return t
        if t.form == 'table' and t.obj.name in self.array_tables:   # a module's numpy array: numpy's meaning
            return self.table_array(t.obj, Site(self, node))
        if t.form not in VALUE_FORMS:
            advice = (f': wrap it in `marble.Matrix({self.text(node)})` to use it as a matrix, or read an entry by '
                      f'its subscripts') if t.form == 'table' else ''
            raise error_at('type', f'`{self.text(node)}` is {self.described(t)}, not a number or a matrix{advice}',
                           self.span(node))
        return t

    @iterative
    def rows(self, node, scope):
        """A value where a list of rows is read as a matrix (wrapped in `marble.Matrix(...)`, or returned): a table
        is the list of its rows there."""
        t = yield call(self.expr, node, scope)
        return self.table_matrix(t.obj, node, scope) if t.form == 'table' else self.as_value(t, node)

    @iterative
    def condition(self, node, scope):
        """A condition: a comparison, `and`, `or`, `not`, or a helper's call that returns one (expanded there)."""
        from marble_quantum.python.translate import CONDITION
        if isinstance(node, ast.Call):
            helper = yield call(self.called_helper, node, scope)
            if helper is not None:
                return (yield call(self.helper_inline, helper, node, scope))
        t = yield call(self.expr, node, scope)
        if t.form == 'array':
            if t.ndim != 0 or not t.boolean:
                raise R.unavailable(Site(self, node))
            t = R.scalar_value(t)   # a Bool read off an array
        if t.form != CONDITION:
            text = self.text(node)
            simple = isinstance(node, (ast.Name, ast.Constant, ast.Call, ast.Subscript, ast.Attribute))
            raise self.not_read(node, f'`{text}` as a condition',
                                f'write the comparison, `{text if simple else f"({text})"} != 0`')
        return t

    def described(self, t) -> str:
        return {'indexset': 'an index set', 'table': 'a table', 'library': 'a library', 'helper': 'a function',
                'object': f'`{getattr(t.obj, "__name__", type(t.obj).__name__)}`', 'method': 'a method'}.get(
            t.form, t.form)

    # ------------------------------------------------------------ atoms

    def e_Constant(self, node, scope):
        v, span = node.value, self.span(node)
        if type(v) is int:
            return self.translated('number', A.Num(v, span=span))
        if isinstance(v, (float, complex)):
            text = self.text(node).replace('_', '')
            if isinstance(v, float):
                return self.translated('number', A.Dec(self.current_source.decimal(text, span, self.budget), text, span=span))
            magnitude = text[:-1]
            if magnitude.isdigit():
                k = int(magnitude)
                return self.translated('number', A.ImLit(span=span) if k == 1 else
                              A.BinOp('*', A.Num(k, span=span), A.ImLit(span=span), span=span))
            value = self.current_source.decimal(magnitude, span, self.budget)
            return self.translated('number', A.BinOp('*', A.Dec(value, magnitude, span=span), A.ImLit(span=span),
                                                     span=span))
        raise self.not_read(node)

    def e_Name(self, node, scope):
        return self.used(self.lookup(node.id, node, scope), node)

    def used(self, binding, node):
        span = self.span(node)
        if binding.kind == 'value':
            n = binding.node
            if isinstance(n, A.Name):
                n = A.Name(n.name, span=span)
            return self.translated(binding.form, n, binding.obj if binding.form == 'list' else None)
        if binding.kind == 'indexset':
            n = binding.node
            return self.translated('indexset', A.TName(n.name, span=span) if isinstance(n, A.TName) else n)
        if binding.kind == 'object':
            return self.from_object(binding.obj, node)
        if binding.kind == 'array':
            return binding.obj
        return self.translated(binding.kind, obj=binding.obj)

    def from_object(self, value, node):
        """A Python object a name refers to: a number is its exact literal, a list a table, a range an index set, a
        function a helper; a module, a class or a marble name stays an object until it is used."""
        span = self.span(node)
        if value is X.pi:
            return self.translated('number', A.PiLit(span=span))
        if value is X.i:
            return self.translated('number', A.ImLit(span=span))
        made = numpy_models.constant(value)
        if made is not None:   # `np.pi`, `np.e`: exact, by identity
            return self.translated('number', replace(made, span=span))
        if isinstance(value, X.Exact):
            if value.free:
                raise error_at('type', f'`{self.text(node)}` is a symbol of a function given to `compile`',
                               self.span(node))
            return self.translated('number', entered(value, f'of `{self.text(node)}`', self.budget, span))
        if getattr(value, 'ndim', None) == 0 and hasattr(value, 'item') and not isinstance(value, type):
            value = value.item()   # a numpy scalar, or a numpy array of no axes: its Python number
        refusal = inexact_refusal(value, f'(read by the program as `{self.text(node)}`)')
        if refusal is not None:
            refusal.span = span
            raise refusal
        if type(value) is int or isinstance(value, (fractions.Fraction, Decimal)):
            return self.translated('number', entered(value, f'of `{self.text(node)}`', self.budget, span,
                                                     index=type(value) is int))
        if isinstance(value, (list, tuple, range)) or hasattr(value, 'tolist') and not isinstance(value, type):
            return self.used(self.module_value(value, node), node)
        if isinstance(value, types.FunctionType) and not value.__module__.startswith('marble_quantum.') and \
                not advice.known_function(value) and not numpy_models.is_numpy_object(value) and \
                numpy_models.found(value) is None:
            # numpy's functions are read by their models where they are called (numpy_models.py), never as helpers
            return self.translated('helper', obj=self.module_helper(value, node))
        return self.translated('object', obj=value)

    # ------------------------------------------------------------ attributes

    @iterative
    def e_Attribute(self, node, scope):
        base = yield call(self.expr, node.value, scope)
        attr = node.attr
        if base.form == 'object':
            owner = base.obj
            if owner is math and attr in _MATH_FLOATS and numpy_models.constant(getattr(owner, attr)) is None:
                exact = _MATH_FLOATS[attr]
                advice = f': write `{exact}`' if exact else ''
                raise error_at('type', f'`{self.text(node)}` is a float, not exact{advice}', self.span(node))
            if not hasattr(owner, attr):
                raise error_at('def', f'`{self.text(node.value)}` has no attribute `{attr}`', self.span(node))
            value = getattr(owner, attr)
            if numpy_models.is_numpy_object(owner) and numpy_models.constant(value) is None and value is not None \
                    and not callable(value) and not inspect.ismodule(value):   # `np.inf`, `np.nan`: not read
                # (`np.newaxis` is None, the axis `[:, None]` adds)
                self.read_numpy = True
                raise R.unavailable(Site(self, node))
            return self.from_object(value, node)
        if base.form in ('library', 'self'):
            return self.library_attribute(base, attr, node)
        if base.form == 'table' and base.obj.name in self.array_tables:   # a module's numpy array
            base = self.table_array(base.obj, Site(self, node.value))
        if base.form == 'array':
            return self.array_attribute(base, attr, node, scope)
        from marble_quantum.python.translate import LIST, MATRIX
        if attr == 'T' and base.form == MATRIX:   # numpy's transpose
            return self.translated(MATRIX, A.Builtin('transpose', (base.node,), span=self.span(node)))
        if attr == 'T' and base.form == LIST:
            raise error_at('type', f'`{self.text(node)}` reads `.T` of a list of rows, which Python lists have not: wrap '
                                   f'it in `marble.Matrix(...)`', self.span(node))
        raise self.not_read(node)

    # ------------------------------------------------------------ operators

    @iterative
    def e_BinOp(self, node, scope):
        from marble_quantum.python.translate import CONDITION
        op, span = type(node.op), self.span(node)
        left, right = node.left, node.right
        # the idioms of a number's bits; of a numpy array they are numpy's operators, read below
        if op in (ast.Mod, ast.BitAnd) and _is_int_constant(right, 2 if op is ast.Mod else 1) and _is_bit_count(left):
            x = yield call(self.value, left.func.value, scope)
            if x.form != 'array':
                return self.translated('number', A.Builtin('parity', (x.node,), span=span))
        if op is ast.BitAnd and _is_int_constant(right, 1) and isinstance(left, ast.BinOp) and \
                isinstance(left.op, ast.RShift):
            x = yield call(self.value, left.left, scope)
            k = yield call(self.value, left.right, scope)
            if 'array' not in (x.form, k.form):
                return self.translated('number', A.Builtin('bit', (x.node, k.node), span=span))
        if op is ast.Pow and _is_bit_count(right) and isinstance(left, ast.UnaryOp) and \
                isinstance(left.op, ast.USub) and _is_int_constant(left.operand, 1):
            # (-1) ** x.bit_count() reads only the count's parity
            x = yield call(self.value, right.func.value, scope)
            if x.form != 'array':
                sign = A.Neg(A.Num(1, span=self.span(left)), span=self.span(left))
                return self.translated('number', A.BinOp('^', sign, A.Builtin('parity', (x.node,),
                                                                              span=self.span(right)), span=span))
        if op not in _OPS and op is not ast.BitOr:
            raise self.not_read(node)
        a = yield call(self.expr, left, scope)
        b = yield call(self.expr, right, scope)
        if op in _LOGIC and a.form == CONDITION and b.form == CONDITION:
            return self.translated(CONDITION, _LOGIC[op](a.node, b.node, span))
        if 'array' in (a.form, b.form):   # a module's list beside a numpy array is an array, as numpy reads it
            a, b = (self.table_array(x.obj, Site(self, n)) if x.form == 'table' else x for x, n in ((a, left), (b, right)))
        a, b = self.as_value(a, left), self.as_value(b, right)
        return binary(a, '|' if op is ast.BitOr else _PYTHON_OPS[op], b, Site(self, node))

    @iterative
    def e_UnaryOp(self, node, scope):
        from marble_quantum.python.translate import CONDITION, LIST
        if isinstance(node.op, ast.Not):
            c = yield call(self.condition, node.operand, scope)
            return self.translated(CONDITION, A.Not(c.node, span=self.span(node)))
        if isinstance(node.op, (ast.USub, ast.UAdd, ast.Invert)):
            x = yield call(self.value, node.operand, scope)
            if x.form == 'array':
                at = Site(self, node)
                return x if isinstance(node.op, ast.UAdd) else R.negated(at, x) if isinstance(node.op, ast.USub) \
                    else R.inverted(at, x)
            if isinstance(node.op, ast.Invert):
                raise self.not_read(node)
            if x.form == LIST:
                raise error_at('type', f'`{self.text(node)}` negates a list of rows: wrap it in `marble.Matrix(...)` for '
                                       f'matrix arithmetic', self.span(node))
            if isinstance(node.op, ast.UAdd):
                return x
            return self.translated(x.form, A.Neg(x.node, span=self.span(node)))
        raise self.not_read(node)

    @iterative
    def e_BoolOp(self, node, scope):
        from marble_quantum.python.translate import CONDITION
        make = A.And if isinstance(node.op, ast.And) else A.Or
        word = 'and' if isinstance(node.op, ast.And) else 'or'
        operands = []
        for operand in node.values:
            try:
                operands.append((yield call(self.condition, operand, scope)).node)
            except MarbleError as err:
                if 'as a condition' not in err.message:
                    raise
                # `a or b` of numbers is a number: the first operand that is not 0 (`and`: the first that is)
                raise error_at('parse', f'`{self.text(node)}` takes `{word}` of a number, which Python reads as one of '
                                        f'its operands, not a condition: write the choice, as '
                                        f'`a if a != 0 else b` for `a or b` and `b if a != 0 else a` for `a and b`, '
                                        f'or compare each, as `(a != 0) {word} (b != 0)`', self.span(node)) from None
        acc = operands[0]
        for operand, right in zip(node.values[1:], operands[1:]):
            acc = make(acc, right, span=self.span(node.values[0]).to(self.span(operand)))
        return self.translated(CONDITION, acc)

    @iterative
    def e_Compare(self, node, scope):
        from marble_quantum.python.translate import CONDITION
        if any(type(op) not in _COMPARE for op in node.ops):
            raise self.not_read(node)
        # a chain `a < b <= c` is `a < b and b <= c`, each operand read once
        left = yield call(self.value, node.left, scope)
        out = None
        for op, written in zip(node.ops, node.comparators):
            right = yield call(self.value, written, scope)
            if 'matrix' in (left.form, right.form):
                raise error_at('type', f'`{self.text(node)}` compares marble.Matrix values, which a program does not '
                                       f'read: write `np.array({self.text(node.left)}) {_COMPARE[type(op)]} '
                                       f'np.array({self.text(written)})` for numpy\'s comparison of each entry',
                               self.span(node))
            if 'array' in (left.form, right.form):
                if len(node.ops) > 1:
                    raise R.unavailable(Site(self, node))
                return R.compare(Site(self, node), _COMPARE[type(op)], left, right)
            comparison = A.Compare(_COMPARE[type(op)], left.node, right.node, span=self.span(node))
            out = comparison if out is None else A.And(out, comparison, span=self.span(node))
            left = right
        return self.translated(CONDITION, out)

    @iterative
    def e_IfExp(self, node, scope):
        from marble_quantum.python.translate import MATRIX
        c = yield call(self.condition, node.test, scope)
        a = yield call(self.value, node.body, scope)
        b = yield call(self.value, node.orelse, scope)
        return self.choice(c, a, b, node)

    def choice(self, c, a, b, node):
        """Python's choice of `a` where the condition `c` holds and of `b` where it does not (`a if c else b`; a
        helper's `if c: return a` before `return b`), written at `node`: of numbers MARBLE's conditional, of which
        one branch is taken; of two conditions the condition `c and a or not c and b`; of matrices
        `(c) * A + (not c) * B`, equal under MARBLE's total arithmetic, since MARBLE's conditional takes numbers."""
        from marble_quantum.python.translate import CONDITION, LIST, MATRIX
        span = self.span(node)
        if a.form == CONDITION and b.form == CONDITION:
            taken = A.And(c.node, a.node, span=span)
            return self.translated(CONDITION, A.Or(taken, A.And(A.Not(c.node, span=span), b.node, span=span), span=span))
        a, b = (self.as_value(R.scalar_value(x) if x.form == 'array' and x.ndim == 0 else x, node) for x in (a, b))
        if 'array' in (a.form, b.form):   # Python picks one array whole: entry by entry where they are alike
            at = Site(self, node)
            arrays = [R.from_value(at, x) for x in (a, b)]
            alike = None not in arrays and arrays[0].ndim == arrays[1].ndim and \
                arrays[0].boolean == arrays[1].boolean and \
                all(self.same_size(x, y) for x, y in zip(arrays[0].shape, arrays[1].shape))
            if not alike:
                raise R.unavailable(at)
            return numpy_models.where(at, c, *arrays)
        if LIST in (a.form, b.form):
            shown = f'`{self.text(node)}` chooses' if isinstance(node, ast.IfExp) else \
                f'the `if {self.text(node)}` chooses'
            raise error_at('type', f'{shown} between lists of rows: wrap each in `marble.Matrix(...)`', span)
        if MATRIX in (a.form, b.form):
            kept = A.BinOp('*', A.Bracket(c.node, span=span), a.node, span=span)
            other = A.BinOp('*', A.Bracket(A.Not(c.node, span=span), span=span), b.node, span=span)
            return self.translated(MATRIX, A.BinOp('+', kept, other, span=span))
        return self.translated('number', A.If(c.node, a.node, b.node, span=span))

    @iterative
    def e_Tuple(self, node, scope):
        from marble_quantum.python.translate import TUPLE
        values = []
        for element in node.elts:
            values.append((yield call(self.value, element, scope)))
        if any(v.form == 'array' for v in values):
            raise R.unavailable(Site(self, node))
        return self.translated(TUPLE, A.Tuple(tuple(v.node for v in values), span=self.span(node)))
