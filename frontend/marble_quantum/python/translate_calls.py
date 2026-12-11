"""The translator's calls and loops (translate.py): the marble.* functions, `sum`, `math.prod` and
`marble.block_diag` of a generator, `Fraction(...)`, the `for` clauses of a comprehension and what they run over (an
index set: `range(N)` is `Range N`, `range(2 ** n)` `Qubits n`, `itertools.product(...)` a product), and a comprehension
as a matrix: a list of rows, a column `[e for i in t]`, a row `[[e for j in t]]`.
"""
from __future__ import annotations

import ast
import builtins
import fractions
import functools
import itertools
import math

from marble_quantum.diagnostics import MarbleError, error_at
from marble_quantum.python import advice
from marble_quantum.python import arrays as R
from marble_quantum.python import exact as X
from marble_quantum.python import names as N
from marble_quantum.python import numpy_models
from marble_quantum.python.translate_expressions import _FUNCTIONS, _is_int_constant
from marble_quantum.python.translated import Site, binary
from marble_quantum.python.values import is_fraction_text
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.printer import exact_decimal
from marble_quantum.syntax.traversal import call, iterative


class Calls:
    """Uses the Translator's expressions (translate_expressions.py), helpers and libraries."""

    # ------------------------------------------------------------ calls

    @iterative
    def called_helper(self, node, scope):
        """The helper a call calls, or None."""
        if not isinstance(node.func, (ast.Name, ast.Attribute)):
            return None
        if isinstance(node.func, ast.Attribute):
            return None
        t = yield call(self.expr, node.func, scope)
        return t.obj if t.form == 'helper' else None

    @iterative
    def e_Call(self, node, scope):
        from marble_quantum.python.translate import CONDITION, MATRIX, NUMBER, TUPLE
        f = node.func
        if isinstance(f, ast.Attribute):
            base = yield call(self.expr, f.value, scope)
            if base.form in ('library', 'self'):
                return (yield call(self.method_call, base, f.attr, node, scope))
            if base.form == 'table' and base.obj.name in self.array_tables:   # a module's numpy array
                base = self.table_array(base.obj, Site(self, f.value))
            if base.form == 'array':
                return (yield call(self.array_method, base, f.attr, node, scope))
            if f.attr == 'bit_count' and base.form in (NUMBER, CONDITION, TUPLE) and not node.args and \
                    not node.keywords:   # a loop variable's form is a tuple's: it may be one
                return self.bit_count(self.as_value(base, f.value).node, node, scope)
            if base.form == MATRIX and not node.keywords:
                made = yield call(self.matrix_method, base, f.attr, node, scope)
                if made is not None:
                    return made
            if base.form != 'object':
                raise self.not_read(node, write=advice.method_instead(node, self.text))
            if not hasattr(base.obj, f.attr):
                raise error_at('def', f'`{self.text(f.value)}` has no attribute `{f.attr}`', self.span(f))
            callee = self.from_object(getattr(base.obj, f.attr), f)
        else:
            callee = yield call(self.expr, f, scope)
        if callee.form == 'helper':
            return (yield call(self.helper_call, callee.obj, node, scope))
        if callee.form != 'object':
            raise error_at('type', f'`{self.text(f)}` is {self.described(callee)}, which is not called',
                           self.span(node))
        return (yield call(self.object_call, callee.obj, node, scope))

    @iterative
    def matrix_method(self, base, attr: str, node, scope):
        """numpy's methods of a matrix, as a program writes them: `A.conj()` (`A.conjugate()`) is
        `marble.conjugate(A)`, `A.transpose()` `marble.transpose(A)`, `A.dot(B)` `A @ B`; None for another."""
        from marble_quantum.python.translate import LIST, MATRIX
        span = self.span(node)
        if attr in ('conj', 'conjugate', 'transpose') and not node.args:
            fn = 'conj' if attr != 'transpose' else 'transpose'
            return self.translated(MATRIX, A.Builtin(fn, (base.node,), span=span))
        if attr == 'dot' and len(node.args) == 1 and not isinstance(node.args[0], ast.Starred):
            other = yield call(self.value, node.args[0], scope)
            if other.form == LIST:
                raise error_at('type', f'`{self.text(node)}` takes a matrix: wrap a list of rows in '
                                       f'`marble.Matrix(...)`', span)
            return binary(base, '@', other, Site(self, node))
        return None

    def bit_count(self, x: A.Expr, node, scope):
        """`x.bit_count()`: the sum of x's bits, `bit(x, k)` over the bits of x's range. MARBLE reads a bit only at a
        position inside its operand's range, so the number of bits must be exactly that range's."""
        span = self.span(node)
        made = self.bit_sum(x, span, scope)
        if made is None:
            raise error_at('type', f'`{self.text(node.func.value)}` has no number of bits that the program can read '
                                   f'off it (`.bit_count()` is read on a loop variable over `range(2 ** n)` or over a '
                                   f'literal range, and on `&` and `^` of two of one range): write the sum of its '
                                   f'bits, as `sum((x >> k) & 1 for k in range(width))`', span)
        return self.translated('number', made)

    def bit_sum(self, x: A.Expr, span, scope, ranges: dict | None = None):
        """The sum of x's bits, `bit(x, k)` over the bits of x's range (bit_width; `ranges` adds index variables'
        types, as an array's), or None where its width is not read off its form."""
        width = self.bit_width(x, scope, ranges)
        if width is None:
            return None
        if width == A.Num(0):
            return A.Num(0, span=span)
        k = self.fresh_name('k')
        self.bound.add(k)
        bit = A.Builtin('bit', (x, A.Name(k, span=span)), span=span)
        return A.SumE((A.Binder(k, A.TRange(width, span=span), span=span),), bit, span=span)

    def bit_width(self, x: A.Expr, scope, extra: dict | None = None) -> A.Expr | None:
        """The number of bits of x's range, where x's form gives it exactly: a literal's, a loop variable's
        (`range(2 ** n)` has n, `range(8)` has 3), a local name's value's, a bit's, and `&` and `^` of two operands of one
        width (of literal widths: the smaller, the larger). None for any other form."""
        widths: dict = {}
        defined = self.definitions()
        ranges = dict(extra or {})  # each loop variable's index set, by its MARBLE name
        while scope is not None:
            for b in scope.names.values():
                if b.kind == 'value' and b.index_type is not None and isinstance(b.node, A.Name):
                    ranges.setdefault(b.node.name, b.index_type)
            scope = scope.parent

        def of_range(size):  # a variable below `size`
            while isinstance(size, A.Name) and size.name in defined:
                size = defined[size.name]
            if isinstance(size, A.Num):
                return A.Num((size.value - 1).bit_length(), span=x.span) if size.value >= 1 else None
            if isinstance(size, A.BinOp) and size.op == '^' and size.left == A.Num(2):
                return size.right
            return None

        def step(e):
            if isinstance(e, A.Num):
                return A.Num(e.value.bit_length(), span=x.span) if e.value >= 0 else None
            if isinstance(e, A.Name):
                index_type = ranges.get(e.name)
                if isinstance(index_type, A.TQubits):
                    return index_type.size
                if isinstance(index_type, A.TRange):
                    return of_range(index_type.size)
                return widths.get(id(defined.get(e.name)))
            if isinstance(e, A.Bracket) or isinstance(e, A.Builtin) and e.fn in ('bit', 'parity'):
                return A.Num(1, span=x.span)
            if not (isinstance(e, A.BinOp) and e.op in ('&', 'xor')):
                return None
            left, right = widths.get(id(e.left)), widths.get(id(e.right))
            if left is None or right is None:
                return None
            if isinstance(left, A.Num) and isinstance(right, A.Num):
                return A.Num((min if e.op == '&' else max)(left.value, right.value), span=x.span)
            return left if left == right else None

        def children(e):
            if isinstance(e, A.Name):
                return (defined[e.name],) if e.name not in ranges and e.name in defined else ()
            return (e.left, e.right) if isinstance(e, A.BinOp) else ()
        for e in A.tree.postorder(children, x, widths):
            widths[id(e)] = step(e)
        return widths[id(x)]

    def definitions(self) -> dict:
        """The local values declared so far, by MARBLE name: what each name stands for."""
        return {d.name: d.body for d in self.decls if isinstance(d, A.DefDecl) and d.params is None}

    def called_object(self, func, scope):
        """The Python object a call's function names (`range`, a library class, `marble.require`, ...), or None where
        it names a helper, a library's method or no object."""
        if isinstance(func, ast.Attribute):
            base = self.expr(func.value, scope)
            return getattr(base.obj, func.attr, None) if base.form == 'object' else None
        if isinstance(func, ast.Name):
            named = self.expr(func, scope)
            return named.obj if named.form == 'object' else None
        return None

    @iterative
    def given_an_array(self, node, scope) -> bool:
        """Whether a call gives a numpy array of one or two axes as an argument (one that is read at all)."""
        for arg in list(node.args) + [k.value for k in node.keywords]:
            try:
                t = yield call(self.expr, arg.value if isinstance(arg, ast.Starred) else arg, scope)
            except MarbleError:
                continue
            if t.form == 'array' and t.ndim > 0:
                return True
        return False

    @iterative
    def arguments(self, node, scope, count: int | tuple, write: str | None = None, arrays: bool = False):
        """The values of a call's `count` arguments, read by position; another call is refused with `write`, or
        with the call as it is read. A numpy array is refused unless the function reads one (`arrays`)."""
        counts = count if isinstance(count, tuple) else (count,)
        if node.keywords or len(node.args) not in counts or any(isinstance(a, ast.Starred) for a in node.args):
            shape = '(a)' if max(counts) == 1 else '(a, b)'
            raise self.not_read(node, write=write or advice.by_position(node, self.text, shape))
        out = []
        for arg in node.args:
            value = yield call(self.value, arg, scope)
            if value.form == 'array' and not arrays:
                if value.ndim != 0:
                    raise R.unavailable(Site(self, node))
                value = self.as_value(R.scalar_value(value), arg)   # an entry read off an array: a number
            out.append(value)
        return out

    @iterative
    def object_call(self, obj, node, scope):
        from marble_quantum.python.translate import LIST, MATRIX, NUMBER, TUPLE
        span = self.span(node)
        if obj is builtins.sum or obj is math.prod:
            return (yield call(self.reduction, 'sum' if obj is builtins.sum else 'prod', node, scope))
        if obj is N.block_diag:
            return (yield call(self.reduction, 'dsum', node, scope))
        if obj is functools.reduce:
            return (yield call(self.reduce_call, node, scope))
        hit = numpy_models.found(obj)
        if hit is not None:
            return (yield call(self.numpy_call, hit, node, scope))
        complex_function = numpy_models.cmath_function(obj)
        if complex_function is not None:
            return (yield call(self.numpy_call, ('cmath.' + obj.__name__, complex_function), node, scope))
        function = next((name for f, name in _FUNCTIONS.items() if f is obj), None)
        if function is not None:
            (x,) = yield call(self.arguments, node, scope, 1, arrays=True)
            if x.form == 'array':   # marble.sqrt(a): of each entry, as numpy's
                return R.applied(Site(self, node), x, lambda e: A.Builtin(function, (e,), span=span))
            return self.translated('number' if x.form != MATRIX else MATRIX, A.Builtin(function, (x.node,), span=span))
        if obj is builtins.abs:
            (x,) = yield call(self.arguments, node, scope, 1, arrays=True)
            if x.form == 'array':   # abs(a): numpy's, of each entry
                return numpy_models.MODELS['abs'](Site(self, node), x)
            if x.form not in (NUMBER, TUPLE):   # a loop variable's form is a tuple's: it may be one
                raise error_at('type', f'`{self.text(node)}` takes a number', span)
            if self.can_be_integer(node.args[0], scope):  # an integer stays one: -x where x < 0
                negative = A.Compare('<', x.node, A.Num(0, span=span), span=span)
                return self.translated('number', A.If(negative, A.Neg(x.node, span=span), x.node, span=span))
            square = A.BinOp('*', x.node, A.Builtin('conj', (x.node,), span=span), span=span)   # a Number's modulus
            return self.translated('number', A.Builtin('sqrt', (square,), span=span))
        if obj is builtins.min or obj is builtins.max:
            if (yield call(self.given_an_array, node, scope)):
                raise R.unavailable(Site(self, node))
            if node.keywords or len(node.args) < 2 or any(isinstance(a, ast.Starred) for a in node.args):
                raise error_at('type', f'`{self.text(node)}` is not read: `{obj.__name__}` takes two or more numbers, '
                                       f'as `{obj.__name__}(i, j)`', span)
            best = None
            for arg in node.args:
                x = yield call(self.value, arg, scope)
                if x.form == 'array':
                    if x.ndim != 0:
                        raise R.unavailable(Site(self, node))
                    x = self.as_value(R.scalar_value(x), arg)
                if x.form not in (NUMBER, TUPLE):
                    raise error_at('type', f'`{self.text(arg)}` in `{self.text(node)}` is no number', self.span(arg))
                if best is None:
                    best = x.node
                else:   # Python keeps the first of two equal ones
                    keeps = A.Compare('<=' if obj is builtins.min else '>=', best, x.node, span=span)
                    best = A.If(keeps, best, x.node, span=span)
            return self.translated('number', best)
        if obj is builtins.len:
            if node.keywords or len(node.args) != 1:
                raise self.not_read(node, write=advice.by_position(node, self.text, '(t)'))
            t = yield call(self.expr, node.args[0], scope)
            if t.form == 'array':
                if t.ndim == 0:
                    raise R.unavailable(Site(self, node))
                return self.translated('number', t.shape[0])
            length = t.obj.shape[0] if t.form == 'table' else self.sequence_length(t)
            if length is None:
                raise error_at('type', f'`{self.text(node)}` is not read: `len` is read of a list or a tuple of '
                                       f'numbers the program names', span)
            return self.translated('number', A.Num(length, span=span))
        if obj is X.root_of_unity:
            x, m = yield call(self.arguments, node, scope, 2, arrays=True)
            if 'array' in (x.form, m.form):   # a phase for each entry
                return R.elementwise(Site(self, node), (x, m), lambda entries: A.Builtin(
                    'phase', tuple(R.as_number(e) for e in entries), span=span))
            return self.translated('number', A.Builtin('phase', (x.node, m.node), span=span))
        if obj is N.Matrix:
            if node.keywords or len(node.args) != 1 or isinstance(node.args[0], ast.Starred):
                raise self.not_read(node, write=advice.by_position(node, self.text, '([[1, 0], [0, -1]])') +
                                    ', one list of rows')
            rows = yield call(self.rows, node.args[0], scope)
            if rows.form == 'array':   # marble.Matrix(a): the array as MARBLE's matrix
                return self.as_matrix(rows, node)
            if rows.form not in (LIST, MATRIX):
                raise error_at('type', f'`marble.Matrix` takes a list of rows, as `[[1, 0], [0, -1]]` or `[[... for j '
                                       f'in range(N)] for i in range(N)]`', self.span(node))
            return self.translated(MATRIX, rows.node)
        if obj is N.kron:   # of two or more matrices, `kron(A, B, C)` the product of the three
            if node.keywords or len(node.args) < 2 or any(isinstance(a, ast.Starred) for a in node.args):
                raise self.not_read(node, write=f'`{self.text(node.func)}` takes two or more matrices: write '
                                                f'`{self.text(node.func)}(A, B)`')
            given = yield call(self.arguments, node, scope, len(node.args), arrays=True)
            factors = []
            for t in (self.as_matrix(t, node, vectors=False) for t in given):
                if t.form == LIST:
                    raise error_at('type', '`marble.kron` takes matrices: wrap a list of rows in `marble.Matrix(...)`',
                                   self.span(node))
                factors.extend(t.node.factors if isinstance(t.node, A.Kron) else (t.node,))
            return self.translated(MATRIX, A.Kron(tuple(factors), span=span))
        if obj is N.transpose or obj is N.conjugate_transpose:
            (a,) = yield call(self.arguments, node, scope, 1, arrays=True)
            a = self.as_matrix(a, node, vectors=False)
            if a.form == LIST:
                raise error_at('type', 'a matrix function takes a matrix: wrap a list of rows in `marble.Matrix(...)`',
                               self.span(node))
            made = A.Builtin('transpose', (a.node,), span=span) if obj is N.transpose else A.Adjoint(a.node, span=span)
            return self.translated(MATRIX, made)
        if obj is fractions.Fraction:
            return (yield call(self.fraction, node, scope))
        if obj is N.require:
            raise error_at('domain', 'MARBLE can only require a size to be at least a number: `marble.require(...)` is '
                                     'a statement at the top of the program\'s body', self.span(node))
        refused = self.numpy_refusal(obj, node)
        if refused is not None:
            raise refused
        if (yield call(self.given_an_array, node, scope)):   # a Python function given a numpy array: not read
            raise R.unavailable(Site(self, node))
        name = getattr(obj, '__name__', type(obj).__name__)
        write = advice.called_instead(obj, node, self.text)
        raise error_at('type', f'`{name}` cannot be called inside a @marble.program: {write or advice.IN_THE_LANGUAGE}',
                       self.span(node))

    @iterative
    def fraction(self, node, scope):
        """`Fraction(a, b)` is a / b; `Fraction(n)` and `Fraction("0.1")` a number, read exactly."""
        span = self.span(node)
        if node.keywords or not 1 <= len(node.args) <= 2:
            raise self.not_read(node, write=advice.by_position(node, self.text, '(a, b)'))
        if len(node.args) == 2:
            a, b = yield call(self.arguments, node, scope, 2)
            return self.translated('number', A.BinOp('/', a.node, b.node, span=span))
        arg = node.args[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float, str)) and type(arg.value) is not bool:
            try:
                if isinstance(arg.value, str):
                    if not is_fraction_text(arg.value):
                        raise ValueError(arg.value)
                    value = exact_decimal(arg.value, span, self.budget)
                else:
                    value = self.current_source.decimal(self.text(arg).replace('_', ''), span, self.budget)
            except (ValueError, ZeroDivisionError):
                raise error_at('type', f'`{self.text(node)}` is no number', self.span(node)) from None
            dec = A.Dec(abs(value), span=span)
            return self.translated('number', A.Neg(dec, span=span) if value < 0 else dec)
        raise self.not_read(node, write=f'a number in a program is exact: write `{self.text(arg)}`')

    # ------------------------------------------------------------ sums, products and direct sums

    @iterative
    def reduction(self, kind: str, node, scope):
        from marble_quantum.python.translate import LIST, MATRIX
        span = self.span(node)
        f = self.text(node.func)
        read = {'sum': f'write `{f}(f(k) for k in range(n))`, and a start value after the generator, by position, as '
                       f'`{f}((f(k) for k in range(n)), start)`',
                'prod': f'write `{f}(f(k) for k in range(n))`',
                'dsum': f'write the blocks as one family over an index: `{f}(M(a) for a in t)`, or for two blocks '
                        f'`A` and `B` of one shape `{f}((k == 0) * A + (k == 1) * B for k in range(2))`'}[kind]
        if node.keywords or not node.args or len(node.args) > (2 if kind == 'sum' else 1):
            raise self.not_read(node, write=read)
        if kind != 'dsum' and isinstance(node.args[0], (ast.List, ast.Tuple)):
            return (yield call(self.reduction_of_a_list, kind, node, scope))
        if not isinstance(node.args[0], ast.GeneratorExp):
            over = node.args[0]
            try:
                given = yield call(self.expr, over, scope)
            except MarbleError:
                given = None
            if given is not None and given.form == 'array':   # `sum(A)`: numpy's sum along an axis, not read so
                raise R.unavailable(Site(self, node))
            if isinstance(over, ast.Call) and isinstance(over.func, ast.Name) and over.func.id == 'range':
                write = f'write the generator out, `{f}(k for k in {self.text(over)})`'
            elif isinstance(over, ast.Name) and kind != 'dsum':
                write = f'write the generator out, `{f}({over.id}[k] for k in range(len({over.id})))`'
            elif isinstance(over, ast.ListComp):
                write = f'write the generator without its brackets, `{f}({self.text(over)[1:-1].strip()})`'
            else:
                write = read
            raise self.not_read(node, write=write)
        gen = node.args[0]
        binders, inner, kept = yield call(self.generators, gen.generators, scope, True)
        body = yield call(self.value, gen.elt, inner)
        if body.form == LIST:
            raise error_at('type', f'`{self.text(node)}` adds lists of rows, which Python concatenates: wrap them in '
                                   f'`marble.Matrix(...)` for matrix arithmetic', self.span(node))
        if body.form == 'array':   # numpy's sum of arrays: entry by entry
            if kind == 'dsum':
                raise R.unavailable(Site(self, node))
            made = R.reduced(Site(self, node), body, 'sum' if kind == 'sum' else 'prod', tuple(binders), kept)
            if kind == 'sum' and len(node.args) == 2:
                start = yield call(self.value, node.args[1], scope)
                made = binary(start, '+', made, Site(self, node))
            return made
        if kept is not None:  # a filter: a value it leaves out adds nothing, or multiplies by nothing
            if kind == 'dsum':
                raise self.filter_refusal(gen.generators)
            filtered = A.BinOp('*', A.Bracket(kept, span=kept.span), body.node, span=body.node.span) \
                if kind == 'sum' else A.If(kept, body.node, A.Num(1, span=span), span=body.node.span)
            body = self.translated(body.form, filtered)
        if kind == 'dsum':
            if len(binders) != 1:
                raise self.not_read(node, write='loop over one index set, as `for w in itertools.product(s, t)`, '
                                               'reading `w[0]` and `w[1]`')
            return self.translated(MATRIX, A.DSumE(binders[0], body.node, span=span))
        made = self.translated(body.form, (A.SumE if kind == 'sum' else A.ProdE)(tuple(binders), body.node, span=span))
        if kind == 'sum' and len(node.args) == 2:   # the start, then the sum (an array start: numpy's)
            start = yield call(self.value, node.args[1], scope)
            made = binary(start, '+', made, Site(self, node))
        return made

    @iterative
    def reduction_of_a_list(self, kind: str, node, scope):
        """`sum([a, b])` is a + b and `math.prod([a, b])` a * b (a tuple alike); `sum(items, start)` starts there."""
        from marble_quantum.python.translate import LIST, MATRIX
        span = self.span(node)
        items = node.args[0].elts
        if any(isinstance(e, ast.Starred) for e in items):
            raise self.not_read(node, write='write the items out, one by one')
        total = (yield call(self.value, node.args[1], scope)) if len(node.args) == 2 else None
        for item in items:
            x = yield call(self.value, item, scope)
            if LIST in (x.form, total.form if total else None):
                raise error_at('type', f'`{self.text(node)}` adds lists of rows, which Python concatenates: wrap them '
                                       f'in `marble.Matrix(...)` for matrix arithmetic', span)
            if total is None:
                total = x
            else:
                total = binary(total, '+' if kind == 'sum' else '*', x, Site(self, node))
        if total is None:
            what = 'add' if kind == 'sum' else 'multiply'
            raise error_at('type', f'`{self.text(node)}` has nothing to {what}: write the number it is, '
                                   f'{0 if kind == "sum" else 1}', span)
        return total

    def filter_refusal(self, generators):
        """The refusal of a comprehension's `if` where what it would leave out are rows, columns or blocks."""
        condition = next(c for gen in generators for c in gen.ifs)
        text = self.text(condition)
        return error_at('type', f'the filter `if {text}` would leave out rows or columns of the matrix, and the number '
                                f'left is not a size MARBLE can write: keep them as zeros with a 0/1 factor in the '
                                f'entry, as `({text}) * ...`', self.span(condition))

    @iterative
    def generators(self, generators, scope, filters: bool = False):
        """The binders of a comprehension's `for` clauses, and the scope that binds their variables. Where `filters`
        (a sum or a product), also the condition its `if`s keep a value by, None for none: each read where Python
        reads it, after its own clause's variable and before the next's. Elsewhere an `if` is refused."""
        from marble_quantum.python.translate import NUMBER, Binding, Scope, TUPLE
        inner = Scope(scope, 'comprehension')
        binders, kept = [], None
        for k, gen in enumerate(generators):
            if gen.is_async or not isinstance(gen.target, ast.Name):
                raise self.not_read(gen.target if not gen.is_async else gen.iter, write=None if gen.is_async else
                                    f'name one variable and read its components: `for w in {self.text(gen.iter)}` '
                                    f'with `w[0]`, `w[1]`')
            if gen.ifs and not filters:
                raise self.filter_refusal(generators)
            # Python reads the first iterable in the enclosing scope, the others where the earlier variables are bound
            t, start = yield call(self.loop_range, gen.iter, scope if k == 0 else inner)
            name = self.binder_name(gen.target.id, inner)
            span = self.span(gen.target)
            if start is None:
                bound = Binding('value', A.Name(name), TUPLE, integer=True, index_type=t)
            else:  # range(a, b): the variable is a + k, k over its b - a values
                bound = Binding('value', A.BinOp('+', start, A.Name(name, span=span), span=span), NUMBER, integer=True)
            self.rebind(inner, gen.target.id, bound)
            binders.append(A.Binder(name, t, span=span))
            for condition in gen.ifs:
                c = (yield call(self.condition, condition, inner)).node
                kept = c if kept is None else A.And(kept, c, span=c.span)
        return (binders, inner, kept) if filters else (binders, inner)

    @iterative
    def loop_range(self, node, scope):
        """What a `for` clause runs over, as a MARBLE type, and where it starts (None for 0): `range(a, b)` is the
        b - a values from a."""
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Lambda) and len(node.args) == 2 and \
                not node.keywords and not any(isinstance(a, ast.Starred) for a in node.args):
            callee = yield call(self.expr, node.func, scope)
            if callee.form == 'object' and callee.obj is builtins.range:
                start = yield call(self.scalar, node.args[0], scope, 'a range starts')
                stop = yield call(self.scalar, node.args[1], scope, 'a range stops')
                span = self.span(node)
                count = A.BinOp('-', stop.node, start.node, span=span)
                if isinstance(start.node, A.Neg) and isinstance(start.node.operand, A.Num):
                    # range(-2, 3): b + 2 values, a size as written (a negation is none)
                    c = start.node.operand.value
                    count = A.Num(stop.node.value + c, span=span) if isinstance(stop.node, A.Num) else \
                        A.BinOp('+', stop.node, A.Num(c, span=span), span=span)
                return A.TRange(count, span=span), start.node
        return (yield call(self.index_set, node, scope)), None

    @iterative
    def index_set(self, node, scope):
        """What a loop runs over, as a MARBLE type."""
        span = self.span(node)
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Lambda):
            callee = yield call(self.expr, node.func, scope)
            if callee.form == 'object' and callee.obj is builtins.range:
                if len(node.args) != 1 or node.keywords:
                    raise error_at('parse', f'`{self.text(node)}` is not read: a program reads `range(n)` and, in a '
                                            f'`for`, `range(a, b)`; for a step, write the value from a loop variable, '
                                            f'as `a + s * k for k in range(count)`', span)
                arg = node.args[0]
                if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Pow) and _is_int_constant(arg.left, 2):
                    size = yield call(self.scalar, arg.right, scope, 'a range\'s size is read')
                    return A.TQubits(size.node, span=span)
                size = yield call(self.scalar, arg, scope, 'a range\'s size is read')
                return A.TRange(size.node, span=span)
            if callee.form == 'object' and callee.obj is itertools.product:
                if node.keywords or not node.args:
                    repeat = node.keywords[0].value if len(node.keywords) == 1 and node.keywords[0].arg == 'repeat' \
                        else None
                    sets = ', '.join(self.text(a) for a in node.args)
                    if isinstance(repeat, ast.Constant) and type(repeat.value) is int and \
                            1 <= repeat.value <= 8 and sets:
                        write = f'write `{self.text(node.func)}({", ".join([sets] * repeat.value)})`'
                    else:
                        write = f'write each index set out, as `{self.text(node.func)}(range(a), range(b))`'
                    raise self.not_read(node, write=write)
                parts = []
                for arg in node.args:
                    parts.append((yield call(self.index_set, arg, scope)))
                return A.TProduct(tuple(parts), span=span)
        t = yield call(self.expr, node, scope)
        if t.form == 'indexset':
            return t.node
        if t.form == 'array' or t.form == 'table' and t.obj.name in self.array_tables:   # `for row in A`
            raise R.unavailable(Site(self, node))
        raise error_at('type', f'`{self.text(node)}` is {self.described(t)}, not an index set (a `range(...)`, a '
                               f'named index set or `itertools.product(...)`)', self.span(node))

    # ------------------------------------------------------------ comprehensions: matrices

    @iterative
    def e_ListComp(self, node, scope):
        from marble_quantum.python.translate import LIST
        span = self.span(node)
        if len(node.generators) != 1:
            loops = [f'for {self.text(g.target)} in {self.text(g.iter)}' for g in node.generators]
            nested = f'[{self.text(node.elt)} {loops[-1]}]'
            for loop in reversed(loops[:-1]):
                nested = f'[{nested} {loop}]'
            raise self.not_read(node, write=f'a list has one `for`: for a matrix nest them, `{nested}`; for a column '
                                            f'over pairs loop over `itertools.product(...)`')
        (row,), inner = yield call(self.generators, node.generators, scope)
        elt = node.elt
        if isinstance(elt, ast.ListComp) and len(elt.generators) == 1:
            (col,), innermost = yield call(self.generators, elt.generators, inner)
            body = yield call(self.scalar, elt.elt, innermost, 'a list\'s entry is read (numpy would make an array of '
                                                               'more axes)')
            return self.translated(LIST, A.Comprehension(body.node, row, col, span=span))
        rows_of_one = isinstance(elt, ast.List) and len(elt.elts) == 1   # [[e] for i in t]: numpy's (n, 1)
        if rows_of_one:
            elt = elt.elts[0]
        body = yield call(self.scalar, elt, inner, 'a list\'s entry is read (numpy would make an array of more axes)')
        unit = A.Binder(A.ROW_ALONE, A.TUnit(span=span), span=span)
        made = A.Comprehension(body.node, row, unit, span=span)
        return self.translated(LIST, made, 'column' if rows_of_one else None)

    @iterative
    def e_List(self, node, scope):
        """A row vector, `[[e for j in range(N)]]`, or a literal list of rows, `[[1, 0], [0, -1]]` (a flat literal
        list a column)."""
        from marble_quantum.python.translate import LIST, Scope
        span = self.span(node)
        if len(node.elts) == 1 and isinstance(node.elts[0], ast.ListComp) and len(node.elts[0].generators) == 1:
            comp = node.elts[0]
            unit = A.Binder(self.binder_name('u', Scope(scope, 'comprehension')), A.TUnit(span=span), span=span)
            (col,), inner = yield call(self.generators, comp.generators, scope)
            body = yield call(self.scalar, comp.elt, inner, 'a list\'s entry is read (numpy would make an array of '
                                                               'more axes)')
            return self.translated(LIST, A.Comprehension(body.node, unit, col, span=span))
        if any(isinstance(e, (ast.ListComp, ast.Starred)) for e in node.elts):
            raise self.not_read(node, write='write every row as a list of its entries, `[[1, 0], [0, -1]]`, or the '
                                            'whole matrix as one comprehension, `[[e for j in range(N)] for i in '
                                            'range(N)]`')
        return (yield call(self.literal_rows, node, scope))
