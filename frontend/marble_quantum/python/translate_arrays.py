"""The translator's numpy (translate.py): a numpy function's call by its model (numpy_models.py), an array's attributes,
methods and subscripts, and the proofs they need: that two lengths are equal (the size check's own canonical forms),
and that a position read is inside the array (numpy raises IndexError outside it). Anything else of numpy is refused
with the translation's one statement (arrays.unavailable).
"""
from __future__ import annotations

import ast

from marble_quantum.diagnostics import MarbleError
from marble_quantum.python import arrays as R
from marble_quantum.python import names as N
from marble_quantum.python import numpy_models as M
from marble_quantum.python.translated import Site, Translated, TranslatedNumber, matrix
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.traversal import call, iterative


def written_list(node):
    """The items of a list written out, as Python makes it: a literal list or tuple, lists joined by `+`, a list
    repeated by a literal count (`[A] * 3`); None for any other expression. Each part's list is made after its parts'
    (a stack, not recursion)."""
    made: dict = {}
    pending = [(node, False)]
    while pending:
        part, ready = pending.pop()
        if isinstance(part, (ast.List, ast.Tuple)) and not any(isinstance(e, ast.Starred) for e in part.elts):
            made[id(part)] = list(part.elts)
        elif isinstance(part, ast.BinOp) and isinstance(part.op, ast.Add):
            if not ready:
                pending.extend(((part, True), (part.right, False), (part.left, False)))
                continue
            left, right = made.get(id(part.left)), made.get(id(part.right))
            made[id(part)] = None if left is None or right is None else left + right
        elif isinstance(part, ast.BinOp) and isinstance(part.op, ast.Mult):
            listed, count = (part.left, part.right) if isinstance(part.right, ast.Constant) else (part.right, part.left)
            if not (isinstance(count, ast.Constant) and type(count.value) is int):
                made[id(part)] = None
                continue
            if not ready:
                pending.extend(((part, True), (listed, False)))
                continue
            inner = made.get(id(listed))
            made[id(part)] = None if inner is None else inner * max(count.value, 0)
        else:
            made[id(part)] = None
    return made.get(id(node))


def written_length(node) -> int | None:
    """The length of the list `written_list` makes of `node`, counted without making it (`[A] * 10 ** 9` is not
    built to be counted); None where it makes none."""
    lengths: dict = {}
    pending = [(node, False)]
    while pending:
        part, ready = pending.pop()
        if isinstance(part, (ast.List, ast.Tuple)) and not any(isinstance(e, ast.Starred) for e in part.elts):
            lengths[id(part)] = len(part.elts)
        elif isinstance(part, ast.BinOp) and isinstance(part.op, (ast.Add, ast.Mult)):
            if isinstance(part.op, ast.Mult):
                listed, count = (part.left, part.right) if isinstance(part.right, ast.Constant) else \
                    (part.right, part.left)
                if not (isinstance(count, ast.Constant) and type(count.value) is int):
                    lengths[id(part)] = None
                    continue
                children = (listed,)
            else:
                children = (part.left, part.right)
            if not ready:
                pending.append((part, True))
                pending.extend((c, False) for c in children)
                continue
            known = [lengths.get(id(c)) for c in children]
            if None in known:
                lengths[id(part)] = None
            else:
                lengths[id(part)] = known[0] * max(count.value, 0) if isinstance(part.op, ast.Mult) else sum(known)
        else:
            lengths[id(part)] = None
    return lengths.get(id(node))


def sequences_depth(model, parameter: str) -> int:
    """How deep a model's sequence parameter nests: np.block's lists of rows of blocks are two levels."""
    return getattr(model, 'depths', {}).get(parameter, 1)


class Arrays:
    """Uses the Translator's expressions, tables and names."""

    # ------------------------------------------------------------ proofs

    def sizes_of(self, *lengths):
        """Lengths as the size check's canonical sizes, in one world, once the program's local names are written out
        (`N * N` and `2^(2 * n)` where `N = 2 ** n`); None where one is no size."""
        from marble_quantum.types.size_world import World
        from marble_quantum.types.sizes import to_size
        defined = self.definitions()
        sizes = {i.marble for i in self.program._signature.inputs if i.kind is N.SIZE}

        def written_out(e):
            for _ in range(len(defined) + 1):
                used = {n.name for n in A.walk(e) if isinstance(n, A.Name) and n.name in defined}
                if not used:
                    return e
                e = self.writer.substitute(e, {name: defined[name] for name in used})
            return e
        world = World()
        try:
            return [to_size(written_out(x), lambda n: 'param' if n in sizes else None, world=world).size
                    for x in lengths]
        except MarbleError:
            return None

    def same_size(self, x, y) -> bool:
        """Whether two lengths are equal: written alike, or equal as sizes."""
        from marble_quantum.types.sizes import sizes_equal
        if x == y:
            return True
        found = self.sizes_of(x, y)
        return found is not None and sizes_equal(*found)

    def at_most(self, x, y) -> bool:
        """Whether the length x is proved at most y, for every size the program allows."""
        from marble_quantum.types.decide import Decider
        found = self.sizes_of(x, y)
        if found is None:
            return False
        minima = {self.program._signature.input(name).marble: least
                  for name, (least, _) in self.program._signature.minima.items()}
        return Decider.with_minima(minima, found[0].world).less_equal(found[0], found[1]) is True

    def proved_index(self, written, value, size, at: Site):
        """The position `value` (written as `written`) read along an axis of `size` entries, proved inside it: a literal
        (counted from the end where negative), a loop variable over a range no longer than the axis, `x % N` on N
        positions, or a size proved below the length."""
        n = value.node
        literal = R.literal_int(n)
        if literal is not None and isinstance(size, A.Num):
            if -size.value <= literal < size.value:
                return A.Num(literal % size.value)
        elif literal is not None and literal < 0 and self.at_most(A.Num(-literal), size):
            return A.BinOp('-', size, A.Num(-literal))   # counted from the end, as numpy counts it
        elif isinstance(written, ast.Name) and self.lookup(written.id, written, at.scope).index_type is not None:
            length = R.type_length(self.lookup(written.id, written, at.scope).index_type)
            if length is not None and (self.same_size(length, size) or self.at_most(length, size)):
                return n
        elif isinstance(n, A.BinOp) and n.op == 'mod' and self.same_size(n.right, size):
            return n
        elif self.at_most(A.Num(0), n) and self.at_most(A.BinOp('+', n, A.Num(1)), size):
            return n
        raise R.unavailable(at, 'domain')

    # ------------------------------------------------------------ tables and matrices

    def table_array(self, info, at: Site) -> R.TranslatedArray:
        """A module's list or integer array read as numpy reads it: its entry at each position (a bool array's a
        condition)."""
        self.read_numpy = True
        if info.dims > 2:
            raise R.unavailable(at)
        names = R.placeholders(info.dims)
        checks = [lambda width, size=size: size <= width for size in info.shape]
        entry = self.table_entry(info, [A.Name(n) for n in names], checks, at.span)
        if self.array_tables.get(info.name):
            entry = A.Compare('!=', entry, A.Num(0))
        return R.TranslatedArray('array', shape=tuple(A.Num(s) for s in info.shape), names=names, entry=entry)

    def as_matrix(self, t, node, vectors: bool = True):
        """A value where a marble.* matrix function reads a matrix: an array is closed into its MARBLE matrix, a vector
        as a column (`vectors`), or refused."""
        if isinstance(t, R.TranslatedArray):
            at = Site(self, node)
            if t.ndim == 1 and not vectors:
                raise R.unavailable(at)
            return matrix(R.close(at, t))
        return t

    # ------------------------------------------------------------ numpy's functions

    @iterative
    def model_argument(self, node, scope):
        """An argument of a numpy function: a value, or a Python object written as a literal (None, a string, a bool)
        or named (a dtype)."""
        if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, (str, bool))):
            return Translated('object', obj=node.value)
        return (yield call(self.expr, node, scope))

    @iterative
    def sequence_argument(self, node, scope, depth: int):
        """A literal list (or tuple) given where a function takes a sequence of arrays: a Python list of the values,
        nested lists read as nested sequences down to `depth` levels."""
        out = []
        for element in node.elts:
            if isinstance(element, ast.Starred):
                raise R.unavailable(self.site(node, scope))
            if depth > 1 and isinstance(element, (ast.List, ast.Tuple)):
                out.append((yield call(self.sequence_argument, element, scope, depth - 1)))
            else:
                out.append((yield call(self.model_argument, element, scope)))
        return out

    @iterative
    def numpy_call(self, hit, node, scope):
        """A numpy (or scipy) function called: its syntax bound to the model's signature, which is the function's own,
        each argument then read (a literal list where it takes a sequence of arrays, as that sequence). An argument
        the model does not read does not bind: refused."""
        import inspect
        name, model = hit
        at = self.site(node, scope)
        self.read_numpy = True
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            raise R.unavailable(at)
        signature = inspect.signature(model)
        try:
            bound = signature.bind(at, *node.args, **{k.arg: k.value for k in node.keywords})
        except TypeError:
            raise R.unavailable(at) from None
        sequences = getattr(model, 'sequences', frozenset())
        args, kwargs = [], {}
        for parameter in list(signature.parameters.values())[1:]:
            if parameter.name not in bound.arguments:
                continue
            given = bound.arguments[parameter.name]
            if parameter.name in sequences and isinstance(given, (ast.List, ast.Tuple)):
                value = yield call(self.sequence_argument, given, scope, sequences_depth(model, parameter.name))
            else:
                value = yield call(self.model_argument, given, scope)
            if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
                args.append(value)
            else:
                kwargs[parameter.name] = value   # by name: a parameter left at its default leaves no gap
        return model(at, *args, **kwargs)

    def numpy_unpacked(self, stmt, scope) -> None:
        """`i, j = np.indices(...)`: names bound to the parts of what a numpy function returns, refused with the
        translation's statement (a program binds one name a line, and the translation reads no tuple of arrays)."""
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and
                isinstance(stmt.targets[0], (ast.Tuple, ast.List)) and isinstance(stmt.value, ast.Call)):
            return
        try:
            obj = self.called_object(stmt.value.func, scope)
        except MarbleError:
            return
        if obj is not None and M.is_numpy_object(obj):
            self.read_numpy = True
            raise R.unavailable(self.site(stmt.value, scope))

    def site(self, node, scope) -> Site:
        out = Site(self, node)
        out.scope = scope
        return out

    def numpy_refusal(self, obj, node):
        """A numpy or scipy function the translation does not read: refused with its one statement."""
        if M.is_numpy_object(obj):
            self.read_numpy = True
            return R.unavailable(Site(self, node))
        return None

    # ------------------------------------------------------------ an array's attributes and methods

    def array_attribute(self, base, attr: str, node, scope):
        at = self.site(node, scope)
        if attr == 'T':
            return R.transposed(at, base)
        raise R.unavailable(at)

    @iterative
    def array_method(self, base, attr: str, node, scope):
        at = self.site(node, scope)
        if attr != 'sum' or any(isinstance(a, ast.Starred) for a in node.args) or \
                any(k.arg is None for k in node.keywords):
            raise R.unavailable(at)
        args = []
        for arg in node.args:
            args.append((yield call(self.model_argument, arg, scope)))
        kwargs = {}
        for keyword in node.keywords:
            kwargs[keyword.arg] = yield call(self.model_argument, keyword.value, scope)
        return M.call(at, lambda at, axis=None, dtype=None: M.total(at, base, axis, dtype), args, kwargs)

    # ------------------------------------------------------------ subscripts

    @iterative
    def array_subscript(self, t, levels, scope):
        """`a[...]` read level by level (`a[i][j]` and `a[i, j]`): each item a position, `:` or `None`; a Python tuple
        of positions is one position for each axis, as Python reads it."""
        for level in levels:
            at = self.site(level, scope)
            if not isinstance(t, R.TranslatedArray):
                raise R.unavailable(at)
            t = R.opened(at, t)
            written = list(level.slice.elts) if isinstance(level.slice, ast.Tuple) else [level.slice]
            values = []
            for item in written:
                if isinstance(item, ast.Slice):
                    if item.lower is not None or item.upper is not None or item.step is not None:
                        raise R.unavailable(at)
                    values.append((item, 'all'))
                elif isinstance(item, ast.Constant) and item.value is None:
                    values.append((item, 'new'))
                else:
                    value = yield call(self.expr, item, scope)
                    if value.form == 'object' and value.obj is None:
                        values.append((item, 'new'))
                    elif value.form == 'table' and self.python_tuple(value) is not None:
                        values.extend((item, TranslatedNumber('number', x)) for x in self.python_tuple(value))
                    else:
                        values.append((item, value))
            items, axis = [], 0
            for item, value in values:
                if isinstance(value, str):
                    items.append((value,))
                    axis += value == 'all'
                    continue
                if not isinstance(value, TranslatedNumber) or isinstance(value.node, A.Tuple) or axis >= t.ndim:
                    raise R.unavailable(at)
                items.append(('index', self.proved_index(item, value, t.shape[axis], at)))
                axis += 1
            t = R.subscript(at, t, items)
        return t

    def python_tuple(self, t):
        """The entries of a module's tuple of whole numbers read as an index (`M[P]` with `P = (2, 0)`), as MARBLE
        numbers; None for a list, or any other table."""
        value = next((v for v, b in self.module_objects.values() if isinstance(b.obj, type(t.obj)) and b.obj is t.obj),
                     None)
        if not isinstance(value, tuple) or not all(type(x) is int for x in value):
            return None
        return [A.Num(x) if x >= 0 else A.Neg(A.Num(-x)) for x in value]

    # ------------------------------------------------------------ functools.reduce over a list

    @iterative
    def reduce_call(self, node, scope):
        """`functools.reduce(np.kron, [A, B, C])`: a numpy function of two arguments applied along a written list,
        from the left (from `initial` where given)."""
        at = self.site(node, scope)
        f = (yield call(self.expr, node.args[0], scope)) if node.args else None
        hit = M.found(f.obj) if f is not None and f.form == 'object' else None
        numpy = hit is not None or f is not None and f.form == 'object' and M.is_numpy_object(f.obj)
        length = written_length(node.args[1]) if 2 <= len(node.args) <= 3 else None
        if length is not None:
            R.repeated(at, length)   # before the list is made
        elements = written_list(node.args[1]) if 2 <= len(node.args) <= 3 else None
        if numpy and (hit is None or node.keywords or elements is None):
            self.read_numpy = True
            raise R.unavailable(at)
        if node.keywords or elements is None:
            raise at.refused(f'`{self.text(node)}` is read as `functools.reduce(f, [a, b, ...])`, f a numpy function '
                             f'of two arguments and the list written out (lists joined by `+` and repeated by a '
                             f'literal count, as `[Z] * 2 + [X]`, are written out)')
        if hit is None:
            raise at.refused(f'`{self.text(node)}` reduces with `{self.text(node.args[0])}`: a program reduces with a '
                             f'numpy function of two arguments, as `np.kron` or `np.matmul`')
        items, read = [], {}
        for element in elements:   # `[A] * K` is K references to one element: read once
            if id(element) not in read:
                read[id(element)] = yield call(self.model_argument, element, scope)
            items.append(read[id(element)])
        if len(node.args) == 3:
            items.insert(0, (yield call(self.model_argument, node.args[2], scope)))
        if not items:
            raise R.unavailable(at)
        if hit[1] is M.MODELS.get('kron') and len(items) > 1:   # one Kronecker product of all, built once
            return R.kron(at, *(M.array(at, x) for x in items))
        out = items[0]
        for item in items[1:]:
            out = M.call(at, hit[1], [out, item], {})
        return out
