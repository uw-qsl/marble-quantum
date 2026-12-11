"""numpy arrays in a program, translated to the MARBLE form of what the spelling means (tutorials/README.md lists the
spellings read). numpy is never imitated: where its result is shaped by its implementation (one flat block of memory,
fixed-width machine numbers), the translation follows the meaning. Anything else is refused with one statement
(`unavailable`): the translation is incomplete by design, and never gives a matrix other than the one a spelling means.

An array is its shape (one or two axes, each a MARBLE size) and either
- an entry formula over index variables, one for each axis (an open array: `np.eye(N, k=1)` is `[j == i + 1]` over
  i, j); elementwise operators, broadcasting, `np.roll`, `np.where`, `np.diag`, `np.outer` and reading an entry
  compose formulas, so that a sum of such arrays is one comprehension, the hand-written program; or
- a matrix expression of MARBLE's own operators (a structural array: `@`, `np.kron`, `np.block`, a transpose of one),
  kept as written.

An entry is a Bool where it is a comparison (or `and`, `or`, `not` of comparisons), else a number; MARBLE's checker
types the rest (Index or Value). numpy's dtypes, scalar types and casting rules are not modelled.

A Kronecker product's and a block matrix's axes are pairs of indices: numpy numbers their rows in one flat range because
its memory is flat, while what the spelling means is the product of two index sets. So a Kronecker product combines with
Kronecker products of the same split, and with arrays that read their indices only through `==` and `!=` (an identity,
a zero, a constant), which take its pairs; anything that would read its rows by their flat position is refused.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

from marble_quantum.diagnostics import MarbleError, error_at, refusal
from marble_quantum.python.translated import (MARBLE_OPS, Site, Translated, TranslatedCondition, TranslatedMatrix,
                                      TranslatedNumber, TranslatedRows, number)
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.traversal import call, iterative

STATEMENT = ('this numpy translation is not available. Write the program directly in a `.mb` file, or file a bug '
             'asking for this numpy spelling to be supported.')
_placeholder_numbers = itertools.count()


def unavailable(at: Site, code: str = 'type') -> MarbleError:
    """The one refusal of the numpy translation: what is written, and the statement."""
    return error_at(code, f'`{at.text}`: {STATEMENT}', at.span)


def literal_int(node) -> int | None:
    """A whole number written as MARBLE's node (`3`, `-1` as the negation of 1), or None."""
    if isinstance(node, A.Num):
        return node.value
    if isinstance(node, A.Neg) and isinstance(node.operand, A.Num):
        return -node.operand.value
    return None


def is_condition(node) -> bool:
    return isinstance(node, (A.Compare, A.And, A.Or, A.Not))


def placeholders(count: int) -> tuple:
    """Index variables no program can spell (`#3`), replaced by fresh names where the array is closed."""
    return tuple(f'#{next(_placeholder_numbers)}' for _ in range(count))


@dataclass(frozen=True)
class TranslatedArray(Translated):
    """A numpy array (see the module's text). `node` is a structural array's matrix expression, None for an open one."""
    shape: tuple = ()     # each axis's length, a MARBLE size expression
    names: tuple = ()     # an open array's index variables, one for each axis
    entry: object = None  # an open array's entry at `names`: a condition (a Bool) or a number
    types: tuple = ()     # each axis's index type where it is not `Range` of its length; () for all of them
    mask: bool = False    # an array of conditions whose entries are written as numbers 0 or 1 (a Kronecker product
    #                       of masks, np.where of masks): it is a mask, though its entry is not a condition

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def is_open(self) -> bool:
        return self.node is None

    @property
    def boolean(self) -> bool:
        """Whether the array is a mask, each entry whether something holds: its entry is a condition, or it says so
        (`mask`), its entries 0 or 1. Every operation that makes a mask does one or the other."""
        return self.mask or self.is_open and is_condition(self.entry)

    def operate(self, op, other, at):
        return arithmetic(at, op, self, other)

    def operate_reflected(self, op, other, at):
        return arithmetic(at, op, other, self)


def open_array(shape, entry_of, types: tuple = ()) -> TranslatedArray:
    """The open array whose entry at index variables v is `entry_of(*v)` (Names)."""
    names = placeholders(len(shape))
    return TranslatedArray('array', shape=tuple(shape), names=names, entry=entry_of(*(A.Name(n) for n in names)),
                           types=tuple(types))


def structural(node, shape, types: tuple, mask: bool = False) -> TranslatedArray:
    """A structural array: a matrix expression, which the compiler reads as a graph (only formulas are written out as
    text), so it is not held to the text_size limit; a program builds a few nodes of it a line."""
    return TranslatedArray('array', node, shape=tuple(shape), types=tuple(types), mask=mask)


def scalar_value(a: TranslatedArray) -> Translated:
    """An array of no axes (an entry read, a sum over every axis) where a number is read: its condition or number."""
    return TranslatedCondition('condition', as_condition(a.entry)) if a.boolean else number(a.entry)


# ---------------------------------------------------------------- index types and sizes

def is_one(size) -> bool:
    return isinstance(size, A.Num) and size.value == 1


def length_type(size):
    """The index type of an axis of this length: `Range length`, written `Qubits e` for a length 2^e."""
    if isinstance(size, A.BinOp) and size.op == '^' and size.left == A.Num(2):
        return A.TQubits(size.right)
    return A.TRange(size)


def type_length(t):
    """The number of values of an index type, a size expression; None for a type named elsewhere."""
    if isinstance(t, A.TRange):
        return t.size
    if isinstance(t, A.TQubits):
        return A.BinOp('^', A.Num(2), t.size)
    if isinstance(t, A.TUnit):
        return A.Num(1)
    if isinstance(t, A.TProduct):
        lengths = [type_length(c) for c in t.components]
        if None in lengths:
            return None
        out = lengths[0]
        for x in lengths[1:]:
            out = A.BinOp('*', out, x)
        return out
    return None


def axis_type(a: TranslatedArray, k: int):
    return a.types[k] if a.types else length_type(a.shape[k])


def axis_types(a: TranslatedArray) -> tuple:
    return tuple(axis_type(a, k) for k in range(a.ndim))


def has_pairs(a: TranslatedArray) -> bool:
    return any(isinstance(t, A.TProduct) for t in axis_types(a))


def product_type(first, second):
    """The index type of a Kronecker product's axis: the pairs of its factors' (a product's components flattened)."""
    parts = []
    for t in (first, second):
        parts.extend(t.components if isinstance(t, A.TProduct) else (t,))
    return A.TProduct(tuple(parts))


def kept_types(types: tuple) -> tuple:
    """The axes' types, () where each is `Range` of its length (written as numpy's own would be)."""
    return () if all(isinstance(t, (A.TRange, A.TQubits)) for t in types) else tuple(types)


# ---------------------------------------------------------------- entries

def as_number(entry):
    """An entry read as a number: a condition is its bracket."""
    return A.Bracket(entry) if is_condition(entry) else entry


def as_condition(entry):
    """An entry read as a condition: a number's truth is that it is not 0."""
    return entry if is_condition(entry) else A.Compare('!=', entry, A.Num(0))


def entry_at(at: Site, a: TranslatedArray, indices) -> object:
    """An array's entry at these index expressions, one for each axis (a structural array's written out, opened)."""
    a = opened(at, a)
    # an index variable read as itself is no change: left out, so that only what is moved is rewritten
    mapping = {n: i for n, i in zip(a.names, indices) if not (isinstance(i, A.Name) and i.name == n)}
    return at.translator.writer.substitute(a.entry, mapping) if mapping else a.entry


def related_axes(at: Site, a: TranslatedArray) -> set | None:
    """The pairs of axes an open array reads its index variables by, as `x == y` or `x != y` of two of them (an
    identity; none for ones and zeros); None where it reads one otherwise, or is structural. Such an array's entries are
    the same whatever storage its axes take, if the axes it relates are stored alike."""
    if not a.is_open:
        return None
    pairs, bare = _reads(at, a.entry)
    axis = {name: k for k, name in enumerate(a.names)}
    if any(name in axis for name in bare):
        return None
    return {frozenset(axis[n] for n in pair) for pair in pairs if all(n in axis for n in pair)}


def _reads(at: Site, root):
    """The pairs of placeholder index variables a formula compares by `==` or `!=`, and those it reads any other way.
    Remembered for each node read (an array's entry is a node of the arrays made from it), so that a chain of
    operations reads each node once."""
    known = at.translator.__dict__.setdefault('_array_reads', {})
    pending = [(root, False)]
    while pending:
        node, ready = pending.pop()
        if id(node) in known:
            continue
        if isinstance(node, A.Compare) and node.op in ('==', '!=') and isinstance(node.left, A.Name) and \
                isinstance(node.right, A.Name) and node.left.name.startswith('#') and \
                node.right.name.startswith('#'):
            known[id(node)] = (node, frozenset({frozenset((node.left.name, node.right.name))}), frozenset())
            continue
        if isinstance(node, A.Name):
            known[id(node)] = (node, frozenset(), frozenset({node.name}) if node.name.startswith('#') else frozenset())
            continue
        children = list(A.children(node))
        if not ready:
            pending.append((node, True))
            pending.extend((c, False) for c in children if id(c) not in known)
            continue
        pairs, bare = frozenset(), frozenset()
        for c in children:
            pairs, bare = pairs | known[id(c)][1], bare | known[id(c)][2]
        known[id(node)] = (node, pairs, bare)
    return known[id(root)][1], known[id(root)][2]


def tree_size(at: Site, root) -> int:
    """The nodes of a formula's text, which has no sharing: its tree, counted on its graph, each node once (remembered
    for the translation), and no further than past the text_size limit."""
    known = at.translator.__dict__.setdefault('_tree_sizes', {})
    cap = at.translator.budget.text_size + 1
    pending = [(root, False)]
    while pending:
        node, ready = pending.pop()
        if id(node) in known:
            continue
        children = list(A.children(node))
        if not ready and children:
            pending.append((node, True))
            pending.extend((c, False) for c in children if id(c) not in known)
            continue
        known[id(node)] = (node, min(cap, 1 + sum(known[id(c)][1] for c in children)))
    return known[id(root)][1]


def charged(at: Site, formula):
    """A formula the translation built (an entry, a matrix expression), held to the text_size limit as MARBLE's check
    holds the text it writes of it: the translation stops where the compiler would, before building past it. The work
    is the formula's new nodes."""
    size, limit = tree_size(at, formula), at.translator.budget.text_size
    if size > limit:
        raise refusal('fe.text', 'text_size', size, limit, f'`{at.text}`: the text of this formula would be a tree of '
                      f'at least {size} nodes, past the text_size limit ({limit})', at.span)
    return formula


def opened(at: Site, a: TranslatedArray) -> TranslatedArray:
    """An array as an entry formula: a structural one's entry written out where an operation reads its entries: a
    product's as the sum over the inner index, a transpose's swapped. A Kronecker product's or a block matrix's entries
    are not read: their rows are pairs, and a read entry by entry would number them by numpy's flat position."""
    if a.is_open:
        return a
    names = placeholders(a.ndim)
    index = [A.Name(n) for n in names]
    entry = None if has_pairs(a) else entry_of(at, a.node, index[0], index[1] if a.ndim == 2 else A.Num(0))
    if entry is None:
        raise unavailable(at)
    return TranslatedArray('array', shape=a.shape, names=names, entry=as_condition(entry) if a.mask else entry,
                           types=a.types)


@iterative
def entry_of(at: Site, node, i, j):
    """The entry at (i, j) of a matrix expression, as a number; None where it is not written out here."""
    defined = at.translator.definitions()
    while isinstance(node, A.Name) and node.name in defined:
        node = defined[node.name]
    writer = at.translator.writer
    if isinstance(node, A.Comprehension):
        mapping = {node.row.name: i}
        if node.col.name != A.ROW_ALONE:
            mapping[node.col.name] = j
        return writer.substitute(node.body, mapping)
    if isinstance(node, A.BinOp) and node.op == '@':
        types = matrix_types(at, node.left)
        if types is None or isinstance(types[1], A.TProduct):
            return None
        k = at.fresh('k')
        left = yield call(entry_of, at, node.left, i, A.Name(k))
        right = yield call(entry_of, at, node.right, A.Name(k), j)
        if left is None or right is None:
            return None
        return A.SumE((A.Binder(k, types[1]),), A.BinOp('*', left, right))
    if isinstance(node, A.BinOp) and node.op in ('+', '-'):
        left = yield call(entry_of, at, node.left, i, j)
        right = yield call(entry_of, at, node.right, i, j)
        return None if left is None or right is None else A.BinOp(node.op, left, right)
    if isinstance(node, A.BinOp) and node.op == '*':   # a number times a matrix
        scaled = (yield call(entry_of, at, node.right, i, j)) if matrix_types(at, node.left) is None else None
        return None if scaled is None else A.BinOp('*', node.left, scaled)
    if isinstance(node, A.Neg):
        inner = (yield call(entry_of, at, node.operand, i, j))
        return None if inner is None else A.Neg(inner)
    if isinstance(node, A.Builtin) and node.fn == 'transpose':
        return (yield call(entry_of, at, node.args[0], j, i))
    if isinstance(node, A.Adjoint):
        inner = (yield call(entry_of, at, node.operand, j, i))
        return None if inner is None else A.Builtin('conj', (inner,))
    if isinstance(node, A.Builtin) and node.fn == 'conj':
        inner = (yield call(entry_of, at, node.args[0], i, j))
        return None if inner is None else A.Builtin('conj', (inner,))
    if isinstance(node, A.SumE):
        inner = (yield call(entry_of, at, node.body, i, j))
        return None if inner is None else A.SumE(node.binders, inner)
    return None


def close(at: Site, a: TranslatedArray, types: tuple | None = None):
    """The MARBLE matrix an array is: a structural array's expression, an open one's comprehension over fresh names
    (with `types` where given). A one-axis array is a column, as numpy's vector is where a matrix is read."""
    if not a.is_open:
        return a.node
    if a.ndim == 0 or a.ndim > 2:
        raise unavailable(at)
    types = types or axis_types(a)
    mapping, binders = {}, []
    read = {n.name for n in A.walk(a.entry) if isinstance(n, A.Name)}
    for k, (name, t) in enumerate(zip(a.names, types)):
        if is_one(a.shape[k]) and not a.types and isinstance(t, A.TRange):
            t = A.TUnit()   # a length-1 axis: its index is 0
            mapping[name] = A.Num(0)
            binders.append(A.Binder(at.binder('u', read) if k == 0 else A.ROW_ALONE, t))
            continue
        real = at.binder('ij'[k], read)
        read.add(real)
        mapping[name] = A.Name(real)
        binders.append(A.Binder(real, t))
    if a.ndim == 1:
        binders.append(A.Binder(A.ROW_ALONE, A.TUnit()))
    body = at.translator.writer.substitute(as_number(a.entry), mapping)
    return A.Comprehension(body, binders[0], binders[1], span=at.span)


# ---------------------------------------------------------------- reading other values as arrays

def from_value(at: Site, t: Translated) -> TranslatedArray | None:
    """A list of rows, a marble.Matrix or a condition as an array; None for anything else."""
    if isinstance(t, TranslatedArray):
        return t
    if isinstance(t, TranslatedCondition):   # a condition beside arrays: a Bool of no axes
        return TranslatedArray('array', shape=(), names=(), entry=t.node)
    if isinstance(t, TranslatedRows):   # a list of rows of one entry, [[e] for i in t], is numpy's (n, 1)
        out = from_matrix(at, t.node, one_axis_column=t.obj != 'column')
        if out.is_open and isinstance(out.entry, A.Bracket):   # a list of conditions: a mask
            out = replace(out, entry=out.entry.cond)
        return out
    if isinstance(t, TranslatedMatrix):
        return from_matrix(at, t.node, one_axis_column=False)
    return None


def from_matrix(at: Site, node, one_axis_column: bool) -> TranslatedArray:
    """A matrix expression as an array: a comprehension is open (its body the entry), anything else structural. A
    column of a list (`[e for i in t]`) is numpy's vector."""
    defined = at.translator.definitions()
    while isinstance(node, A.Name) and node.name in defined:
        node = defined[node.name]
    if isinstance(node, A.Comprehension):
        row, col = node.row, node.col
        lengths = (type_length(row.type), type_length(col.type))
        if None in lengths:
            raise unavailable(at)
        names = placeholders(2)
        mapping = {row.name: A.Name(names[0])}
        if col.name != A.ROW_ALONE:
            mapping[col.name] = A.Name(names[1])
        entry = at.translator.writer.substitute(node.body, mapping)
        if one_axis_column and isinstance(col.type, A.TUnit):
            return TranslatedArray('array', shape=(lengths[0],), names=names[:1], entry=entry,
                                   types=kept_types((row.type,)))
        return TranslatedArray('array', shape=lengths, names=names, entry=entry, types=kept_types((row.type, col.type)))
    types = matrix_types(at, node)
    if types is None:
        raise unavailable(at)
    return structural(node, tuple(type_length(t) for t in types), types)


@iterative
def matrix_types(at: Site, node) -> tuple | None:
    """The row and column index types of a matrix expression, None where they are not written in it."""
    defined = at.translator.definitions()
    while isinstance(node, A.Name) and node.name in defined:
        node = defined[node.name]
    if isinstance(node, A.Comprehension):
        return node.row.type, node.col.type
    if isinstance(node, A.Kron):
        parts = []
        for f in node.factors:
            parts.append((yield call(matrix_types, at, f)))
        if None in parts:
            return None
        row, col = parts[0]
        for r, c in parts[1:]:
            row, col = product_type(row, r), product_type(col, c)
        return row, col
    if isinstance(node, A.BinOp) and node.op == '@':
        left = yield call(matrix_types, at, node.left)
        right = yield call(matrix_types, at, node.right)
        return None if left is None or right is None else (left[0], right[1])
    if isinstance(node, A.BinOp) and node.op in ('+', '-'):
        left = yield call(matrix_types, at, node.left)
        return left or (yield call(matrix_types, at, node.right))
    if isinstance(node, A.BinOp) and node.op in ('*', '/'):
        right = None
        if node.op == '*':
            right = yield call(matrix_types, at, node.right)
        return right or (yield call(matrix_types, at, node.left))
    if isinstance(node, A.Builtin) and node.fn == 'transpose' or isinstance(node, A.Adjoint):
        inner = yield call(matrix_types, at, node.args[0] if isinstance(node, A.Builtin) else node.operand)
        return None if inner is None else (inner[1], inner[0])
    if isinstance(node, A.Builtin) and node.fn == 'conj':
        return (yield call(matrix_types, at, node.args[0]))
    return None


# ---------------------------------------------------------------- broadcasting and storage

def broadcast(at: Site, *shapes) -> tuple:
    """numpy's broadcast of these shapes: axes matched from the last; a literal length 1 stretches."""
    ndim = max(len(s) for s in shapes)
    out = []
    for k in range(ndim):
        lengths = [s[k - ndim + len(s)] for s in shapes if k - ndim + len(s) >= 0]
        kept = None
        for x in lengths:
            if is_one(x):
                continue
            if kept is None:
                kept = x
            elif not at.translator.same_size(kept, x):
                raise unavailable(at)
        out.append(kept if kept is not None else A.Num(1))
    return tuple(out)


def _stretched(a, shape: tuple, k: int) -> bool:
    """Whether axis k of an operand is stretched along the broadcast result (a length 1 read at 0)."""
    return is_one(a.shape[k]) and not is_one(shape[len(shape) - a.ndim + k])


def aligned_entry(at: Site, a, shape: tuple, names: tuple):
    """An operand's entry at the broadcast result's index variables: a scalar is itself; a length-1 axis reads 0."""
    if not isinstance(a, TranslatedArray):
        return a.node
    offset = len(shape) - a.ndim
    return entry_at(at, a, [A.Num(0) if _stretched(a, shape, k) else A.Name(names[offset + k])
                            for k in range(a.ndim)])


def same_type(at: Site, first, second) -> bool:
    """Whether two index types of one length are stored alike, as MARBLE's matrix sum requires: both one range, or
    pairs whose components are alike, one by one."""
    if isinstance(first, A.TProduct) and isinstance(second, A.TProduct):
        return len(first.components) == len(second.components) and \
            all(same_type(at, x, y) for x, y in zip(first.components, second.components))
    if isinstance(first, A.TProduct) or isinstance(second, A.TProduct):
        return False
    x, y = type_length(first), type_length(second)
    return x is not None and y is not None and at.translator.same_size(x, y)


def follower_types(at: Site, a: TranslatedArray, wanted: tuple) -> tuple:
    """The index types an array that reads its indices only by `==` (related_axes) is written over, beside a partner
    that stores axis k as `wanted[k]` (None where it imposes nothing): the partner's storage where given; an axis it
    relates to such an axis, of the same length, stored alike; any other as long as a given one takes its storage, else
    its own. Two related axes that cannot be stored alike are refused."""
    types = list(wanted)
    related = related_axes(at, a) or set()
    for pair in related:
        if len(pair) != 2:
            continue
        k1, k2 = sorted(pair)
        for given, free in ((k1, k2), (k2, k1)):
            if types[given] is not None and types[free] is None and \
                    at.translator.same_size(a.shape[given], a.shape[free]):
                types[free] = types[given]
    given = [k for k, t in enumerate(types) if t is not None]
    for k, t in enumerate(types):
        if t is None:
            same = next((m for m in given if at.translator.same_size(a.shape[m], a.shape[k])), None)
            types[k] = types[same] if same is not None else axis_type(a, k)
    for pair in related:
        if len(pair) == 2:
            k1, k2 = sorted(pair)
            if (isinstance(types[k1], A.TProduct) or isinstance(types[k2], A.TProduct)) and \
                    not same_type(at, types[k1], types[k2]):
                raise unavailable(at)
    return tuple(types)


def result_types(at: Site, shape: tuple, operands) -> tuple:
    """The index types of an elementwise result: those of the operands that read their indices any other way than by
    `==`, which must agree (an identity, a zero or a constant takes theirs); () for `Range` of each length."""
    ndim, out = len(shape), []
    for k in range(ndim):
        fixed, following = [], []
        for a in operands:
            m = k - ndim + a.ndim if isinstance(a, TranslatedArray) else -1
            if m < 0 or _stretched(a, shape, m):
                continue   # no axis here, or one stretched along it
            (following if related_axes(at, a) is not None else fixed).append(axis_type(a, m))
        for t in fixed[1:]:
            if not same_type(at, fixed[0], t):
                raise unavailable(at)
        paired = [t for t in following if isinstance(t, A.TProduct)]
        out.append(fixed[0] if fixed else paired[0] if paired else length_type(shape[k]))
    for a in operands:   # an identity or a mask is written over these types: the axes it relates stored alike
        if isinstance(a, TranslatedArray) and related_axes(at, a):
            offset = ndim - a.ndim
            follower_types(at, a, tuple(None if _stretched(a, shape, m) else out[offset + m] for m in range(a.ndim)))
    return kept_types(tuple(out))


def elementwise(at: Site, operands, combine) -> TranslatedArray:
    """The open array whose entry is `combine(entries)` of the operands' entries, broadcast. Each axis's index variable
    is the one the largest operand along that axis reads it by, so that the largest entries are read as they are and
    only the small ones are rewritten: a chain of operations on one array rewrites a few nodes a line."""
    shape = broadcast(at, *[o.shape if isinstance(o, TranslatedArray) else () for o in operands])
    types = result_types(at, shape, operands)
    names = []
    for k in range(len(shape)):
        held = [(tree_size(at, o.entry), o.names[k - len(shape) + o.ndim]) for o in operands
                if isinstance(o, TranslatedArray) and o.is_open and k - len(shape) + o.ndim >= 0 and
                not _stretched(o, shape, k - len(shape) + o.ndim)]
        held = [h for h in held if h[1] not in names]
        names.append(max(held, key=lambda h: h[0])[1] if held else placeholders(1)[0])
    names = tuple(names)
    entries = [aligned_entry(at, o, shape, names) for o in operands]
    return TranslatedArray('array', shape=shape, names=names, entry=charged(at, combine(entries)), types=types)


# ---------------------------------------------------------------- operators

def arithmetic(at: Site, op: str, a, b):
    """`a op b` where one is an array, entry by entry; or NotImplemented where the other operand is no value read
    with an array. A Bool beside a Bool takes `*`, `&` (and) and `|` (or) only: their `+` is or in numpy and a count in
    arithmetic, so what is meant is not known."""
    if op == '@':
        return matmul(at, a, b)
    a_array, b_array = from_value(at, a), from_value(at, b)
    if (a_array is None and not isinstance(a, TranslatedNumber)) or \
            (b_array is None and not isinstance(b, TranslatedNumber)):
        return NotImplemented
    if (isinstance(a, TranslatedMatrix) or isinstance(b, TranslatedMatrix)) and op not in ('+', '-'):
        raise unavailable(at)
    a = a_array if a_array is not None else a
    b = b_array if b_array is not None else b
    if any(isinstance(x, TranslatedArray) and not x.is_open for x in (a, b)):
        return structural_arithmetic(at, op, a, b)
    booleans = [isinstance(x, TranslatedArray) and x.boolean for x in (a, b)]
    if all(booleans):
        if op not in ('*', '&', '|'):
            raise unavailable(at)
        return elementwise(at, (a, b), lambda e: (A.Or if op == '|' else A.And)(as_condition(e[0]),
                                                                                as_condition(e[1])))
    if op in ('&', '|', '^', '<<', '>>') and any(booleans):
        raise unavailable(at)
    return elementwise(at, (a, b), lambda e: combined(at, op, as_number(e[0]), as_number(e[1])))


def combined(at: Site, op: str, a, b):
    if op == '|':   # on whole numbers a | b is a + b - (a & b), which MARBLE writes
        return A.BinOp('-', A.BinOp('+', a, b), A.BinOp('&', a, b))
    return A.BinOp(MARBLE_OPS[op], a, b, span=at.span)


def compare(at: Site, op: str, a, b) -> TranslatedArray:
    """`a op b` (==, !=, <, ...) with an array: the Bool array of the comparisons."""
    a, b = from_value(at, a) or a, from_value(at, b) or b
    return elementwise(at, (a, b), lambda e: A.Compare(op, as_number(e[0]), as_number(e[1]), span=at.span))


def negated(at: Site, a: TranslatedArray) -> TranslatedArray:
    """`-a`. Of a mask it is refused: numpy once read it as not, and arithmetic reads it as -1 where it holds."""
    if a.boolean:
        raise unavailable(at)
    if not a.is_open:
        return replace(a, node=A.Neg(a.node))
    return replace(a, entry=A.Neg(as_number(a.entry)))


def inverted(at: Site, a: TranslatedArray) -> TranslatedArray:
    """`~a`: not, of a Bool array."""
    if not a.boolean:
        raise unavailable(at)
    a = opened(at, a)
    return replace(a, entry=A.Not(as_condition(a.entry)), mask=False)


def applied(at: Site, a: TranslatedArray, make) -> TranslatedArray:
    """A function applied to each entry: `make(entry as a number)`."""
    a = opened(at, a)
    return replace(a, entry=charged(at, make(as_number(a.entry))), mask=False)


def structural_arithmetic(at: Site, op: str, a, b) -> TranslatedArray:
    """`a op b` where an operand is kept as MARBLE's matrix expression: a matrix sum or difference of two of one shape
    (an identity, a zero or a constant written over the other's index types), or a structural array scaled by a number;
    anything else entry by entry, where the operand's entries are read (not a Kronecker product's or a block
    matrix's)."""
    if isinstance(a, TranslatedArray) and isinstance(b, TranslatedArray):
        if op not in ('+', '-') or a.ndim != b.ndim or \
                not all(at.translator.same_size(x, y) for x, y in zip(a.shape, b.shape)):
            return arithmetic(at, op, opened(at, a), opened(at, b))
        a_follows = related_axes(at, a) is not None and related_axes(at, b) is None
        b_follows = related_axes(at, b) is not None and not a_follows
        types = axis_types(b) if a_follows else axis_types(a)
        if a_follows or b_follows:
            follower_types(at, a if a_follows else b, types)
        elif not all(same_type(at, x, y) for x, y in zip(axis_types(a), axis_types(b))):
            raise unavailable(at)
        if a.boolean and b.boolean:
            raise unavailable(at)
        return structural(A.BinOp(op, close(at, a, types), close(at, b, types), span=at.span), a.shape,
                          kept_types(types))
    array, scalar = (a, b) if isinstance(a, TranslatedArray) else (b, a)
    if op in ('+', '-'):   # a number beside a matrix kept as written: the matrix of that number, beside it
        constant = open_array(array.shape, lambda *v: scalar.node)
        return structural_arithmetic(at, op, *((array, constant) if array is a else (constant, array)))
    if op == '*' or (op == '/' and array is a):
        made = A.BinOp(op, scalar.node, array.node, span=at.span) if op == '*' else \
            A.BinOp('*', A.BinOp('/', A.Num(1), scalar.node), array.node, span=at.span)
        return replace(array, node=made, mask=False)   # a mask times a number: numbers
    opened_array = opened(at, array)
    return arithmetic(at, op, *((opened_array, scalar) if array is a else (scalar, opened_array)))


def product_types(at: Site, a: TranslatedArray, b: TranslatedArray) -> tuple:
    """The index types each factor of `a @ b` is closed with: the shared axis (a's columns, b's rows) is stored one way,
    as a sum's axes are: a factor that reads its indices only by equality (an identity, a zero) takes the other's
    storage, which its entries do not depend on; two that read theirs otherwise must agree."""
    inner_a, inner_b = axis_type(a, a.ndim - 1), axis_type(b, 0)
    types_a, types_b = axis_types(a), axis_types(b)
    if same_type(at, inner_a, inner_b):
        return types_a, types_b
    if related_axes(at, b) is not None:
        return types_a, follower_types(at, b, (inner_a,) + (None,) * (b.ndim - 1))
    if related_axes(at, a) is not None:
        return follower_types(at, a, (None,) * (a.ndim - 1) + (inner_b,)), types_b
    raise unavailable(at)


def matmul(at: Site, a, b):
    """`a @ b`: MARBLE's matrix product of the two, kept as written; a vector on the left is a row (with a vector, the
    inner product). Of two masks it is refused: numpy's is whether any term holds, arithmetic's a count."""
    a_array, b_array = from_value(at, a), from_value(at, b)
    if a_array is None or b_array is None:
        if isinstance(a, TranslatedNumber) or isinstance(b, TranslatedNumber):
            raise unavailable(at)
        return NotImplemented
    if a_array.boolean and b_array.boolean or a_array.ndim == 0 or b_array.ndim == 0:
        raise unavailable(at)
    if a_array.ndim == 1:
        if not at.translator.same_size(a_array.shape[0], b_array.shape[0]):
            raise unavailable(at)
        if b_array.ndim == 2:
            return matmul(at, transposed(at, b_array), a_array)
        return reduced_over(at, arithmetic(at, '*', a_array, b_array), (0,))
    if not at.translator.same_size(a_array.shape[1], b_array.shape[0]):
        raise unavailable(at)
    types_a, types_b = product_types(at, a_array, b_array)
    made = A.BinOp('@', close(at, a_array, types_a), close(at, b_array, types_b), span=at.span)
    if b_array.ndim == 1:
        return structural(made, (a_array.shape[0],), (types_a[0],))
    return structural(made, (a_array.shape[0], b_array.shape[1]), kept_types((types_a[0], types_b[1])))


def kron(at: Site, *arrays: TranslatedArray) -> TranslatedArray:
    """`np.kron(a, b)` (and a chain of them, `functools.reduce(np.kron, [...])`, built in one pass) of matrices:
    MARBLE's Kronecker product, whose axes are pairs; of masks a mask (where all hold)."""
    if any(x.ndim != 2 for x in arrays):
        raise unavailable(at)
    factors, closed_of = [], {}
    for x in arrays:   # one array given many times (`[A] * K`) is closed once
        if id(x) not in closed_of:
            closed_of[id(x)] = close(at, x)
        closed = closed_of[id(x)]
        factors.extend(closed.factors if isinstance(closed, A.Kron) else (closed,))
    shape = []
    for k in range(2):
        length = arrays[0].shape[k]
        for x in arrays[1:]:
            length = A.BinOp('*', length, x.shape[k])
        shape.append(length)
    types = []
    for k in range(2):   # a factor's axis of length 1 (a row's, a column's) adds no component, as MARBLE types it
        parts = []
        for x in arrays:
            if not (is_one(x.shape[k]) and not x.types):
                t = axis_type(x, k)
                parts.extend(t.components if isinstance(t, A.TProduct) else (t,))
        types.append(A.TUnit() if not parts else parts[0] if len(parts) == 1 else A.TProduct(tuple(parts)))
    return structural(A.Kron(tuple(factors), span=at.span), tuple(shape), tuple(types),
                      mask=all(x.boolean for x in arrays))


def transposed(at: Site, a: TranslatedArray) -> TranslatedArray:
    """`a.T`: an open array's axes swapped, a structural one's MARBLE transpose."""
    if a.ndim < 2:
        return a
    types = tuple(reversed(a.types))
    if a.is_open:
        return replace(a, names=tuple(reversed(a.names)), shape=tuple(reversed(a.shape)), types=types)
    return replace(a, node=A.Builtin('transpose', (a.node,), span=at.span), shape=tuple(reversed(a.shape)),
                   types=types)


def conjugated(at: Site, a: TranslatedArray) -> TranslatedArray:
    """Each entry's conjugate (a Bool's is itself)."""
    if a.boolean:
        return a
    if a.is_open:
        return replace(a, entry=A.Builtin('conj', (a.entry,)))
    return replace(a, node=A.Builtin('conj', (a.node,), span=at.span))


def repeated(at: Site, count: int) -> None:
    """A spelling repeated by a literal count (a power, a Kronecker product of a repeated list) writes that many nodes,
    a number of the program's values, not of its length: a count past the text_size limit is refused before any is
    built."""
    limit = at.translator.budget.text_size
    if count > limit:
        raise refusal('fe.text', 'text_size', count, limit, f'`{at.text}` repeats a matrix {count} times, past the '
                      f'text_size limit ({limit})', at.span)


def power(at: Site, a: TranslatedArray, n: int) -> TranslatedArray:
    """`a @ a @ ... @ a`, n of them (n >= 1), built in one pass (every factor is `a`, closed once)."""
    repeated(at, n)
    if n == 1:
        return a
    out = matmul(at, a, a)
    if n == 2:
        return out
    factor = close(at, a, product_types(at, a, a)[1])
    node = out.node
    for _ in range(n - 2):
        node = A.BinOp('@', node, factor, span=at.span)
    return replace(out, node=node)


def block(at: Site, grid) -> TranslatedArray:
    """`np.block([[A, B], [C, D]])` of blocks of one shape: the sum of kron(E_rc, B_rc) over the blocks, E_rc the grid's
    0/1 matrix with a 1 at the block's place. Its rows are pairs (the block's place, the row inside the block), as a
    block matrix is defined; numpy numbers them flat, as its memory is."""
    if not grid or len({len(row) for row in grid}) != 1 or not grid[0]:
        raise unavailable(at)
    first = grid[0][0]
    for row in grid:
        for b in row:
            if b.ndim != 2 or not all(at.translator.same_size(x, y) for x, y in zip(b.shape, first.shape)):
                raise unavailable(at)
    masks = all(b.boolean for row in grid for b in row)   # a block matrix of masks is a mask
    rows, cols = A.Num(len(grid)), A.Num(len(grid[0]))
    out = None
    for r, row in enumerate(grid):
        for c, b in enumerate(row):
            if b.is_open and b.entry == A.Num(0):
                continue
            place = open_array((rows, cols), lambda i, j, r=r, c=c: A.BinOp(
                '*', A.Bracket(A.Compare('==', i, A.Num(r))), A.Bracket(A.Compare('==', j, A.Num(c)))))
            term = kron(at, place, b)
            out = term if out is None else arithmetic(at, '+', out, term)
    if out is None:   # every block zero: zeros over the block matrix's pairs
        zero = kron(at, open_array((rows, cols), lambda i, j: A.Num(0)), first)
        return open_array(zero.shape, lambda i, j: A.Num(0), zero.types)
    return replace(out, mask=masks)


def reduced(at: Site, a: TranslatedArray, kind: str, binders: tuple, kept) -> TranslatedArray:
    """`sum(a(k) for k in t)` (or math.prod) of arrays: entry by entry, the sum over the loop of the entries (a
    filter's left-out values adding nothing, multiplying by 1); of structural arrays MARBLE's sum of matrices."""
    if not a.is_open and kind != 'sum':
        a = opened(at, a)
    if not a.is_open:
        body = a.node if kept is None else A.BinOp('*', A.Bracket(kept), a.node)
        return replace(a, node=A.SumE(binders, body, span=at.span))
    entry = as_number(a.entry)
    if kept is not None:
        entry = A.BinOp('*', A.Bracket(kept), entry) if kind == 'sum' else A.If(kept, entry, A.Num(1))
    return replace(a, entry=(A.SumE if kind == 'sum' else A.ProdE)(binders, entry, span=at.span), mask=False)


def reduced_over(at: Site, a: TranslatedArray, axes) -> TranslatedArray:
    """The sum over the given axes, entry by entry (an array of no axes where every axis is summed)."""
    a = opened(at, a)
    binders, mapping = [], {}
    for k in axes:
        name = at.fresh('k')
        binders.append(A.Binder(name, axis_type(a, k)))
        mapping[a.names[k]] = A.Name(name)
    entry = at.translator.writer.substitute(as_number(a.entry), mapping)
    made = charged(at, A.SumE(tuple(binders), entry, span=at.span))
    kept = [k for k in range(a.ndim) if k not in axes]
    types = kept_types(tuple(axis_type(a, k) for k in kept)) if a.types else ()
    return TranslatedArray('array', shape=tuple(a.shape[k] for k in kept), names=tuple(a.names[k] for k in kept),
                           entry=made, types=types)


# ---------------------------------------------------------------- reading at a position

def subscript(at: Site, a: TranslatedArray, items) -> TranslatedArray:
    """`a[...]` with items ('index', value), ('all',) or ('new',): an index removes its axis (its value read there), `:`
    keeps one, `None` adds one of length 1. An axis of pairs is not read at a position: numpy's position there is
    flat."""
    a = opened(at, a)
    if sum(1 for item in items if item[0] != 'new') > a.ndim:
        raise unavailable(at)
    axis, indices, shape, names, types = 0, {}, [], [], []
    for item in items:
        if item[0] == 'new':
            shape.append(A.Num(1))
            names.append(placeholders(1)[0])
            types.append(None)
            continue
        if item[0] == 'all':
            shape.append(a.shape[axis])
            names.append(a.names[axis])
            types.append(axis_type(a, axis))
        else:
            if isinstance(axis_type(a, axis), A.TProduct):
                raise unavailable(at)
            indices[a.names[axis]] = item[1]
        axis += 1
    for k in range(axis, a.ndim):
        shape.append(a.shape[k])
        names.append(a.names[k])
        types.append(axis_type(a, k))
    entry = charged(at, at.translator.writer.substitute(a.entry, indices)) if indices else a.entry
    kept = kept_types(tuple(t if t is not None else length_type(s) for t, s in zip(types, shape))) if a.types else ()
    return TranslatedArray('array', shape=tuple(shape), names=tuple(names), entry=entry, types=kept, mask=a.mask)


def at_indices(at: Site, a: TranslatedArray, make_indices) -> TranslatedArray:
    """The open array of the same shape whose entry at v is `a`'s at `make_indices(*v)` (a roll). An axis of pairs is
    not moved: a roll along it would move numpy's flat positions."""
    a = opened(at, a)
    names = list(placeholders(a.ndim))
    indices = list(make_indices(*(A.Name(n) for n in names)))
    for k, x in enumerate(indices):
        if isinstance(x, A.Name) and x.name == names[k]:   # an axis not moved keeps its index variable
            names[k], indices[k] = a.names[k], A.Name(a.names[k])
        elif isinstance(axis_type(a, k), A.TProduct):
            raise unavailable(at)
    return replace(a, names=tuple(names), entry=charged(at, entry_at(at, a, indices)))


def substituted(a, mapping: dict, writer):
    """An array with names written as these expressions, in its shape, its entry, its matrix expression and its index
    types: a helper's array at a call."""
    if not mapping:
        return a

    def written(x):
        return writer.substitute(x, mapping) if x is not None else None
    return replace(a, node=written(a.node), entry=written(a.entry), shape=tuple(written(s) for s in a.shape),
                   types=tuple(written(t) for t in a.types))
