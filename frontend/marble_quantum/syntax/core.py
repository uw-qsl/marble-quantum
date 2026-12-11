"""The typed core AST: one node class per core production.

Every node has its source span, the definition uses that start at it (`frames`, marble.syntax.ast), and, after type
checking, its expression type `ty`: IndexT(shape), BoolT, ValueT, or MatT(out, inp). Literals are exact: IntLit holds
an int and DecLit a Fraction. Binder types are register types (marble.types.rtypes): Range or Product, or transiently a
Subset until marble.types.subsets turns it into a guard.

Spans, frames and expression types are excluded from equality, so equal trees mean equal programs. A term used twice
is one node (marble.syntax.tree): passes visit it once, and a node's hash is computed once.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction

from marble_quantum.diagnostics import Frame, Span, Uses
from marble_quantum.syntax import tree
from marble_quantum.syntax.traversal import Stack, call, visit_all
from marble_quantum.syntax.tree import at


# ---------------------------------------------------------------- expression types

@dataclass(frozen=True)
class IndexT:
    shape: object = 'scalar'       # 'scalar', or a tuple of shapes


@dataclass(frozen=True)
class BoolT:
    pass


@dataclass(frozen=True)
class ValueT:
    pass


@dataclass(frozen=True)
class MatT:
    out: object                    # register type of the rows
    inp: object                    # register type of the columns


SCALAR_INDEX = IndexT()
BOOL = BoolT()
VALUE = ValueT()


@dataclass(frozen=True)
class Core:
    span: Span | None = field(default=None, compare=False, repr=False, kw_only=True)
    frames: Uses | tuple[Frame, ...] = field(default=(), compare=False, repr=False, kw_only=True)
    ty: object = field(default=None, compare=False, repr=False, kw_only=True)


# ---------------------------------------------------------------- Index

@dataclass(frozen=True)
class Var(Core):
    name: str


@dataclass(frozen=True)
class IntLit(Core):
    value: int


@dataclass(frozen=True)
class Param(Core):
    name: str


@dataclass(frozen=True)
class IBin(Core):
    """e1 op e2 for op in + - * div mod xor & >> <<."""
    op: str
    left: Core
    right: Core


@dataclass(frozen=True)
class IPow(Core):
    base: Core
    exp: Core


@dataclass(frozen=True)
class INeg(Core):
    operand: Core


@dataclass(frozen=True)
class Parity(Core):
    operand: Core


@dataclass(frozen=True)
class Tuple(Core):
    items: tuple[Core, ...]


@dataclass(frozen=True)
class Proj(Core):
    operand: Core
    index: int                     # 1-based


@dataclass(frozen=True)
class ILookup(Core):
    table: str
    index: Core


@dataclass(frozen=True)
class ISum(Core):
    """sum x : t. e with a scalar Index body: an Index."""
    var: str
    rtype: object
    body: Core


@dataclass(frozen=True)
class IProd(Core):
    """prod x : t. e with a scalar Index body: an Index."""
    var: str
    rtype: object
    body: Core


# ---------------------------------------------------------------- Bool

@dataclass(frozen=True)
class Eq(Core):
    left: Core
    right: Core


@dataclass(frozen=True)
class Lt(Core):
    left: Core
    right: Core


@dataclass(frozen=True)
class Le(Core):
    left: Core
    right: Core


@dataclass(frozen=True)
class And(Core):
    left: Core
    right: Core


@dataclass(frozen=True)
class Or(Core):
    left: Core
    right: Core


@dataclass(frozen=True)
class Not(Core):
    operand: Core


# ---------------------------------------------------------------- Value

@dataclass(frozen=True)
class DecLit(Core):
    value: Fraction


@dataclass(frozen=True)
class Im(Core):
    pass


@dataclass(frozen=True)
class Pi(Core):
    pass


@dataclass(frozen=True)
class Const(Core):
    name: str


@dataclass(frozen=True)
class Conv(Core):
    """The implicit conversion of a scalar Index to a Value."""
    operand: Core


@dataclass(frozen=True)
class Bracket(Core):
    """[b]: the explicit conversion of a Bool to a Value."""
    cond: Core


@dataclass(frozen=True)
class VBin(Core):
    """s1 op s2 for op in + - * /."""
    op: str
    left: Core
    right: Core


@dataclass(frozen=True)
class VPow(Core):
    base: Core
    exp: Core                      # a scalar Index


@dataclass(frozen=True)
class VNeg(Core):
    operand: Core


@dataclass(frozen=True)
class Sqrt(Core):
    operand: Core


@dataclass(frozen=True)
class Exp(Core):
    operand: Core


@dataclass(frozen=True)
class Log(Core):
    """The principal logarithm; log 0 = 0."""
    operand: Core


@dataclass(frozen=True)
class Conj(Core):
    """The complex conjugate of a Value."""
    operand: Core


@dataclass(frozen=True)
class Phase(Core):
    """phase(e, m) = exp(2 pi i e / m); 1 when m = 0."""
    e: Core
    m: Core


@dataclass(frozen=True)
class If(Core):
    cond: Core
    then: Core
    else_: Core


@dataclass(frozen=True)
class VSum(Core):
    var: str
    rtype: object
    body: Core


@dataclass(frozen=True)
class VProd(Core):
    var: str
    rtype: object
    body: Core


@dataclass(frozen=True)
class VLookup(Core):
    table: str
    index: Core


# ---------------------------------------------------------------- Matrix

@dataclass(frozen=True)
class Comp(Core):
    """[| body | row : row_type, col : col_type |]."""
    body: Core
    row: str
    row_type: object
    col: str
    col_type: object


@dataclass(frozen=True)
class MAdd(Core):
    left: Core
    right: Core


@dataclass(frozen=True)
class Scale(Core):
    """s * M."""
    scalar: Core
    matrix: Core


@dataclass(frozen=True)
class MatMul(Core):
    left: Core
    right: Core


@dataclass(frozen=True)
class Kron(Core):
    factors: tuple[Core, ...]


@dataclass(frozen=True)
class DSum(Core):
    var: str
    rtype: object
    body: Core


@dataclass(frozen=True)
class Adjoint(Core):
    operand: Core


@dataclass(frozen=True)
class MSum(Core):
    var: str
    rtype: object
    body: Core


@dataclass(frozen=True)
class Transpose(Core):
    operand: Core


BINDERS = (VSum, VProd, ISum, IProd, DSum, MSum)
INDEX_NODES = (Var, IntLit, Param, IBin, IPow, INeg, Parity, Tuple, Proj, ILookup, ISum, IProd)
BOOL_NODES = (Eq, Lt, Le, And, Or, Not)
VALUE_NODES = (DecLit, Im, Pi, Const, Conv, Bracket, VBin, VPow, VNeg, Sqrt, Exp, Log, Conj, Phase, If, VSum, VProd,
               VLookup)
MATRIX_NODES = (Comp, MAdd, Scale, MatMul, Kron, DSum, Adjoint, Transpose, MSum)


tree.install_tree_methods(Core, IndexT)

# ---------------------------------------------------------------- traversal

# children(node): the direct child expressions, in field order (binder types are not children);
# map_children(node, fn): a copy with fn applied to each
children, map_children = tree.traversal(Core, ('span', 'frames', 'ty'))


def walk(node: Core):
    """Every node of a term once, in preorder."""
    return tree.walk(children, node)


def bound_vars(node: Core) -> list[tuple[str, object]]:
    """The variables a node binds for its body, with their types. Every non-binder binds none."""
    match node:
        case Comp(row=row, row_type=row_type, col=col, col_type=col_type):
            return [(row, row_type), (col, col_type)]
        case _ if isinstance(node, BINDERS):
            return [(node.var, node.rtype)]
        case _:
            return []


@tree.on_node
def free_vars(node: Core) -> frozenset[str]:
    """The variables free in a node."""
    if isinstance(node, Var):
        out = frozenset((node.name,))
    else:
        out = frozenset().union(*(yield from visit_all(free_vars, children(node))))
        binds = bound_vars(node)
        if binds:
            out = out - {v for v, _ in binds}
    return out


def subst_var(node: Core, name: str, repl: Core, fresh) -> Core:
    """Capture-avoiding substitution of `repl` for the free variable `name`. `fresh(base)` gives a new name."""
    repl_fv = free_vars(repl)

    @tree.shared
    def go(n):
        if name not in free_vars(n):        # nothing to replace below: no walk, and no binder renamed in vain
            return n
        if isinstance(n, Var):
            return repl
        binds = bound_vars(n)
        if not binds:
            return (yield call(map_children, n, go))
        names = [v for v, _ in binds]
        if name in names:
            return n
        for v in names:
            if v in repl_fv:
                new = fresh(v)
                n = rename_binder(n, v, new)
        return (yield call(map_children, n, go))
    return go(node)


def rename_binder(n: Core, old: str, new: str) -> Core:
    """The binder `n` with its bound variable `old` renamed `new`, in its body too."""
    @tree.shared
    def ren(x):
        if isinstance(x, Var) and x.name == old:
            return replace(x, name=new)
        if old in [v for v, _ in bound_vars(x)]:
            return x
        return (yield call(map_children, x, ren))
    body = map_children(n, ren)
    if isinstance(n, Comp):
        return replace(body, row=new if n.row == old else n.row, col=new if n.col == old else n.col)
    return replace(body, var=new)


# ---------------------------------------------------------------- building typed nodes
# Each builder takes an optional `like`: the node whose span and frames the new node reports.

def ibin(op: str, a: Core, b: Core, like=None) -> Core:
    return IBin(op, a, b, **at(like), ty=SCALAR_INDEX)


def vbin(op: str, a: Core, b: Core, like=None) -> Core:
    return VBin(op, a, b, **at(like), ty=VALUE)


def bracket(cond: Core, like=None) -> Core:
    return Bracket(cond, **at(like), ty=VALUE)


@tree.on_node
def guard_condition(factor: Core) -> Core | None:
    """The active condition of a bracket or its arithmetic complement."""
    while isinstance(factor, Conv):
        factor = factor.operand
    match factor:
        case Bracket(cond):
            return cond
        case (IBin('-', coefficient, right) | VBin('-', coefficient, right)):
            while isinstance(right, Conv):
                right = right.operand
            if isinstance(right, Bracket) and _is_exact_one(coefficient):
                return Not(right.cond, **at(factor), ty=BOOL)
    return None


@tree.on_node
def _is_exact_one(coefficient: Core) -> bool:
    from marble_quantum._native import math
    from marble_quantum.diagnostics import MarbleError
    from marble_quantum.syntax.formula_size import read_formula

    if free_vars(coefficient):
        return False
    try:
        return math.is_exact_one(read_formula(math.Formulas(), coefficient))
    except MarbleError as error:
        if error.code != 'too-large':
            raise
        return False


def int_index(v: int) -> Core:
    """An integer as an Index: a literal, negated when v < 0 (literals are nonnegative)."""
    return IntLit(v, ty=SCALAR_INDEX) if v >= 0 else INeg(IntLit(-v, ty=SCALAR_INDEX), ty=SCALAR_INDEX)


def conjunction(parts, like=None) -> Core:
    """parts[0] and parts[1] and ..., folded to the left; `parts` is not empty."""
    out = parts[0]
    for p in parts[1:]:
        out = And(out, p, **at(like), ty=BOOL)
    return out


def conjuncts(b: Core) -> list[Core]:
    """The parts of a left-or-right nested conjunction, left to right."""
    leaves = []
    pending = Stack([b])
    while pending:
        node = pending.pop()
        if isinstance(node, And):
            pending.extend((node.right, node.left))
        else:
            leaves.append(node)
    return leaves
