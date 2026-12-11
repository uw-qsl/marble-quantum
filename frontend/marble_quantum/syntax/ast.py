"""The surface AST: what the parser produces, before notation is expanded and operators are resolved.

Nodes are frozen dataclasses. `span` (where the node is written) and `frames` (the definition uses that start at the
node: a use of a definition gives its body's root one more) are excluded from equality, so two ASTs are equal when they
have the same structure. A body is one object wherever its definition is used, so a node's chain of uses is the frames
along its path from the program (marble.diagnostics.origins).
Literals are exact: `Num` holds an int and `Dec` a Fraction.

Operators whose meaning depends on types (`+ - * ^` and unary minus) are generic here; the type checker resolves them.
The core AST the checker produces is in `marble.syntax.core`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from marble_quantum.diagnostics import Frame, Span, Uses
from marble_quantum.syntax import tree
at = tree.at                       # the span and frames of a node, as keywords for a node built in its place


@dataclass(frozen=True)
class Node:
    span: Span | None = field(default=None, compare=False, repr=False, kw_only=True)
    frames: Uses | tuple[Frame, ...] = field(default=(), compare=False, repr=False, kw_only=True)


# ---------------------------------------------------------------- types

@dataclass(frozen=True)
class TRange(Node):
    size: 'Expr'


@dataclass(frozen=True)
class TQubits(Node):
    size: 'Expr'


@dataclass(frozen=True)
class TUnit(Node):
    pass


@dataclass(frozen=True)
class TName(Node):
    name: str


@dataclass(frozen=True)
class TSubset(Node):
    var: str
    base: 'Type'
    cond: 'Expr'


@dataclass(frozen=True)
class TProduct(Node):
    components: tuple['Type', ...]


Type = TRange | TQubits | TUnit | TName | TSubset | TProduct


# ---------------------------------------------------------------- expressions

@dataclass(frozen=True)
class Name(Node):
    name: str


@dataclass(frozen=True)
class Num(Node):
    value: int


@dataclass(frozen=True)
class Dec(Node):
    value: Fraction
    text: str = field(default='', compare=False)


@dataclass(frozen=True)
class ImLit(Node):
    pass


@dataclass(frozen=True)
class PiLit(Node):
    pass


@dataclass(frozen=True)
class BinOp(Node):
    """A binary operator: + - * / div mod @ xor & >> << ^."""
    op: str
    left: 'Expr'
    right: 'Expr'


@dataclass(frozen=True)
class Kron(Node):
    """An n-ary Kronecker product: a chain of `kron`."""
    factors: tuple['Expr', ...]


@dataclass(frozen=True)
class Neg(Node):
    operand: 'Expr'


@dataclass(frozen=True)
class Compare(Node):
    """== != < <= > >=; the notation forms != > >= are removed by expansion."""
    op: str
    left: 'Expr'
    right: 'Expr'


@dataclass(frozen=True)
class And(Node):
    left: 'Expr'
    right: 'Expr'


@dataclass(frozen=True)
class Or(Node):
    left: 'Expr'
    right: 'Expr'


@dataclass(frozen=True)
class Not(Node):
    operand: 'Expr'


@dataclass(frozen=True)
class If(Node):
    cond: 'Expr'
    then: 'Expr'
    else_: 'Expr'


@dataclass(frozen=True)
class Call(Node):
    """A use of a definition with arguments, `name(e, ..., e)`."""
    name: str
    args: tuple['Expr', ...]


@dataclass(frozen=True)
class Builtin(Node):
    """A built-in function: phase, bit, parity, sqrt, exp, log, conj, transpose. `bit` is notation, removed by
    expansion; `conj` of a matrix is notation, expanded by the type checker."""
    fn: str
    args: tuple['Expr', ...]


@dataclass(frozen=True)
class Lookup(Node):
    """`tbl[e1, ..., ek]`; after expansion there is exactly one index (a tuple when k >= 2)."""
    table: str
    args: tuple['Expr', ...]


@dataclass(frozen=True)
class Tuple(Node):
    items: tuple['Expr', ...]


@dataclass(frozen=True)
class Proj(Node):
    operand: 'Expr'
    index: int


@dataclass(frozen=True)
class Adjoint(Node):
    operand: 'Expr'


@dataclass(frozen=True)
class Bracket(Node):
    cond: 'Expr'


@dataclass(frozen=True)
class Binder(Node):
    name: str
    type: Type


# The column's variable where a comprehension is written with its row alone, `[| e | i : t |]`: the column is Unit, and
# its variable is one no program can write (a name starts with a letter), so no body reads it and it shadows no name.
ROW_ALONE = '_'


@dataclass(frozen=True)
class Comprehension(Node):
    body: 'Expr'
    row: Binder
    col: Binder


@dataclass(frozen=True)
class SumE(Node):
    """`sum x : t, ... . body`; after expansion it has exactly one binder."""
    binders: tuple[Binder, ...]
    body: 'Expr'


@dataclass(frozen=True)
class ProdE(Node):
    binders: tuple[Binder, ...]
    body: 'Expr'


@dataclass(frozen=True)
class DSumE(Node):
    binder: Binder
    body: 'Expr'


Expr = (Name | Num | Dec | ImLit | PiLit | BinOp | Kron | Neg | Compare | And | Or | Not | If | Call | Builtin | Lookup
        | Tuple | Proj | Adjoint | Bracket | Comprehension | SumE | ProdE | DSumE)


# ---------------------------------------------------------------- declarations and files

@dataclass(frozen=True)
class ParamDecl(Node):
    """`param a, b` or `param p >= k` (a minimum is written only on a parameter declared alone)."""
    names: tuple[str, ...]
    minimum: int | None = None


@dataclass(frozen=True)
class ConstDecl(Node):
    names: tuple[str, ...]


@dataclass(frozen=True)
class TableDecl(Node):
    name: str
    index_type: Type
    kind: str  # 'Index' or 'Value'
    entries: tuple[Expr, ...]
    # The Python door can infer the table's entry sort from its powers and the domain.
    infer_index: bool = field(default=False, compare=False, repr=False, kw_only=True)


@dataclass(frozen=True)
class TypeDecl(Node):
    name: str
    type: Type


@dataclass(frozen=True)
class DefDecl(Node):
    """`def name = body` (params is None) or `def name(x, ..., x) = body`."""
    name: str
    params: tuple[str, ...] | None
    body: Expr


@dataclass(frozen=True)
class UseDecl(Node):
    """`use name(t1, ..., tk)`, or `use name(t1, ..., tk) as q` when `qualifier` is q."""
    name: str
    args: tuple[Type, ...]
    qualifier: str | None = None


Decl = ParamDecl | ConstDecl | TableDecl | TypeDecl | DefDecl | UseDecl


@dataclass(frozen=True)
class Program(Node):
    decls: tuple[Decl, ...]
    result: Expr
    # every name the file writes (each name token, and each part of a dotted one) as the parser read them: the names a
    # fresh name avoids (marble.expand). Like a span, not compared.
    names_written: frozenset[str] = field(default=frozenset(), compare=False, repr=False, kw_only=True)


@dataclass(frozen=True)
class Library(Node):
    name: str
    params: tuple[str, ...]
    decls: tuple[Decl, ...]
    names_written: frozenset[str] = field(default=frozenset(), compare=False, repr=False, kw_only=True)


tree.install_tree_methods(Node)

# ---------------------------------------------------------------- generic traversal

# children(node): the direct child nodes, in field order; map_children(node, fn): a copy with fn applied to each
children, map_children = tree.traversal(Node, ('span', 'frames', 'names_written'))


def walk(node: Node):
    """Every node of a term once, in preorder."""
    return tree.walk(children, node)


def postorder(node: Node, done):
    """Every node of a term not in `done` once, each after its children (tree.postorder)."""
    return tree.postorder(children, node, done)
