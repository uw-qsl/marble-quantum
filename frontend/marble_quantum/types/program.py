"""What type checking produces: the checked program and its tables, and how types are described in messages."""
from __future__ import annotations

from dataclasses import dataclass, field

from marble_quantum._native import compiler
from marble_quantum.diagnostics import Sources
from marble_quantum.syntax import core
from marble_quantum.syntax.core import BoolT, IndexT, MatT, ValueT
from marble_quantum.syntax.text_parts import render_text, separated
from marble_quantum.syntax.traversal import iterative, visit_all
from marble_quantum.types import rtypes as register_types
from marble_quantum.types.domain import Constraint, Domain

PROMOTION_RULE = compiler.promotion_rule


@dataclass(frozen=True)
class Table:
    name: str
    index_type: object
    kind: str                              # 'Index' or 'Value'
    entries: tuple
    span: object = field(default=None, compare=False)


@dataclass(frozen=True)
class CheckedProgram:
    parameters: tuple[str, ...]
    constants: tuple[str, ...]
    tables: tuple[Table, ...]
    constraints: tuple[Constraint, ...]
    result: core.Core
    parameter_domain: Domain = field(compare=False)
    sources: Sources | None = field(default=None, compare=False)
    taken: frozenset = field(default=frozenset(), compare=False)
    constant_spans: dict = field(default_factory=dict, compare=False)  # each const's declaration's span, by name
    given: dict = field(default_factory=dict, compare=False)  # the sizes the program gives, by parameter (expand.given)

    def given_values(self) -> dict[str, int]:
        """Each given parameter's value: the size the program gives it."""
        return {p: g.value for p, g in self.given.items()}

    @property
    def result_type(self) -> MatT:
        return self.result.ty

    def domain(self) -> Domain:
        return self.parameter_domain

    def table(self, name: str) -> Table:
        return next(t for t in self.tables if t.name == name)


# ---------------------------------------------------------------- descriptions for messages

def shape_text(shape) -> str:
    return render_text(_shape_parts(shape))


@iterative
def _shape_parts(shape):
    if shape == register_types.SCALAR:
        return 'Index'
    return '(', separated(', ', (yield from visit_all(_shape_parts, shape))), ')'


def describe(ty) -> str:
    if isinstance(ty, IndexT):
        if ty.shape == register_types.SCALAR:
            return 'scalar Index'
        k = len(ty.shape)
        name = {2: 'pair', 3: 'triple'}.get(k, f'{k}-tuple')
        return f'{name} {shape_text(ty.shape)}'
    if isinstance(ty, BoolT):
        return 'Bool'
    if isinstance(ty, ValueT):
        return 'Value'
    if isinstance(ty, MatT):
        return f'matrix `{matrix_type_text(ty)}`'
    return str(ty)


def matrix_type_text(ty: MatT) -> str:
    return f'{register_types.show_in_message(ty.out)} <- {register_types.show_in_message(ty.inp)}'


# ---------------------------------------------------------------- expression types in rules and messages

def is_scalar_index(ty) -> bool:
    return isinstance(ty, IndexT) and ty.shape == register_types.SCALAR


def numeric(ty) -> bool:
    return isinstance(ty, ValueT) or is_scalar_index(ty)


def name_of(node) -> str | None:
    """A variable's, a parameter's or a literal's text, for a suggestion; None for anything longer."""
    if isinstance(node, (core.Var, core.Param)):
        return node.name
    return str(node.value) if isinstance(node, core.IntLit) else None


def promotion_reminder(node) -> str:
    """The reminder of the promotion rule, for a Value used where an Index or a Bool is needed."""
    return f'; {PROMOTION_RULE}' if isinstance(node.ty, ValueT) else ''


def division_of_names(node) -> tuple | None:
    """(a, b) where node is a / b of two Indices that are each a name or a literal."""
    if not (isinstance(node, core.VBin) and node.op == '/' and isinstance(node.left, core.Conv) and isinstance(node.right, core.Conv)):
        return None
    a, b = name_of(node.left.operand), name_of(node.right.operand)
    return (a, b) if a and b else None


def round_down(node) -> str:
    """What to write for a / b where an integer operation reads its operand: `a div b` keeps its floor."""
    names = division_of_names(node)
    return f'; to round down, write `{names[0]} div {names[1]}`' if names else ''


def equality_denominator(node) -> str:
    """A literal multiplier that clears this Value's denominator in an equality."""
    while isinstance(node, core.VNeg):
        node = node.operand
    if isinstance(node, core.DecLit) and node.value.denominator != 1:
        return str(node.value.denominator)
    if (isinstance(node, core.VBin) and node.op == '/' and isinstance(node.left, core.Conv)
            and isinstance(node.right, core.Conv) and isinstance(node.right.operand, core.IntLit)
            and node.right.operand.value):
        return str(node.right.operand.value)
    return ''


def boolean_hint(node) -> str:
    if isinstance(node.ty, BoolT):
        return '; a Bool becomes a Value with brackets, as in [b]'
    return ''
