"""The typing rules of the leaves: names, literals, tuples, projections and lookups. Unit is the empty
product: a value with no axes has no Index to read."""
from __future__ import annotations

from marble_quantum.syntax.traversal import Visits, call, iterative
from marble_quantum.types import only_item
from marble_quantum.diagnostics import error_at
from marble_quantum.syntax import ast
from marble_quantum.syntax import core, tree
from marble_quantum.syntax.core import SCALAR_INDEX, VALUE, IndexT
from marble_quantum.types import rtypes as register_types
from marble_quantum.types.program import describe, promotion_reminder

# The help of a Unit read as an Index: Unit is the empty product, with no axes.
UNIT_HELP = 'Write Range 1 for an axis whose only value is 0.'


def no_axes(shape) -> bool:
    """An Index shape with no axes, Unit's or a product of Units' (the shape of Unit * Unit is ((), ()))."""
    pending = Visits((shape,))
    for component in pending:
        if component == register_types.SCALAR:
            return False
        pending.visit(component)
    return True


class Leaves:
    """Leaf rules of the Checker (check.py). Uses self.check_expression, self.make_node, self.kind_of and self.tables."""

    def check_Name(self, expression: ast.Name, scope) -> core.Core:
        kind = self.kind_of(expression.name, scope)
        if kind == 'var':
            t = scope.variables[expression.name]
            if no_axes(register_types.shape(t)):
                raise error_at('type', f'`{expression.name}` is of type {register_types.show_in_message(t)}, which has no axes: it has no Index to read. '
                                       f'{UNIT_HELP}', expression)
            return self.make_node(core.Var, expression, IndexT(register_types.shape(t)), expression.name)
        if kind == 'param':
            return self.make_node(core.Param, expression, SCALAR_INDEX, expression.name)
        if kind == 'const':
            return self.make_node(core.Const, expression, VALUE, expression.name)
        if kind == 'table':
            raise error_at('type', f'`{expression.name}` is a table; look up an entry with `{expression.name}[...]`', expression)
        raise error_at('def', f'`{expression.name}` is not defined', expression)

    def check_Num(self, e: ast.Num, scope) -> core.Core:
        return self.make_node(core.IntLit, e, SCALAR_INDEX, e.value)

    def check_Dec(self, e: ast.Dec, scope) -> core.Core:
        return self.make_node(core.DecLit, e, VALUE, e.value)

    def check_ImLit(self, e, scope):
        return self.make_node(core.Im, e, VALUE)

    def check_PiLit(self, e, scope):
        return self.make_node(core.Pi, e, VALUE)

    @iterative
    def check_Tuple(self, expression: ast.Tuple, scope) -> core.Core:
        items = []
        for item in expression.items:
            checked = yield call(self.check_expression, item, scope)
            items.append((yield call(self.as_index, checked)))
        for x in items:
            if not isinstance(x.ty, IndexT):
                extra = promotion_reminder(x)
                raise error_at('type', f'a tuple holds Index expressions, but this is a {describe(x.ty)}{extra}', x)
        items = tuple(self.compiler_index(x) if x.ty.shape == register_types.SCALAR else x for x in items)
        return self.make_node(core.Tuple, expression, IndexT(tuple(x.ty.shape for x in items)), items)

    @iterative
    def check_Proj(self, projection: ast.Proj, scope) -> core.Core:
        operand = yield call(self.check_expression, projection.operand, scope)
        if not (isinstance(operand.ty, IndexT) and operand.ty.shape != register_types.SCALAR):
            raise error_at('type', f'projection `.{projection.index}` needs a tuple Index, but this is a {describe(operand.ty)}', operand)
        if projection.index > len(operand.ty.shape):
            raise error_at('type', f'projection `.{projection.index}` of a {describe(operand.ty)}, which has only '
                                   f'{len(operand.ty.shape)} components', projection)
        if no_axes(operand.ty.shape[projection.index - 1]):
            raise error_at('type', f'component {projection.index} of this {describe(operand.ty)} is of type Unit, which has no axes: '
                                   f'it has no Index to read. {UNIT_HELP}', projection)
        return self.make_node(core.Proj, projection, IndexT(operand.ty.shape[projection.index - 1]), operand, projection.index)

    @iterative
    def check_Lookup(self, lookup: ast.Lookup, scope) -> core.Core:
        if scope.in_entry:
            raise error_at('type', 'a table entry cannot look up a table; entries use literals, parameters and '
                                   '(in a Value table) consts', lookup)
        table = self.tables.get(lookup.table)
        if table is None:
            raise error_at('type', f'`{lookup.table}` is not a table', lookup)
        # A table over no axes, which Checker.table refuses, wants the shape (), which no index has.
        want = register_types.shape(table.index_type)
        arg = only_item(lookup.args, 'lookup index')
        index = yield call(self.as_index, (yield call(self.check_expression, arg, scope)))
        if not isinstance(index.ty, IndexT) or not tree.equal_fields(index.ty.shape, want):
            extra = promotion_reminder(index)
            raise error_at('type', f'table `{lookup.table}` is indexed by `{register_types.show_in_message(table.index_type)}`, so its index must be a '
                                   f'{describe(IndexT(want))}, but it is a {describe(index.ty)}{extra}', index)
        if table.kind == 'Index':
            return self.make_node(core.ILookup, lookup, SCALAR_INDEX, lookup.table, index)
        return self.make_node(core.VLookup, lookup, VALUE, lookup.table, index)
