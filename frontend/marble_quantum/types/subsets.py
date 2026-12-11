"""Subsets into guards: the last pass of type checking, on the typed core AST, after which every binder ranges over a
plain Range or Product.

A subset type keeps all of its base type's values; its condition becomes a factor:
- [| s | i : {x : t | b}, j : u |] = [| [b(i)] * s | i : t, j : u |], and the same on the column side;
- sum c : {x : t | b}. M = sum c : t. [b(c)] * M, and dsum t : {x : t | b}. M = dsum t : t. [b(t)] * M;
- for Values, sum x : {x : t | b}. s = sum x : t. [b(x)] * s, and prod x : {x : t | b}. s = prod x : t. (if b(x)
  then s else 1);
- inside a product, z : {x : t1 | b} * t2 binds z : t1 * t2 with the guard b(z.1).
Several guards on one variable are joined with `and`, inner subsets first, then components left to right. A subset
never changes a matrix's size.
"""
from __future__ import annotations

from dataclasses import replace

from marble_quantum.syntax import core
from marble_quantum.syntax import tree
from marble_quantum.syntax.core import SCALAR_INDEX, VALUE, IndexT
from marble_quantum.syntax.traversal import call, iterative
from marble_quantum.types import rtypes as register_types


@iterative
def guards(register_type, access: core.Core, fresh, out: list | None = None, convert=None) -> list[core.Core]:
    """The guard conditions of a binder type t, for the variable (or component) `access`, appended to `out` (a new
    list if None), so that subsets nested k deep cost k. `convert` turns the subsets inside a condition into guards
    (guard_conversion: one memo for every condition, so that a part they share is converted once); to_guards, a memo
    for each condition, if None."""
    out = [] if out is None else out
    if isinstance(register_type, register_types.Subset):
        yield call(guards, register_type.base, access, fresh, out, convert)
        convert_condition = guard_conversion(fresh) if convert is None else convert
        cond = yield call(convert_condition, register_type.condition)
        out.append(core.subst_var(cond, register_type.variable, access, fresh))
    elif isinstance(register_type, register_types.Product):
        for k, comp in enumerate(register_type.components):
            yield call(guards, comp, core.Proj(access, k + 1, **core.at(access), ty=IndexT(register_types.shape(comp))), fresh, out, convert)
    return out


@iterative
def outer_names(register_type) -> set[str]:
    """Variables that the conditions of t mention besides their own subset variables: a binder of such a name is
    renamed, so that the guard moved under it does not capture the outer variable."""
    if isinstance(register_type, register_types.Subset):
        return (yield call(outer_names, register_type.base)) | (core.free_vars(register_type.condition) - {register_type.variable})
    if isinstance(register_type, register_types.Product):
        out = set()
        for c in register_type.components:
            out |= (yield call(outer_names, c))
        return out
    return set()


def bound_variable(name: str, t, node) -> core.Core:
    return core.Var(name, **core.at(node), ty=IndexT(register_types.shape(t)))


def to_guards(node: core.Core, fresh) -> core.Core:
    return guard_conversion(fresh)(node)


def guard_conversion(fresh, conditions_too: bool = False):
    """to_guards as a function whose memo is kept from one term to the next. With `conditions_too`, it also converts
    the conditions of the subsets it meets, so that a part shared by several terms or conditions is converted once (for
    comparing types, marble.types.written_types, where a binder's new name changes nothing; the check converts each
    condition with a memo of its own)."""
    convert = None

    @tree.shared  # a subterm used twice is rewritten once, and stays one node
    def convert_binder(node: core.Core) -> core.Core:
        """Share this conversion's fresh names and memo across its input nodes."""
        node = yield call(core.map_children, node, convert_binder)
        if isinstance(node, core.Comp):
            if not (register_types.has_subset(node.row_type) or register_types.has_subset(node.col_type)):
                return node
            outer = (yield call(outer_names, node.row_type)) | (yield call(outer_names, node.col_type))
            for v in (node.row, node.col):
                if v in outer:
                    node = core.rename_binder(node, v, fresh(v))
            body = node.body
            col_g = yield call(guards, node.col_type, bound_variable(node.col, node.col_type, node), fresh, convert=convert)
            row_g = yield call(guards, node.row_type, bound_variable(node.row, node.row_type, node), fresh, convert=convert)
            if col_g:
                body = core.vbin('*', core.bracket(core.conjunction(col_g, node), node), body, node)
            if row_g:
                body = core.vbin('*', core.bracket(core.conjunction(row_g, node), node), body, node)
            return replace(node, body=body, row_type=register_types.base(node.row_type), col_type=register_types.base(node.col_type))
        if isinstance(node, core.BINDERS):
            if not register_types.has_subset(node.rtype):
                return node
            if node.var in (yield call(outer_names, node.rtype)):
                node = core.rename_binder(node, node.var, fresh(node.var))
            gs = yield call(guards, node.rtype, bound_variable(node.var, node.rtype, node), fresh, convert=convert)
            if not gs:
                return replace(node, rtype=register_types.base(node.rtype))
            if isinstance(node, core.VSum):
                body = core.vbin('*', core.bracket(core.conjunction(gs, node), node), node.body, node)
            elif isinstance(node, core.VProd):
                one = core.Conv(core.IntLit(1, **core.at(node), ty=SCALAR_INDEX), **core.at(node), ty=VALUE)
                body = core.If(core.conjunction(gs, node), node.body, one, **core.at(node), ty=VALUE)
            elif isinstance(node, core.ISum):  # an integer's guard, a bracket as an integer (as_index)
                guard = replace(core.bracket(core.conjunction(gs, node), node), ty=SCALAR_INDEX)
                body = core.IBin('*', guard, node.body, **core.at(node), ty=SCALAR_INDEX)
            elif isinstance(node, core.IProd):
                body = core.If(core.conjunction(gs, node), node.body, core.IntLit(1, **core.at(node), ty=SCALAR_INDEX), **core.at(node), ty=SCALAR_INDEX)
            else:
                body = core.Scale(core.bracket(core.conjunction(gs, node), node), node.body, **core.at(node), ty=node.body.ty)
            return replace(node, body=body, rtype=register_types.base(node.rtype))
        return node
    if conditions_too:
        convert = convert_binder
    return convert_binder
