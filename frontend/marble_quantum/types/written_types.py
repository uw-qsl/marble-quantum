"""Whether two types as a program writes them are one type: the question two uses of a library ask before they share
an instance (marble.expand.libraries). They are one type when they hold the same values of one base type, and that is
decided as far as their texts decide it:

- their base types are equal (rtypes.types_equal: sizes by their canonical forms, so Range 4 is Qubits 2; products in
  order);
- their conditions on those values, every guard of their subsets joined (subsets.guards: nested subsets, and a guard
  on a component of a product), are one condition up to the names of variables (a variable is read by where it is
  bound), the two sides of an equation, the order, grouping and repetition of guards joined by `and` and of those
  joined by `or`, and a comparison of a term with itself (x == x and x <= x hold, x < x does not), so that a type
  whose guards all hold is its base.

So {x : Range 2 | x == 0} is {y : Range 2 | 0 == y}, {y : {x : Range 4 | x < 3} | y > 0} is
{x : Range 4 | 0 < x and x < 3}, ((A and B) or (A and B)) and C is A and B and C, and {x : Range 2 | x == x} is
Range 2; {x : Range 2 | x == 1} is another type, and so is any pair that only arithmetic makes equal (x < 2 and
x <= 1). Two types that differ are never one; two equal ones written further apart are two, and an instance of the
library at each is right (used without a qualifier, the library then brings its names in twice, which is an error). A
type the type checker cannot read alone (a size or a guard that is an error) is one type only with a type written
exactly alike.

The work is linear in the size of the two types' conditions, each part used at several places counted once: their
guards are made with one conversion of subsets for all of them (subsets.guard_conversion), and a part reached by one
path is numbered by itself, at no cost for the binders around it. A part reached by several paths under binders (a
definition's body used twice inside a sum) is numbered once for each list of distances to the binders of the
variables it reads, each time at the cost of those variables. That is why a join used
at several places (a definition's guard used twice) is compared as one guard, whole: the members of a join are merged
into an enclosing join of its operation only where it is written once (merging a shared join into each of its users
would copy it once per user: the joins p_k = p_(k-1) and x == k, joined by `or`, would cost n^2), and the members of a
repeated join (the A and B of (A and B) or (A and B)) only where at least two of its repetitions are written out, the
copy paid by the work of the smaller one.
"""
from __future__ import annotations

from dataclasses import fields

import itertools

from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import ast
from marble_quantum.syntax import core
from marble_quantum.syntax import tree
from marble_quantum.syntax.core import IndexT
from marble_quantum.syntax.traversal import call, gather, iterative, visit_all
from marble_quantum.types import rtypes as register_types
from marble_quantum.types.check import Scope, StandaloneTypeChecker
from marble_quantum.types.subsets import guard_conversion, guards

# The name the value of a type takes in its condition: no program can write it, so no binder of a condition has it.
VALUE = '(the value of the type)'
# Absent from `levels`: a variable no enclosing binder binds.
UNBOUND = object()


def are_one_type(left_type: ast.Type, right_type: ast.Type, tables: dict) -> bool:
    """Whether the expanded types a and b are one type (this module's rules). `tables` maps the name of each table
    declared so far to its expanded declaration, for a guard that looks one up."""
    first_equal_node = tree.share_equal_nodes(ast.Node)
    if first_equal_node(left_type) is first_equal_node(right_type):  # written alike: one type, read or not
        return True
    reader = StandaloneTypeChecker(tables)
    try:
        first, second = reader.check_register_type(left_type, Scope({})), reader.check_register_type(right_type, Scope({}))
        if not register_types.types_equal(register_types.base(first), register_types.base(second)):
            return False
        counter = itertools.count(1)

        def fresh(name: str) -> str:
            """Number fresh binders for this pair of types only."""
            return f'({name} {next(counter)})'
        convert = guard_conversion(fresh, conditions_too=True)
        first_guards, second_guards = (guards(t, core.Var(VALUE, ty=IndexT(register_types.shape(t))), fresh, convert=convert)
                                       for t in (first, second))
        keys = ConditionKeys(first_guards + second_guards)
        return keys.of_guards(first_guards) == keys.of_guards(second_guards)
    except MarbleError:
        return False
    finally:
        # Release this check's marble_math context (World, marble.types.size).
        reader.world.release()


class ConditionKeys:
    """A number for each condition of a list of guards, one number for two conditions that are one up to this module's
    rules, from the numbers of its children; a join of `and` or `or` is numbered by the set of what it joins. A bound
    variable is numbered by the distance to its binder (its de Bruijn index), so a node reached by several paths is
    numbered once for each list of those distances of the variables free in it; a node reached by one path, once.
    `guards`, every guard the numbers are asked of, give how many times each part is used, and which parts are reached
    by one path (used once, in a part reached by one path)."""

    def __init__(self, guards: list):
        self.numbers: dict = {}
        self.made: dict = {}
        self.kept: list = []    # the nodes numbered, so that their ids are not reused
        self.joins: dict = {}   # the number of each join of two or more members: its operation and its members
        self.holds, self.fails = self.number(('holds',)), self.number(('fails',))
        self.uses = dict.fromkeys(map(id, guards), 0)
        seen, stack = set(), list(guards)
        for guard in guards:
            self.uses[id(guard)] += 1
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            for child in core.children(node):
                self.uses[id(child)] = self.uses.get(id(child), 0) + 1
                stack.append(child)
        self.one_path = {id(guard) for guard in guards if self.uses[id(guard)] == 1}
        seen, stack = set(), list(guards)
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            for child in core.children(node):
                if id(node) in self.one_path and self.uses[id(child)] == 1:
                    self.one_path.add(id(child))
                stack.append(child)

    def number(self, key: tuple) -> int:
        return self.numbers.setdefault(key, len(self.numbers))

    def of_guards(self, guards: list) -> int:
        """The number of the condition the guards put on the value: the guards joined, `holds` for none."""
        return self.joined(core.And, guards, {}, 0)[0]

    @iterative
    def condition_number(self, n: core.Core, levels: dict, depth: int) -> int:
        return (yield call(self.numbered, n, levels, depth))[0]

    @iterative
    def numbered(self, node: core.Core, levels: dict, depth: int) -> tuple:
        """(n's number, what n gives an enclosing join of the other operation to merge or None, whether n is a join
        whose members its own parts gave), where `levels` gives the depth at which each enclosing binder binds its
        variable, and `depth` the binders around n."""
        if not levels or id(node) in self.one_path:
            context = None  # reached in one context only
        else:
            context = tuple(sorted((v, depth - levels[v]) for v in core.free_vars(node) if v in levels))
        made = self.made.get((id(node), context))
        if made is None:
            made = self.made[(id(node), context)] = yield call(self.make, node, levels, depth)
            self.kept.append(node)
        return made

    @iterative
    def make(self, n: core.Core, levels: dict, depth: int) -> tuple:
        if isinstance(n, (core.And, core.Or)):
            return (yield call(self.joined, type(n), [n.left, n.right], levels, depth))
        return (yield call(self.made_number, n, levels, depth)), None, False

    @iterative
    def made_number(self, node: core.Core, levels: dict, depth: int) -> int:
        if isinstance(node, core.Var):
            if node.name in levels:
                return self.number(('bound', depth - levels[node.name]))
            return self.number(('value',) if node.name == VALUE else ('free', node.name))
        if isinstance(node, core.Not):
            operand = yield call(self.condition_number, node.operand, levels, depth)
            return self.fails if operand == self.holds else self.holds if operand == self.fails else \
                self.number(('not', operand))
        if isinstance(node, (core.Eq, core.Le, core.Lt)):
            left, right = (yield call(self.condition_number, node.left, levels, depth)), (yield call(self.condition_number, node.right, levels, depth))
            if left == right and isinstance(node.left.ty, IndexT):
                return self.fails if isinstance(node, core.Lt) else self.holds
            sides = tuple(sorted((left, right))) if isinstance(node, core.Eq) else (left, right)
            return self.number((type(node).__name__, *sides))
        if isinstance(node, core.BINDERS):  # its variable bound in `levels` while its body is numbered, then as before
            outer = levels.get(node.var, UNBOUND)
            levels[node.var] = depth + 1
            try:
                body = yield call(self.condition_number, node.body, levels, depth + 1)
            finally:
                if outer is UNBOUND:
                    del levels[node.var]
                else:
                    levels[node.var] = outer
            return self.number((type(node).__name__, (yield call(self.of_register, node.rtype)), body))
        return self.number((type(node).__name__, *(yield from gather((call(self.of_field, getattr(node, f.name), levels, depth)
                                                               for f in fields(node) if f.compare)))))

    @iterative
    def joined(self, cls, parts: list, levels: dict, depth: int) -> tuple:
        """`parts` joined by cls (And or Or), as numbered: the set of what they join, walking through each part used
        once that is a join of cls, and merging the members a part used once gives (a repeated join of the other
        operation, below); without the parts that change nothing (`holds` in an And), and one that decides it
        (`fails`). A join that comes to one member that is a join of the other operation, given by at least two parts
        written out each with members of its own, gives that member's members to merge."""
        unit, zero = (self.holds, self.fails) if cls is core.And else (self.fails, self.holds)
        members, written_out, stack = set(), {}, list(parts)
        while stack:
            part = stack.pop()
            once = self.uses[id(part)] == 1
            if once and isinstance(part, cls):
                stack.append(part.right)
                stack.append(part.left)
                continue
            number, merged, own_members = yield call(self.numbered, part, levels, depth)
            if once and merged is not None and merged[0] is cls:
                for member in merged[1]:
                    members.add(member)
                continue
            members.add(number)
            if once and own_members:
                written_out[number] = written_out.get(number, 0) + 1
        members.discard(unit)
        if zero in members:
            return zero, None, False
        if len(members) <= 1:
            single = next(iter(members), unit)
            join = self.joins.get(single)
            repeated = join is not None and join[0] is not cls and written_out.get(single, 0) >= 2
            return single, join if repeated else None, False
        members = frozenset(members)
        number = self.number((cls.__name__, members))
        self.joins.setdefault(number, (cls, members))
        return number, None, True

    @iterative
    def of_field(self, value, levels: dict, depth: int):
        if isinstance(value, core.Core):
            return (yield call(self.condition_number, value, levels, depth))
        if isinstance(value, tuple):
            return tuple((yield from visit_all(self.of_field, value, levels, depth)))
        return value

    @iterative
    def of_register(self, t) -> int:
        """A binder's register type, which a condition holds once its subsets are guards: a Range by its size's
        canonical text, a product by its components in order."""
        if isinstance(t, register_types.Range):
            return self.number(('Range', t.size.text()))
        return self.number(('Product', tuple((yield from visit_all(self.of_register, t.components)))))
