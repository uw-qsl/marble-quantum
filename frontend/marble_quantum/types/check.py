"""The promotion rule lets a scalar Index supply a Value, as in this matrix body.

>>> from marble_quantum import check_source
>>> type(check_source('[| i | i, j : Range 2 |]').result.body).__name__
'Conv'

The checker resolves operators from their operands, checks declarations and
collects domain constraints. Subsets become guards before it returns the typed
program. Its World owns the size arithmetic for the check (marble.types.size).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from marble_quantum._native import math as native
from marble_quantum.diagnostics import MarbleError, error_at, number_in_message, origins, placed, walked
from marble_quantum.expand.scope import Expanded, FreshNames, free_set
from marble_quantum.syntax import ast
from marble_quantum.syntax import core
from marble_quantum.syntax import tree
from marble_quantum.syntax.bindings import binding, bound_references
from marble_quantum.syntax.core import VALUE, BoolT, MatT, ValueT
from marble_quantum.syntax.printer import expr as print_expr
from marble_quantum.syntax.traversal import call, iterative, visit_all
from marble_quantum.types import rtypes as register_types
from marble_quantum.types.binders import Binders
from marble_quantum.types.leaves import Leaves
from marble_quantum.types.domain import Constraint, compute_domain, learned_minimum
from marble_quantum.types.operators import Operators, unit
from marble_quantum.types.program import (CheckedProgram, Table, boolean_hint, describe, is_scalar_index,
                                          promotion_reminder)
from marble_quantum.types.size_world import BITS_PREFIX, World, literal_polynomial_power
from marble_quantum.types.sizes import parameter_size, to_size

# ---------------------------------------------------------------- scope

@dataclass(frozen=True)
class Scope:
    variables: dict                             # bound variable -> its plain register type
    in_entry: bool = False                 # checking a table entry

    def bind(self, name: str, register_type):
        return binding(self.variables, name, register_type)


class Checker(Leaves, Operators, Binders):
    def __init__(self, expanded: Expanded | None, budget=None):
        """`expanded`, the program to check; None for a type alone (StandaloneTypeChecker)."""
        self.expanded = expanded
        self.sources = expanded.sources if expanded is not None else None
        self.parameters: list[str] = []
        self.minimum: dict[str, tuple[int, object]] = {}
        self.constants: list[str] = []
        self.constant_spans: dict[str, object] = {}
        self.tables: dict[str, Table] = {}
        self.constraints: list[Constraint] = []
        self.checked: dict = {}
        self.checked_types: dict = {}
        self.as_index = tree.shared(self.read_as_index)  # a node used twice is read once, and is one node
        self.holds_a_bracket = tree.shared(self.read_holds_a_bracket)
        self.world = World(budget)  # the sizes of this program: marble_math's Context, on the empty domain until it is found

    # ------------------------------------------------------------ names and types

    def kind_of(self, name: str, scope: Scope) -> str | None:
        if name in scope.variables:
            return 'var'
        if name in self.parameters:
            return 'param'
        if name in self.constants:
            return 'const'
        if name in self.tables:
            return 'table'
        return None

    def written(self, node) -> str:
        sp = getattr(node, 'span', None)
        text = self.sources.get(sp.file) if (sp is not None and self.sources is not None) else None
        if text is not None and sp.end > sp.start:
            return ' '.join(text[sp.start:sp.end].split())
        from marble_quantum.syntax.printer import type_
        return type_(node)

    def type_in_message(self, register_type, written_type: ast.Type) -> str:
        """A register type as a message about its declaration writes it: `written_type`'s text, as the program wrote
        it, where the type's own text holds a number too long to write in full (register_types.show_in_message)."""
        return register_types.show_in_message(register_type, self.written(written_type))

    @walked
    def check_register_type(self, written_type: ast.Type, scope: Scope):
        """A register type (with Subsets) from an expanded surface type; records its domain constraints, every type the
        program writes, a table's index type too (a table indexed by Range (2^(n - m) - 2^(n - m) + 2) has the
        constant size 2, and n - m >= 0 only from here). Made once for each written type and the types of the variables
        it reads, as check_expression makes a term, and once for all the uses that bring it (a register type holds no
        use): a definition's binder types and a type alias are read at their first use and are the same objects at
        every other (their constraints are recorded there, once). Walked: a type alias's expansion
        is in the path of an error in a subset's condition."""
        key = (written_apart_from_uses(written_type), scope.in_entry,
               bound_references(free_set(written_type), scope.variables))
        hit = self.checked_types.get(key)
        if hit is not None:
            return hit[1]
        out = yield call(self.read_written_type, written_type, scope)
        self.checked_types[key] = (written_type, out)  # keep the type and its parts alive while their ids are a key
        return out

    @iterative
    def read_written_type(self, written_type: ast.Type, scope: Scope):
        """check_register_type's work on a written type it has not met."""
        if isinstance(written_type, ast.TRange):
            size = to_size(written_type.size, lambda n: self.kind_of(n, scope), world=self.world)
            source = f'`{self.written(written_type)}`'
            for m, node, written_m in size.exponents:
                if m.is_number and m.constant() < 0:
                    raise error_at('type', f'{source} has a negative exponent: c^m needs m >= 0', written_type)
                if not m.is_number:
                    self.learn(Constraint(written_m, 0, source, written_type.span, node=written_type))  # printed as written
            if size.size.is_number:
                if size.size.constant() < 1:
                    raise error_at('type', f'{source} has no values: a Range needs a size of at least 1', written_type)
            else:
                self.learn(Constraint(size.written, 1, source, written_type.span, node=written_type))  # printed as written
            return register_types.Range(size.size, written_type.size, size.written)
        if isinstance(written_type, ast.TProduct):
            return register_types.Product(tuple((yield from visit_all(self.check_register_type, written_type.components, scope))))
        if isinstance(written_type, ast.TUnit):
            return register_types.UNIT
        if isinstance(written_type, ast.TSubset):
            base = yield call(self.check_register_type, written_type.base, scope)
            with scope.bind(written_type.var, register_types.base(base)):
                cond = yield call(self.check_boolean, written_type.cond, scope, 'the condition of a subset')
            return register_types.Subset(written_type.var, base, cond)
        raise error_at('type', 'this type was not expanded', written_type)  # pragma: no cover

    def learn(self, c: Constraint) -> None:
        """Record a constraint of the domain. The sizes are compared on the domain as far as it is known: a constraint
        that alone gives a parameter a least value says it of every size from here on (the program's domain is inside
        it)."""
        self.constraints.append(c)
        least = learned_minimum(c)
        if least is not None:
            self.world.learn({least[0]: least[1]})

    # ------------------------------------------------------------ conversions and expectations

    def value(self, node: core.Core, what: str) -> core.Core:
        """node as a Value: a scalar Index is converted; anything else is error[type]."""
        if isinstance(node.ty, ValueT):
            return node
        if is_scalar_index(node.ty):
            return core.Conv(node, **core.at(node), ty=VALUE)
        raise error_at('type', f'{what} must be a Value, but it is a {describe(node.ty)}' + boolean_hint(node), node)

    def number(self, node: core.Core, what: str) -> core.Core:
        """node as a number: a scalar Index or a Value; anything else is error[type]."""
        if isinstance(node.ty, ValueT) or is_scalar_index(node.ty):
            return node
        raise error_at('type', f'{what} must be a number, but it is a {describe(node.ty)}' + boolean_hint(node), node)

    def natural(self, node: core.Core) -> bool:
        """node, a scalar Index, is a natural number: by its form (naturals under + * div mod xor & shifts, natural
        powers, parity and sums), or, reading parameters alone, decided >= 0 on the domain as far as the check knows it
        (2^(n - 1) on n >= 1). An integer power's exponent must be one; else the power is the number's."""
        if natural_by_form(node):
            return True
        return self.world.nonnegative_polynomial(node, lambda context: polynomial_in(context, node), dict(self.world.learned)) is True

    def unproved_power(self, entries):
        """The first Index power whose exponent is not known to be natural on the domain."""
        for power in tree.walk(lambda n: n if n is entries else core.children(n), entries):
            if isinstance(power, core.IPow) and not unit(power.base) and not self.natural(power.exp):
                return power
        return None

    def require_natural_powers(self, table: Table) -> None:
        """A text Index table's entries have one integer value throughout the program's domain."""
        power = self.unproved_power(table.entries)
        if power is None:
            return
        params = sorted({y.name for y in core.walk(power.exp) if isinstance(y, core.Param)})
        least = self.world.past_the_last_negative(lambda context: polynomial_in(context, power.exp)) if len(params) == 1 else None
        bound = f'; `param {params[0]} >= {number_in_message(least)}` gives it' if least is not None else ''
        raise error_at('type', f'an entry of the Index table `{table.name}` holds a power whose exponent is not proved at least '
                               f'0 on the domain{bound}', power)

    def scalar_index(self, node: core.Core, what: str, hint: str = '') -> core.Core:
        """node as a scalar Index, for a position: what is an integer by its form is one. `hint`, what to write
        instead."""
        node = self.as_index(node)
        if is_scalar_index(node.ty):
            return node
        extra = promotion_reminder(node)
        raise error_at('type', f'{what} must be a scalar Index, but it is a {describe(node.ty)}{extra}{hint}', node)

    @iterative
    def check_boolean(self, e: ast.Expr, scope: Scope, what: str) -> core.Core:
        node = yield call(self.check_expression, e, scope)
        if not isinstance(node.ty, BoolT):
            extra = promotion_reminder(node)
            raise error_at('type', f'{what} must be a Bool, but it is a {describe(node.ty)}{extra}', node)
        return node

    # ------------------------------------------------------------ declarations

    def declarations(self, decls) -> None:
        for declaration in decls:
            if isinstance(declaration, ast.ParamDecl):
                for name in declaration.names:
                    if name.startswith(BITS_PREFIX):
                        raise error_at('def', f'`{name}` is reserved: sizes use names that start with `{BITS_PREFIX}` for '
                                              f'the bit lengths a range analysis keeps symbolic', declaration)
                    self.parameters.append(name)
                    if declaration.minimum is not None:
                        self.minimum[name] = (declaration.minimum, declaration)
                        self.world.learn({name: declaration.minimum})
            elif isinstance(declaration, ast.ConstDecl):
                self.constants.extend(declaration.names)
                self.constant_spans.update(dict.fromkeys(declaration.names, declaration.span))
            elif not isinstance(declaration, ast.TableDecl):  # pragma: no cover
                raise error_at('def', 'this declaration was not expanded', declaration)

    def table(self, declaration: ast.TableDecl) -> None:
        scope = Scope({}, in_entry=True)
        index_type = self.check_register_type(declaration.index_type, Scope({}))
        if register_types.has_subset(index_type):
            raise error_at('type', f'table `{declaration.name}` is indexed by a subset type; a subset is allowed only as the '
                                   f'type of a bound variable', declaration.index_type)
        if not register_types.axes(index_type):  # Unit or a product of Units: no index reads its entry
            raise error_at('type', f'table `{declaration.name}` is indexed by '
                                   f'`{self.type_in_message(index_type, declaration.index_type)}`, '
                                   f'which has no axes: it has no index to look up', declaration.index_type,
                           helps=(f'index it by `Range 1`, whose only value is 0, and look its entry up with '
                                  f'`{declaration.name}[0]`',))
        if register_types.mentions_parameter(index_type):
            syms = [f'`{s}`' for s in sorted(register_types.cardinality(index_type).free_parameters())
                    or sorted(register_types.size_symbols(index_type))]
            raise error_at('table-size', f'dynamic multiplicity: the size of table `{declaration.name}` grows with '
                                         f'{", ".join(syms[:-1])}{" and " if len(syms) > 1 else ""}{syms[-1]}',
                           declaration.index_type,
                           label=f'one entry per value of `{self.type_in_message(index_type, declaration.index_type)}`',
                           notes=('a program defines its matrix at every `n` from a fixed number of data values, its consts\n'
                                  'and its fixed-size tables (static multiplicity). Data that grows with the size, such as\n'
                                  'one random or measured coupling per site, is outside MARBLE.',),
                           helps=('if the entries follow a rule, write them as a formula of the index, such as the modular\n'
                                  'hash `((137 * p * p + 59 * p + 11) mod 101) / 101 - 1/2`, one value per site',
                                  'or repeat a fixed-size table along the sites: `hz[p mod 10]` on `table hz : Range 10 ->\n'
                                  'Value`; either compiles'))
        n = register_types.count(index_type)
        if len(declaration.entries) != n:
            raise error_at('table-length', f'table `{declaration.name}` on '
                                           f'`{self.type_in_message(index_type, declaration.index_type)}` needs '
                                           f'{number_in_message(n)} entr{"y" if n == 1 else "ies"}, one per value, but '
                                           f'lists {len(declaration.entries)}', declaration)
        entries = [self.check_expression(e, scope) for e in declaration.entries]
        kind = declaration.kind
        if kind == 'Index':
            indices = [self.scalar_index(node, f'an entry of the Index table `{declaration.name}`') for node in entries]
            if declaration.infer_index and self.unproved_power(indices) is not None:
                kind = 'Value'
            else:
                entries = indices
        if kind == 'Index':
            for node in entries:
                if self.holds_a_bracket(node) and any(isinstance(x, core.Param) for x in core.walk(node)):
                    raise error_at('type', f'an entry of the Index table `{declaration.name}` is an integer in parameters and their '
                                           'powers: a bracket or an `if` cannot read a parameter there; write it where '
                                           'the table is read', node)
            entries = [self.compiler_index(node) for node in entries]
        else:
            entries = [self.value(node, f'an entry of the Value table `{declaration.name}`') for node in entries]
        self.tables[declaration.name] = Table(declaration.name, index_type, kind, tuple(entries), declaration.span)

    # ------------------------------------------------------------ expressions

    @walked
    def check_expression(self, expression: ast.Expr, scope: Scope) -> core.Core:
        """e's typed core term, made once for each node and the types of the variables it reads: a subterm used twice
        is checked once and is one core node."""
        bindings = bound_references(free_set(expression), scope.variables)
        key = id(expression), scope.in_entry, bindings
        hit = self.checked.get(key)
        if hit is not None:
            return hit[1]
        handler = getattr(self, 'check_' + type(expression).__name__)
        out = yield call(handler, expression, scope)
        self.checked[key] = (expression, out)  # keep the expression alive while its id is a key
        return out

    def make_node(self, cls, e, ty, *args) -> core.Core:
        return cls(*args, **core.at(e), ty=ty)

    def check_Call(self, e, scope):  # pragma: no cover - expansion removes every use
        raise error_at('def', f'`{e.name}` was not expanded', e)

    # ------------------------------------------------------------ the program

    def run(self) -> CheckedProgram:
        program = self.expanded.program
        self.declarations(program.decls)
        tables = [decl for decl in program.decls if isinstance(decl, ast.TableDecl)]
        if any(decl.infer_index for decl in tables):
            # Shapes determine the domain independently of entry values. A Python table's inferred sort is needed
            # while checking the result, so read these ranges first, through the normal checker and its cache.
            for written in ast.walk(program):
                if isinstance(written, ast.TRange):
                    self.check_register_type(written, Scope({}))
        for table in tables:
            self.table(table)
        result = self.check_expression(program.result, Scope({}))
        if not isinstance(result.ty, MatT):
            raise error_at('type', f"the program's result must be a matrix, but it is a {describe(result.ty)}", result)
        for table in self.tables.values():
            if table.kind == 'Index':
                self.require_natural_powers(table)
        from marble_quantum.types.subsets import to_guards
        fresh = FreshNames(self.expanded.taken)
        result = to_guards(result, fresh.fresh)
        constraints = list(self.constraints)
        for parameter in self.parameters:
            if parameter in self.minimum:
                k, declaration = self.minimum[parameter]
                constraints.append(Constraint(parameter_size(parameter, self.world), k, f'`param {parameter} >= {k}`', declaration.span))
        constraints = placed_constraints(distinct_constraints(constraints), program)
        domain = compute_domain(tuple(self.parameters), tuple(constraints))
        if domain.empty:  # no parameter value to compute at: error[domain] here, not a refusal later
            raise domain.empty_error()
        given = self.expanded.given
        bad = domain.failing({parameter: argument.value for parameter, argument in given.items()})
        if bad is not None:  # a size the program gives, outside the domain: at the use that gave it
            names = bad.expression.free_parameters()
            parameter, argument = next((name, arg) for name, arg in given.items() if name in names)
            notes = (f'{bad.source} is at {bad.span.where()}',) if bad.span is not None else ()
            raise MarbleError('domain', f'`{argument.call}` gives {parameter} = {number_in_message(argument.value)}, '
                                        f'outside the program\'s domain: {bad.source} needs {bad.text_in_message()}',
                              argument.span, notes)
        return CheckedProgram(tuple(self.parameters), tuple(self.constants), tuple(self.tables.values()), tuple(constraints),
                              result, domain, self.sources, frozenset(fresh.taken), self.constant_spans, given)


def written_apart_from_uses(written_type: ast.Type) -> tuple:
    """A written type's identity apart from the uses that brought it: a use of a type alias or of a definition is the
    type it holds with the use's frames on its root (marble.expand.scope.used), so every use gives this same key (the
    node's class, its span and its parts, each part by identity)."""
    parts = (getattr(written_type, name) for name in type(written_type).tree_fields)
    return type(written_type), id(written_type.span), *map(id, parts)


def natural_by_form(expression: core.Core) -> bool:
    """A natural number by its form: a literal at least 0, a variable's axis, a parameter, and what + * div mod xor &
    and the shifts of a natural, an integer power, parity and an Index sum or product make of naturals."""
    @tree.shared
    def is_natural(node: core.Core) -> bool:
        """Keep the shared-node cache local to this question."""
        if isinstance(node, core.IntLit):
            return node.value >= 0
        if isinstance(node, (core.Var, core.Param, core.Parity)):
            return True
        if isinstance(node, core.Proj):
            return (yield call(is_natural, node.operand))
        if isinstance(node, core.Tuple):
            for item in node.items:
                if not (yield call(is_natural, item)):
                    return False
            return True
        if isinstance(node, core.IBin):
            if node.op in ('<<', '>>'):
                return (yield call(is_natural, node.left))
            if node.op == '&':
                return (yield call(is_natural, node.left)) or (yield call(is_natural, node.right))
            return node.op != '-' and (yield call(is_natural, node.left)) and (yield call(is_natural, node.right))
        if isinstance(node, core.IPow):
            return (yield call(is_natural, node.base))
        if isinstance(node, (core.ISum, core.IProd)):
            return (yield call(is_natural, node.body))
        return False
    return is_natural(expression)


def missing_polynomial(value):
    return value is None or isinstance(value, native.Error)


def core_reading(node: core.Core):
    """A core term's node as a polynomial reads it (polynomial_in)."""
    if isinstance(node, core.IntLit):
        return 'number', node.value
    if isinstance(node, core.Param):
        return 'parameter', node.name
    if isinstance(node, core.INeg):
        return 'negation', node.operand
    if isinstance(node, core.IBin) and node.op in ('+', '-', '*'):
        return node.op, node.left, node.right
    if isinstance(node, core.IPow) and isinstance(node.exp, core.IntLit) and node.exp.value >= 0:
        return 'power', node.base, node.exp.value
    return None


def polynomial_in(context, expression, reading=core_reading):
    """e as a polynomial of context, where it is one in the parameters (literals, + - * and natural literal powers), else
    None; an Error where a budget stops it. Each node is made once. `reading(node)` says what a node is: ('number', v),
    ('parameter', name), ('negation', x), ('+' | '-' | '*', left, right), ('power', base, k), ('same', x) for a node
    that is x (a name of a definition), or None; a core term's by default (the decorator reads its own syntax)."""
    @tree.shared
    def polynomial_of(node):
        """Build and memoize only within the native context of this question."""
        read = reading(node)
        match read:
            case ('number', value):
                return context.constant(value)
            case ('parameter', name):
                return context.param(name)
            case ('same', inner):
                return (yield call(polynomial_of, inner))
            case ('negation', operand):
                left = yield call(polynomial_of, operand)
                return left if missing_polynomial(left) else -left
            case ('power', base, exponent):
                left = yield call(polynomial_of, base)
                return left if missing_polynomial(left) else literal_polynomial_power(context, left, exponent)
            case (op, left_node, right_node):
                left, right = (yield call(polynomial_of, left_node)), (yield call(polynomial_of, right_node))
                if missing_polynomial(left) or missing_polynomial(right):
                    return left if missing_polynomial(left) else right
                return left + right if op == '+' else left - right if op == '-' else left * right
        return None
    return polynomial_of(expression)


def distinct_constraints(constraints):
    seen, out = set(), []
    for c in constraints:
        key = (c.expression.text(), c.bound)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def placed_constraints(constraints, prog: ast.Program) -> list[Constraint]:
    """Each constraint with the chain of definition uses that brought its type in, found in one pass."""
    found = origins([prog], [c.node for c in constraints if c.node is not None], ast.children)
    return [replace(c, origin=found[id(c.node)], node=None) if c.node is not None else c for c in constraints]


def check(expanded: Expanded, budget=None) -> CheckedProgram:
    try:
        return Checker(expanded, budget).run()
    except MarbleError as err:
        raise placed(err, [expanded.program], ast.children)


class StandaloneTypeChecker(Checker):
    """A checker of types alone, outside any program: every name a parameter, but the variables a type binds and the
    tables given (`tables`, each name to its expanded declaration, whose index type is read when a guard looks the table
    up). For comparing two library uses' type arguments before their program is checked
    (marble.types.written_types), and for tests and tools."""

    def __init__(self, tables: dict | None = None):
        super().__init__(None)
        self.declarations = tables or {}

    def kind_of(self, name, scope):
        if name in scope.variables:
            return 'var'
        return 'table' if name in self.declarations else 'param'

    @iterative
    def check_Lookup(self, e, scope):
        declaration = self.declarations.get(e.table)
        if declaration is not None and e.table not in self.tables:
            index_type = yield call(self.check_register_type, declaration.index_type, Scope({}))
            self.tables[e.table] = Table(e.table, index_type, declaration.kind, (), declaration.span)
        return (yield call(super().check_Lookup, e, scope))


def read_register_type(t: ast.Type):
    """The register type of an expanded surface type read alone (StandaloneTypeChecker), its subsets kept."""
    return StandaloneTypeChecker().check_register_type(t, Scope({}))
