"""The range of an index expression written as text, in the scope of a program (`marble ranges`)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from marble_quantum.analysis.ranges import range_of, width
from marble_quantum.cycle_collection import without_cycle_collection
from marble_quantum.diagnostics import MarbleError, Sources
from marble_quantum.expand.defs import Expander
from marble_quantum.expand.scope import Expanded, free_names
from marble_quantum.syntax import core
from marble_quantum.syntax.parser import parse_expr, parse_program, parse_type
from marble_quantum.syntax.traversal import iterative, visit_all
from marble_quantum.types import rtypes as register_types
from marble_quantum.types.check import Checker, Scope
from marble_quantum.types.decide import Decider
from marble_quantum.types.domain import Domain, compute_domain
from marble_quantum.types.program import describe


@dataclass(frozen=True)
class ScopedRange:
    expression: core.Core                 # the checked expression
    variable_types: dict              # the register type of each variable in scope
    domain: Domain
    range: object                # Interval, Unknown, or a tuple of those
    width: object


@without_cycle_collection
def range_in_program(text: str, name: str, expr_text: str, var_specs=(), lib_dirs=(), sources=None,
                     path=None, fixed_sizes: bool = False) -> ScopedRange:
    """The range of `expr_text` in the scope of a program: its declarations and definitions, the variables of
    `var_specs` ((name, type text) pairs), and every variable the program binds at a single type. A size given through
    a definition's argument is its parameter (marble.expand.given), unless `fixed_sizes`."""
    sources = sources if sources is not None else Sources()
    sources.add(name, text)
    expander = Expander(sources, Path(path) if path is not None else None, lib_dirs, fixed_sizes)
    parsed = parse_program(text, name)
    expander.note_names(parsed.names_written)
    program = expander.run(parsed, name)
    checker = Checker(Expanded(program, sources, frozenset(expander.fresh.taken), name, expander.given))
    checked = checker.run()

    binding_types = {}
    for node in core.walk(checked.result):
        for variable, register_type in core.bound_vars(node):
            types = binding_types.setdefault(variable, [])
            # Two distinct types already establish ambiguity. Further bindings
            # cannot restore a unique type or require another size comparison.
            if len(types) < 2 and not any(register_types.types_equal(previous, register_type) for previous in types):
                types.append(register_type)
    variable_types = {name: types[0] for name, types in binding_types.items() if len(types) == 1}
    ambiguous = {name for name, types in binding_types.items() if len(types) > 1}
    program_constraint_count = len(checker.constraints)
    for k, (variable, type_text) in enumerate(var_specs):
        file = f'<--var {k + 1}>'
        sources.add(file, type_text)
        expander.check_binder(variable, None)
        t = expander.type_(parse_type(type_text, file), expander.env())
        # A supplied type contributes its constraints, e.g. Range N requires N >= 1.
        variable_types[variable] = register_types.base(checker.check_register_type(t, Scope({})))
        ambiguous.discard(variable)
    sources.add('<-e>', expr_text)
    surface_expression = parse_expr(expr_text, '<-e>')
    for variable in sorted(free_names(surface_expression)):
        if variable in ambiguous:
            raise MarbleError('usage', f'`{variable}` is bound at several types in the program; give its type with '
                                       f'--var {variable}:TYPE')
    expression = checker.check_expression(expander.expr(surface_expression, expander.env(variable_types)), Scope(variable_types))
    if not isinstance(expression.ty, core.IndexT):
        raise MarbleError('type', f'range analysis is for Index expressions, but this is a {describe(expression.ty)}',
                          expression.span)
    domain = checked.domain()
    if len(checker.constraints) > program_constraint_count:
        domain = compute_domain(domain.parameters, domain.constraints + tuple(checker.constraints[program_constraint_count:]))
    interval = range_of(expression, variable_types, domain, checked.tables)

    @iterative
    def component_widths(x):
        """Use the domain of this query for every component of its result."""
        return tuple((yield from visit_all(component_widths, x))) if isinstance(x, tuple) else width(x, Decider(domain))
    used = {variable: variable_types[variable] for variable in sorted(core.free_vars(expression))}
    return ScopedRange(expression, used, domain, interval, component_widths(interval))
