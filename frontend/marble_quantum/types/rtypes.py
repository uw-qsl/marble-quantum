""">>> from marble_quantum import type_from_text
>>> types_equal(type_from_text('Range 4'), type_from_text('Qubits 2'))
True
>>> values(UNIT)
[()]

Register types keep product nesting for a variable's projections. A matrix
uses the flattened sequence of axes, which determines entry order. Range
stores the size and its written spelling. Its World owns the size arithmetic
(marble.types.size). Subset conditions become guards during checking.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from marble_quantum.diagnostics import shorten_long_numbers
from marble_quantum.syntax import tree
from marble_quantum.syntax.text_parts import render_text, separated
from marble_quantum.syntax.traversal import Stack, Visits, call, iterative, visit_all
from marble_quantum.types.size import Size
from marble_quantum.types.sizes import exponent_of_two, size_text, sizes_equal


@dataclass(frozen=True)
class Range:
    size: Size
    written: object = field(default=None, compare=False)   # the program's own expression of the size, if any
    # the size as it is printed: a power of a sum stays unexpanded, since its canonical form can be far longer than
    # the program's text ((n - 1)^500 + 1 expands to 501 terms)
    shown: Size | None = field(default=None, compare=False)

    def written_text(self) -> str | None:
        """The size as the program wrote it, printed on demand: a definition used twice doubles the text (2^k for k
        nested uses), a cost that a type which is never shown should not pay."""
        if self.written is None or isinstance(self.written, str):
            return self.written
        from marble_quantum.syntax.printer import expr
        return expr(self.written)


@dataclass(frozen=True)
class Product:
    components: tuple

    def __post_init__(self):
        assert len(self.components) != 1


UNIT = Product(())


@dataclass(frozen=True)
class Subset:
    """{var : base | cond}, with cond a core Bool expression in var. Removed by marble.types.subsets."""
    variable: str
    base: object
    condition: object


tree.install_tree_methods(Range, Product, Subset)


SCALAR = 'scalar'


def printed_size(t: Range) -> Size:
    """The size of a Range as it is printed: as written (unexpanded) where the program wrote it, else the canonical."""
    return t.size if t.shown is None else t.shown


def types_equal(first, second) -> bool:
    """Whether a and b, types without subsets, are one type: Ranges of one size (Range 4 is Qubits 2), products of
    equal components in order. False for a subset, which marble.types.written_types compares."""
    pending = Visits(((first, second),))
    for a, b in pending:
        if isinstance(a, Range) and isinstance(b, Range):
            if not sizes_equal(a.size, b.size):
                return False
        elif isinstance(a, Product) and isinstance(b, Product) and len(a.components) == len(b.components):
            pending.visit(zip(a.components, b.components))
        else:
            return False
    return True


def axes(t) -> list:
    """The Range components of a type, its axes, flat, in order: none for Unit."""
    if isinstance(t, Range):
        return [t]
    leaves = []
    pending = Stack([t])
    while pending:
        part = pending.pop()
        if isinstance(part, Subset):
            pending.append(part.base)
        elif isinstance(part, Product):
            pending.visit(part.components)
        else:
            leaves.append(part)
    return leaves


def flat(*types):
    """A matrix's type of the axes of `types` in order: one axis its Range, several their flat product,
    none Unit. Nested and flat products list their values in the same order."""
    leaves = [a for t in types for a in axes(t)]
    return leaves[0] if len(leaves) == 1 else Product(tuple(leaves))


@iterative
def base(t):
    """The type without its subset guards: the type whose values a variable bound at t ranges over. Kept on a subset
    or a product once made, so that subsets nested k deep cost k, not k^2."""
    return call(_without_subsets, t) if isinstance(t, (Subset, Product)) else t


@tree.on_node
def _without_subsets(t):
    if isinstance(t, Subset):
        return (yield call(base, t.base))
    components = yield from visit_all(base, t.components)
    return t if all(a is b for a, b in zip(t.components, components)) else Product(tuple(components))


def has_subset(t) -> bool:
    if isinstance(t, Range):
        return False
    pending = Visits((t,))
    for part in pending:
        if isinstance(part, Subset):
            return True
        if isinstance(part, Product):
            pending.visit(part.components)
    return False


@iterative
def shape(t):
    """The Index shape of a variable of type t: SCALAR for a Range, a tuple of shapes for a product."""
    return SCALAR if isinstance(t, Range) else call(_shape, t)


@tree.on_node
def _shape(t):
    while isinstance(t, Subset):
        t = t.base
    if isinstance(t, Range):
        return SCALAR
    return tuple((yield from visit_all(shape, t.components)))


@iterative
def cardinality(t) -> Size:
    """|t|, the number of values."""
    return t.size if isinstance(t, Range) else _cardinality(t)


def _cardinality(t):
    t = yield call(base, t)
    if isinstance(t, Range):
        return t.size
    sizes = yield from visit_all(cardinality, t.components)  # multiplied in the first size's World, on its check's meter
    out = sizes[0] if sizes else Size.from_value(1)
    for size in sizes[1:]:
        out = out * size
    return out


@iterative
def concrete(t, params: dict):
    """The type with its sizes evaluated at concrete parameter values (sizes become numbers)."""
    t = yield call(base, t)
    if isinstance(t, Range):
        return Range(Size.from_value(int(t.size.value_at(params))))
    return Product(tuple((yield from visit_all(concrete, t.components, params))))


def count(t, params: dict | None = None) -> int:
    return int(cardinality(t).value_at(params or {}))


@iterative
def values(t, params: dict | None = None) -> list:
    """The values of t in their order: increasing for a Range; lexicographic, first component slowest,
    for a product (a value of a product is a tuple, nested as the product is)."""
    t = yield call(base, t)
    if isinstance(t, Range):
        return list(range(count(t, params)))
    return list(itertools.product(*(yield from visit_all(values, t.components, params))))


def size_symbols(t) -> set:
    """The parameters that the sizes of t mention."""
    return set().union(*(axis.size.free_parameters() for axis in axes(t)))


def mentions_parameter(t) -> bool:
    return bool(size_symbols(t))


def show(register_type) -> str:
    """MARBLE text for a type; Range (2^m) with a symbolic m is shown as Qubits m."""
    return render_text(_show(register_type))


@iterative
def _show(register_type):
    if isinstance(register_type, Subset):
        return f'{{{register_type.variable} : ', (yield call(_show, register_type.base)), ' | ...}'
    if isinstance(register_type, Range):
        e = exponent_of_two(register_type.size)
        if e is not None and e.free_parameters():
            return 'Qubits ' + _atom(size_text(e), e)
        return 'Range ' + _atom(size_text(printed_size(register_type)), printed_size(register_type))
    if not register_type.components:
        return 'Unit'
    parts = []
    for component in register_type.components:
        part = yield call(_show, component)
        parts.append(('(', part, ')') if isinstance(component, Product) and component.components else part)
    return separated(' * ', parts)


def show_in_message(register_type, as_written: str | None = None) -> str:
    """The type as a message writes it: as `show` does where its numbers are short enough to write in full; where one
    is not, as the program wrote it (`as_written`, from a caller whose message is about that written type), else with
    that number shortened (marble.diagnostics.number_in_message): `Range (2^20000)`, or `Range 3980276840...3406309376
    (6021 digits)`, never its 6021 digits."""
    text = show(register_type)
    shortened = shorten_long_numbers(text)
    if shortened == text or as_written is None:
        return shortened
    return shorten_long_numbers(as_written)


def _atom(text: str, e: Size) -> str:
    if text.isidentifier() or text.isdigit():
        return text
    return f'({text})'
