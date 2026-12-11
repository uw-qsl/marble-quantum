"""A size is an integer expression in the parameters of a program.

>>> n = Size.parameter('n')
>>> ((n + 1) * (n - 1)).text()
'n^2 - 1'

marble_math expands polynomials into one standard spelling. Equal polynomials
then have equal strings, which a Size uses for equality and hashing.
A World owns a marble_math context for a program's check and a separate context
for each domain it asks questions on (marble.types.size_world). The stored text
is independent of the domain. The decider can also prove equality on a domain.
"""
from __future__ import annotations

from fractions import Fraction

from marble_quantum._native import math as native
from marble_quantum.types import size_world
from marble_quantum.types.size_world import World, raised


class Size:
    """The canonical text of a polynomial of a World, and, if the size is to be printed as the program wrote it, that
    text (`shown`: a string, or a function that makes it on demand, marble.types.sizes)."""
    __slots__ = ('world', '_text', 'shown')

    def __init__(self, world: World, text: str, shown=None):
        self.world, self._text, self.shown = world, text, shown

    @property
    def polynomial(self) -> native.Poly:
        return self.world.polynomial(self._text)

    def text(self) -> str:
        """The canonical text, which equal sizes share. It does not depend on the domain, so it is the same in every
        World."""
        return self._text

    # ---------------------------------------------------------------- making sizes

    @staticmethod
    def from_value(value, world: World | None = None) -> 'Size':
        if isinstance(value, Size):
            return value if world is None or value.world is world else value.in_world(world)
        world = world or World()
        return world.size(world.constant(value))

    @staticmethod
    def parameter(name: str, world: World | None = None) -> 'Size':
        world = world or World()
        return world.size(world.parameter(name))

    @staticmethod
    def power(base, exponent: 'Size') -> 'Size':
        """base^exponent for an int base >= 0 or a Size that is one parameter."""
        world = exponent.world
        b = base if isinstance(base, int) else world.polynomial(base.text())
        return world.size(world.power(b, exponent.polynomial))

    @staticmethod
    def floor_quotient(numerator: 'Size', divisor: 'Size') -> 'Size':
        """floor(numerator / divisor), for a divisor at least 1. Terms whose integer coefficients a constant divisor
        divides are taken out of the floor, exactly, since floor(x + k) = floor(x) + k for an integer k:
        floor(2^n / 2 - 1) is floor(2^n / 2) - 1."""
        world = numerator.world
        numerator_polynomial, divisor_polynomial = numerator.polynomial, world.polynomial(divisor.text())
        constant_divisor = divisor.constant()
        pulled, kept = [], []
        if isinstance(constant_divisor, int):
            for coefficient, factors in numerator_polynomial.terms():
                (pulled if coefficient.denominator == 1 and coefficient.numerator % constant_divisor == 0 else kept).append(
                    (coefficient, factors))
        if not pulled:
            return world.size(world.floor_quotient(numerator_polynomial, divisor_polynomial))
        out = world.zero()
        for coefficient, factors in pulled:
            out = raised(out + world.monomial(coefficient / constant_divisor, factors))
        rest = world.zero()
        for coefficient, factors in kept:
            rest = raised(rest + world.monomial(coefficient, factors))
        return world.size(world.as_index(raised(out + world.floor_quotient(rest, divisor_polynomial)) if kept else out))

    @staticmethod
    def bits_atom(x: 'Size') -> 'Size':
        """The size standing for ceil(log2 x), a natural number (marble.types.size_world)."""
        return x.world.size(x.world.bits(x.polynomial))

    def in_world(self, world: World) -> 'Size':
        return self if world is self.world else Size(world, self._text, self.shown)

    # ---------------------------------------------------------------- arithmetic

    def _operand(self, other):
        if isinstance(other, Size):
            return self.world.polynomial(other.text())
        if isinstance(other, (int, Fraction)):
            return self.world.constant(other)
        return NotImplemented

    def _binary(self, other, operation):
        b = self._operand(other)
        if b is NotImplemented:
            return NotImplemented
        return self.world.size(raised(operation(self.polynomial, b)))

    def __add__(self, other):
        return self._binary(other, lambda a, b: a + b)

    __radd__ = __add__

    def __sub__(self, other):
        return self._binary(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return self._binary(other, lambda a, b: b - a)

    def __mul__(self, other):
        return self._binary(other, lambda a, b: a * b)

    __rmul__ = __mul__

    def __neg__(self):
        return self.world.size(raised(-self.polynomial))

    def __pow__(self, k):
        if isinstance(k, Size):  # a parameter to a power
            return Size.power(self, k)
        if not isinstance(k, int) or k < 0:
            return NotImplemented
        return self.world.size(self.world.literal_power(self.polynomial, k)) if k != 1 else self

    def __rpow__(self, base):
        return Size.power(base, self) if isinstance(base, int) else NotImplemented

    # ---------------------------------------------------------------- comparison

    def constant(self):
        """The value of a size with no parameter, as an int or a Fraction, else None."""
        poly = self.polynomial
        if not poly.is_constant():
            return None
        value = poly.constant_value()
        return int(value) if value.denominator == 1 else value

    @property
    def is_number(self) -> bool:
        return self.polynomial.is_constant()

    def __eq__(self, other):
        if isinstance(other, (int, Fraction)):
            return self.constant() == other
        if not isinstance(other, Size):
            return NotImplemented
        return self._text == other._text

    def __hash__(self):
        text = self._text
        return hash(int(text)) if text.lstrip('-').isdigit() else hash(text)

    def __int__(self):
        value = self.constant()
        if value is None or isinstance(value, Fraction):
            raise TypeError(f'{self} is not an integer')
        return value

    def __repr__(self) -> str:
        from marble_quantum.types.sizes import display
        return f'Size({display(self)})'

    # ---------------------------------------------------------------- reading a size

    def free_parameters(self) -> frozenset:
        """The parameters the size mentions, through the exponents of its powers and the arguments of its ceilings."""
        names = self.polynomial.parameter_names()
        for name in names:
            if size_world.bits_argument(name) is not None:
                return _ceiling_parameters(self.world, names)
        return names

    def terms(self) -> list:
        """[(coefficient, factors)] as the Poly gives them."""
        return self.polynomial.terms()

    def value_at(self, values: dict):
        """The size's exact value at integer values of its parameters (a Fraction where it is not an integer)."""
        return _evaluate(self.world, self.polynomial, values)

    def at_least(self, values: dict, bound: int) -> bool:
        """Whether the size is at least `bound` at integer values of its parameters, decided as the compiler decides a
        size at a target: the values are substituted symbolically and the sign decided, so a power too large to build
        stays an atom and is never computed (2^(n - 40) at n = 2^100 is the atom 2^(2^100 - 40)). A size with a
        ceiling's parameter is evaluated exactly instead (value_at)."""
        names = self.polynomial.parameter_names()
        if any(size_world.bits_argument(name) is not None for name in names):
            return self.value_at(values) >= bound
        world = self.world
        at = {world.parameter(name): raised(world.context.parse(str(values[name]), 'index')) for name in names}
        image = raised(world.context.substitute(self.polynomial, at)) if at else self.polynomial
        if (value := image.constant_value()) is not None:
            return Fraction(value) >= bound
        verdict = world.nonnegative(str(raised(image - world.constant(bound))), {})
        if verdict is None:
            from marble_quantum.diagnostics import MarbleError, number_in_message
            raise MarbleError('domain', f'cannot decide that {self} >= {number_in_message(bound)} at '
                              + ', '.join(f'{p} = {number_in_message(v)}' for p, v in sorted(values.items())))
        return verdict


def _ceiling_parameters(world: World, names: frozenset) -> frozenset:
    """Resolve each ceiling name to the names in its argument, once."""
    out, seen = set(), set()
    pending = list(names)
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        argument = size_world.bits_argument(name)
        if argument is None:
            out.add(name)
        else:
            pending.extend(world.polynomial(argument).parameter_names())
    return frozenset(out)


def _evaluate(world: World, poly: native.Poly, values: dict):
    """Evaluate with the supplied parameters and the values of any ceilings."""
    names = iter(poly.parameter_names())
    at = {}
    pending = None
    while True:
        for name in names:
            argument = size_world.bits_argument(name)
            if argument is None:
                at[world.parameter(name)] = values[name]
                continue
            if pending is None:
                pending = []
                ceiling_values = {}
            if name in ceiling_values:
                at[world.parameter(name)] = ceiling_values[name]
                continue
            pending.append((poly, names, at, name))
            poly = world.polynomial(argument)
            names = iter(poly.parameter_names())
            at = {}
            break
        else:
            value = raised(world.context.evaluate(poly, at))
            if not pending:
                return int(value) if value.denominator == 1 else value
            poly, names, at, name = pending.pop()
            bits = max(int(value) - 1, 0).bit_length()
            ceiling_values[name] = bits
            at[world.parameter(name)] = bits
