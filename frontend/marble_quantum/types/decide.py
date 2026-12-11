""">>> n = Size.parameter('n')
>>> Decider.with_minima({'n': 2}).nonnegative(n - 2)
True
>>> Decider().nonnegative(n - 2) is None
True

marble_math decides signs on the box containing the program's domain.
A World owns the size arithmetic and the contexts for these decisions
(marble.types.size_world).
"""
from __future__ import annotations

from marble_quantum.types.size import Size
from marble_quantum.types import size_world
from marble_quantum.types.size_world import World, bits_argument


class _Unknown:
    """The answer when a question cannot be decided."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return 'Unknown'

    __str__ = __repr__


Unknown = _Unknown()


class Decider:
    def __init__(self, domain=None):
        self.set_minima(dict(domain.minima) if domain is not None else {}, getattr(domain, 'world', None))

    @classmethod
    def with_minima(cls, minima: dict, world: World | None = None) -> 'Decider':
        d = cls()
        d.set_minima(dict(minima), world)
        return d

    def set_minima(self, minima: dict, world: World | None = None) -> None:
        """Decide on the box of these minima, in `world`'s meter (the program's, when it has one)."""
        self.minima = minima
        self.world = world or World()

    def size(self, x) -> Size:
        """x as a size of this decider's World."""
        return Size.from_value(x, self.world)

    def nonnegative(self, expression) -> bool | None:
        """True if e >= 0 for every parameter value in the domain, False if e < 0 for all of them, else None."""
        expression = self.size(expression)
        value = expression.constant()
        if value is not None:
            return value >= 0
        verdict = self.world.nonnegative(expression.text(), self.minima)
        return verdict if verdict is not None else self._by_atoms(expression)

    def _by_atoms(self, expression: Size) -> bool | None:
        """The answer when e reads a ceil(log2 x) (marble.types.size_world), which marble_math sees as a natural
        number: each is at least the bit length of the least value that x has on the domain, so shift it by that much
        and ask again. The least value is x at the minima when x is a polynomial (a value of the minima's bits, not of
        a power of them)."""
        shifts = {}
        for name in expression.polynomial.parameter_names():
            argument = size_world.bits_argument(name)
            if argument is None:
                continue
            x = Size(self.world, argument)
            if not is_polynomial(x):
                continue
            least = x.value_at({p: self.minima.get(p, 0) for p in x.free_parameters()})
            if least >= 2 and self.nonnegative(x - least) is True:
                shifts[name] = (int(least) - 1).bit_length()
        return self.world.nonnegative(expression.text(), self.minima, shifts) if shifts else None

    def less_equal(self, a, b) -> bool | None:
        return self.nonnegative(self.size(b) - self.size(a))

    def equal(self, a, b) -> bool:
        """a = b everywhere on the domain: the decider proves a - b both ways."""
        return self.nonnegative(self.size(a) - self.size(b)) is True and self.nonnegative(self.size(b) - self.size(a)) is True

    def minimum(self, xs):
        return self._extreme(xs, lambda a, b: self.less_equal(a, b))

    def maximum(self, xs):
        return self._extreme(xs, lambda a, b: self.less_equal(b, a))

    def _extreme(self, xs, better_or_equal):
        xs = [self.size(x) for x in xs]
        for x in xs:
            if all(better_or_equal(x, y) for y in xs):
                return x
        return Unknown


def is_polynomial(e) -> bool:
    """e is a polynomial in the parameters: no power, floor or ceiling."""
    return all(f.symbol[0] == 'param' and bits_argument(f.symbol[1]) is None
               for _, factors in Size.from_value(e).terms() for f, _ in factors)


def coefficients_nonnegative(e) -> bool:
    """e is a polynomial in the parameters with nonnegative coefficients: the test that keeps a range analysis to
    exponents and divisors that are plainly natural numbers."""
    return is_polynomial(e) and all(coefficient >= 0 for coefficient, _ in Size.from_value(e).terms())
