"""The marble_math Contexts that sizes live in.

A size is an index polynomial of a Context (marble.types.size). A Context has a domain (the parameters' minima), and a
budget's refusal ends everything done in it, so a World is made for each program's check and for each question the
domain answers (the decider's, a range analysis's). A check's Context has the empty domain, since the domain is what
the check finds out: there an exponent `n - 1` of a parameter's power stays the opaque `pow(d, n - 1)`, which the
Context of a domain with n >= 1 reads as the power.

Every marble_math failure is a value, raised here as a front-end diagnostic: a budget's refusal is error[too-large] at
the site marble_math names (tests/ledger/refusal_sites.tsv), a question left undecided is error[domain], and any other
failure is an internal error.
"""
from __future__ import annotations

import atexit
import weakref
from fractions import Fraction

from marble_quantum._native import math as native
from marble_quantum.diagnostics import MarbleError, refusal


def raised(value, node=None):
    """`value`, or the diagnostic that a marble_math Error is."""
    if not isinstance(value, native.Error):
        return value
    if value.resource is not None:
        raise refusal(value.site, value.resource, value.used, value.allowed, value.message, node, from_math=True)
    if value.code == native.ErrorCode.domain:  # a question marble_math leaves undecided that the front end needed
        raise MarbleError('domain', f'marble_math could not decide: {value.message}', getattr(node, 'span', None), node=node)
    raise RuntimeError(f'marble_math: {value.message}')  # misuse, a parse of text it printed, an internal error: a bug


# ceil(log2 x) is not a polynomial, so a width that keeps it symbolic (marble.analysis.widths) is a parameter of a name
# no program writes (it is reserved: the checker refuses a declaration of it), standing for the bit length of x - 1. Its
# argument is kept here as text, and the name is the same for equal arguments in every World.
_UNPRINTED = '<not printed: '  # marble_math's marker of a text past the text budget (Lexer.h's kUnprinted)
BITS_PREFIX = 'Bits__ceil_log2__'
_BITS: dict[str, str] = {}
_BITS_NAMES: dict[str, str] = {}


def bits_argument(name: str):
    """The text of x if `name` is the parameter standing for ceil(log2 x), else None."""
    return _BITS.get(name)


def minima_text(minima: dict) -> str:
    return ', '.join(f'{p} >= {k}' for p, k in sorted(minima.items()) if k > 0)


def literal_polynomial_power(context, base, exponent: int):
    """Use the native power directly when its unsigned 32-bit argument fits.
    The native literal reader accepts arbitrarily long exponents and handles
    constant powers and polynomial degree refusals before narrowing them."""
    if exponent.bit_length() <= 32:
        return context.pow(base, exponent)
    # The scalar reader builds a literal polynomial power. The index reader
    # may instead intern an unevaluated integer operation on a compound base.
    text = str(base)
    if text.startswith(_UNPRINTED):
        # A Size already has printable text. An optional sign proof can build
        # a larger intermediate directly in its context and remain undecided.
        return None
    return context.parse(f'({text})^{exponent}', 'scalar')


class World:
    """The marble_math Context a check's sizes live in, and the Contexts of the domains that decide on them.

    A size is a text, canonical in this Context, which gives no parameter a minimum, so a text never depends on what
    the check has learned of its domain and reads the same in any World. A question that needs the domain goes to a
    Context of that domain with a meter of its own: `nonnegative(text, minima)`. `learned` holds what the check has found
    out about its domain so far (the minima its constraints give on their own), the domain sizes are compared on. A
    released World holds no native value, since nanobind reports any still alive when the interpreter ends."""
    _live: weakref.WeakSet = weakref.WeakSet()

    def __init__(self, budget=None):
        self.budget = budget if budget is not None else native.Budget()
        self.context = native.Context(native.Domain(""), self.budget)
        self.learned: dict = {}
        self._polynomials: dict = {}
        self._deciding: dict = {}
        self._verdicts: dict = {}
        self._kept: list = []
        self._work = 0
        self.runs: dict = {}  # (a constraint's size text, its bound) -> where it fails (marble.types.domain)
        World._live.add(self)

    def learn(self, minima: dict) -> None:
        """Records minima that a constraint of the checked program gives these parameters, keeping the largest."""
        for p, k in minima.items():
            self.learned[p] = max(k, self.learned.get(p, 0))

    def release(self) -> None:
        self._polynomials.clear()
        self._deciding.clear()
        self._verdicts.clear()
        self.runs.clear()
        self.context = None
        self.budget = None

    # ---------------------------------------------------------------- polynomials and their texts

    def polynomial(self, text: str) -> native.Poly:
        """The polynomial that `text` (the canonical text of a size, in any World) is here."""
        hit = self._polynomials.get(text)
        if hit is None:
            hit = self._polynomials[text] = raised(self.context.parse(text, 'index'))
        return hit

    def size(self, poly: native.Poly, shown=None):
        """The Size of a polynomial of this World. A size is its canonical text, so one past the text budget, whose text
        is only marble_math's marker (the same for sizes of one shape), is refused: it is no size a program can
        write, and the compiler reads its shapes from that text (as `fe.text` refuses a formula's)."""
        from marble_quantum.types.size import Size
        text = str(poly)
        if text.startswith(_UNPRINTED):
            raise refusal('fe.text', 'text_size', None, self.context.budget.text_size, f'a size {text[len(_UNPRINTED):-1]}',
                          getattr(shown, 'node', None))
        self._polynomials.setdefault(text, poly)
        return Size(self, text, shown)

    # ---------------------------------------------------------------- values

    def constant(self, value) -> native.Poly:
        return self.context.constant(Fraction(value))

    def zero(self) -> native.Poly:
        return self.constant(0)

    def monomial(self, coefficient, factors) -> native.Poly:
        """coefficient * the product of factor^k for the (factor, k) of a term of a Poly of this World."""
        out = self.constant(coefficient)
        for factor, k in factors:
            out = raised(out * (factor if k == 1 else raised(self.context.pow(factor, k))))
        return out

    def parameter(self, name: str) -> native.Poly:
        return raised(self.context.param(name))

    def power(self, base, exponent: native.Poly) -> native.Poly:
        """base^exponent for a literal base c >= 1 or a parameter's Poly: the power where marble_math decides the exponent
        nonnegative for every natural (any exponent, for a prime base), else the opaque pow(base, exponent), which a
        Context of a domain that decides it reads as the power."""
        return raised(self.context.opaque('pow', [base, self.as_index(exponent)]))

    def literal_power(self, base: native.Poly, k: int) -> native.Poly:
        return raised(literal_polynomial_power(self.context, base, k))

    def as_index(self, poly: native.Poly) -> native.Poly:
        """poly as an index value: itself, or its text read as one (a scalar polynomial of integer values)."""
        return poly if poly.sort == 'index' else raised(self.context.parse(str(poly), 'index'))

    def floor_quotient(self, numerator: native.Poly, divisor: native.Poly) -> native.Poly:
        return raised(self.context.opaque('div', [self.as_index(numerator), self.as_index(divisor)]))

    def bits(self, x: native.Poly) -> native.Poly:
        """The parameter standing for ceil(log2 x), a natural number."""
        text = str(x)
        name = _BITS_NAMES.get(text)
        if name is None:
            name = _BITS_NAMES[text] = f'{BITS_PREFIX}{len(_BITS)}'
            _BITS[name] = text
        return self.parameter(name)

    # ---------------------------------------------------------------- decisions

    def nonnegative(self, text: str, minima: dict, shifts: dict | None = None):
        """True if the size `text` is >= 0 everywhere on the box of `minima`, False if it is < 0 everywhere, else None. A
        parameter of `shifts` ({name: k}) is replaced by itself plus k first. The Context of a domain has a meter of its
        own: marble_math reads c^(n - K) on n >= K as a coefficient of K bits, and a budget it meets there is reported at the question, and the Context is made again."""
        def shifted_polynomial(context):
            """Read this text and its parameter shifts in the decision context."""
            poly = context.parse(text, 'index')
            if shifts and not isinstance(poly, native.Error):
                poly = context.substitute(poly, {context.param(n): context.param(n) + k for n, k in shifts.items()})
            return poly
        return self._nonnegative((text, tuple(sorted((shifts or {}).items()))), shifted_polynomial, minima)

    def nonnegative_polynomial(self, node, make, minima: dict):
        """The sign decision for the polynomial `make(context)` builds in the decider's Context (None where it is no polynomial),
        keyed by the node rather than a text: a term shared k levels deep is built once, while its text is 2^k long."""
        self._kept.append(node)  # so that its id is not reused
        return self._nonnegative(id(node), make, minima, node)

    def _nonnegative(self, question, make, minima: dict, node=None):
        key = tuple(sorted((p, k) for p, k in minima.items() if k > 0))
        memo = (key, question)
        if memo in self._verdicts:
            return self._verdicts[memo]
        context = self._deciding.get(key)  # never the check's own Context: a budget the decider meets ends only its own
        if context is None:
            context = self._deciding[key] = native.Context(native.Domain(minima_text(dict(key))), self.budget)
        poly = make(context)
        tri = poly if poly is None or isinstance(poly, native.Error) else native.nonneg(poly, required=True)
        verdict = None
        if isinstance(tri, native.Error):
            self._work += context.work_spent
            self._deciding.pop(key, None)
            # An exponent outside the polynomial representation can still be kept open as a value power.
            if tri.resource != 'exponent':
                raised(tri, node)
        elif tri is not None:
            verdict = True if tri == native.Tri.true_ else False if tri == native.Tri.false_ else None
        self._verdicts[memo] = verdict
        return verdict

    def past_the_last_negative(self, make) -> int | None:
        """One more than the last natural where the polynomial `make(context)` is negative, if it has such runs and they end."""
        poly = make(native.Context(native.Domain(minima_text({})), self.budget))
        runs = None if poly is None or isinstance(poly, native.Error) else native.negative_runs(poly)
        if not isinstance(runs, list) or not runs or runs[-1][1] is None:
            return None
        return runs[-1][1] + 1

    def work(self) -> int:
        """The steps of work this World's Contexts have been charged: its sizes' and its deciders'."""
        return self.context.work_spent + self._work + sum(c.work_spent for c in self._deciding.values())


@atexit.register
def _release_all() -> None:
    """Before the interpreter ends: every World lets go of its Context, whoever still holds a Size."""
    for world in list(World._live):
        world.release()
    _BITS.clear()
    _BITS_NAMES.clear()
