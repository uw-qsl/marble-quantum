"""What an exact number may be made of outside a program, and the refusal of everything else.

Accepted: an exact integer (Python's int, or anything Python accepts as one through `operator.index`, as numpy's
integers), a `fractions.Fraction`, a finite `decimal.Decimal`, and an exact MARBLE value (marble.python.exact.Exact).
Refused, each with the exact spelling to write instead: a float (Python's or numpy's), a Python complex, a string, a
bool where an integer is expected, and a NaN or infinite Decimal. No numpy is imported: its numbers are recognized by
what they answer (`operator.index`, a float's `dtype`).
"""
from __future__ import annotations

import contextlib
import math
import operator
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from marble_quantum.diagnostics import MarbleError, refusal


_DIGITS = r'\d(?:_?\d)*'
_FRACTION_TEXT = re.compile(
    rf'[+-]?{_DIGITS}\s*/\s*(?P<denominator>{_DIGITS})'
    rf'|[+-]?(?:{_DIGITS}(?:\.(?:{_DIGITS})?)?|\.{_DIGITS})(?:[eE][+-]?{_DIGITS})?'
)


def is_fraction_text(text: str) -> bool:
    """Whether Python's Fraction accepts this spelling, without evaluating the number it writes."""
    match = _FRACTION_TEXT.fullmatch(text.strip())
    if match is None:
        return False
    denominator = match['denominator']
    return denominator is None or not Decimal(denominator).is_zero()


@contextlib.contextmanager
def python_budget_messages():
    """Use Python keyword arguments when writing budget advice during a decorator call."""
    from marble_quantum._native.math import _use_python_budget_messages
    previous = _use_python_budget_messages(True)
    try:
        yield
    except MarbleError as err:   # a refusal is the program's, not MARBLE's internals: shown from the user's call
        shown = err.__class__.__new__(err.__class__)   # a copy (contextlib keeps the traceback of the same error)
        shown.__dict__.update(err.__dict__)
        shown.args = err.args
        raise shown.with_traceback(None) from None
    finally:
        _use_python_budget_messages(previous)


def _numpy_scalar_kind(value):
    """A numpy scalar's dtype kind (without importing numpy); None for anything else, an array among them."""
    return getattr(getattr(value, 'dtype', None), 'kind', None) if getattr(value, 'ndim', None) == 0 else None


def is_float(value) -> bool:
    """Python's float or a numpy floating value."""
    return isinstance(value, float) or _numpy_scalar_kind(value) == 'f'


def is_complex(value) -> bool:
    return isinstance(value, complex) or _numpy_scalar_kind(value) == 'c'


def _exact_text(x: float) -> str:
    """A float's exact value, its first 25 significant characters and an ellipsis when it has more."""
    text = str(Decimal(x))
    return text if len(text) <= 25 else text[:25] + '...'


def _pi_multiple(x: float) -> str | None:
    """`marble.pi * p / q` where the float is exactly the rounding of that multiple of π (as `np.pi * p / q`
    computes it, `np.pi / 3` for p/q = 1/3); None for any other float. Only an exact match is named, so the advice
    never stands for another number."""
    if x == 0 or not math.isfinite(x):
        return None
    q = Fraction(x / math.pi).limit_denominator()
    if q == 0 or math.pi * q.numerator / q.denominator != x:
        return None
    sign, p = ('-' if q < 0 else ''), abs(q.numerator)
    times = '' if p == 1 else f'{p} * '
    return f'{sign}{times}marble.pi' + ('' if q.denominator == 1 else f' / {q.denominator}')


def _part(x: float) -> str:
    return str(int(x)) if x.is_integer() else f'fractions.Fraction("{x!r}")'


_INTEGER_TEXT = re.compile(rf'\s*(?P<sign>[+-]?)(?P<digits>{_DIGITS})\s*')


def _integer_advice(written: int | str | None, taker: str) -> str:
    """What to write where `taker` (a Size, an Integer) takes an integer: the integer the value is, where it is one."""
    return f'write `{written}`' if written is not None else f'{taker} takes an integer'


def not_an_integer(value, where: str, taker: str, budget=None, span=None) -> MarbleError:
    """The refusal of an exact number that Python does not accept as an integer (a Fraction, a Decimal), naming the
    integer to write where its value is one."""
    q = exact_rational(value, budget, span)
    if q is not None and q.denominator == 1:
        return MarbleError('usage', f'`{value!r}` {where} is a {type(value).__name__}, not an integer: write '
                                    f'`{q.numerator}`')
    return MarbleError('usage', f'`{value!r}` {where} is not an integer: {taker} takes an integer')


def inexact_refusal(value, where: str = '', integer: str | None = None) -> MarbleError | None:
    """The refusal of a value that is no exact number, saying what to write; None for an accepted one. `where` names
    the place it was given, as "for `rate`". `integer` names what takes it where that takes an integer only ("a Size",
    "an Integer"): the advice is then an integer, never a Fraction."""
    at = f' {where}' if where else ''
    if isinstance(value, bool):
        return MarbleError('usage', f'`{value!r}`{at} is a bool, not an integer: write {int(value)}')
    if is_float(value):
        x = float(value)
        finite = math.isfinite(x)
        if integer is not None:
            if not finite:
                return MarbleError('usage', f'`{value!r}`{at} is a float with no exact value: {integer} takes an '
                                            f'integer')
            advice = _integer_advice(int(x) if x.is_integer() else None, integer)
            return MarbleError('usage', f'`{value!r}`{at} is a float, not an integer: {advice}')
        if not finite:
            return MarbleError('usage', f'`{value!r}`{at} is a float with no exact value: write an exact number, as '
                                        f'`fractions.Fraction("0.1")`')
        named = {math.pi: 'marble.pi', math.e: 'marble.exp(1)', math.tau: '2 * marble.pi'}.get(x)
        if named is not None:   # the float nearest a number MARBLE writes exactly
            return MarbleError('usage', f'`{value!r}`{at} is a float, which is not exact ({x!r} is '
                                        f'{_exact_text(x)}): write `{named}` for the number it stands for')
        named = _pi_multiple(x)
        if named is not None:   # the float of a simple multiple of π, as np.pi / 3 computes it
            return MarbleError('usage', f'`{value!r}`{at} is a float, which is not exact ({x!r} is '
                                        f'{_exact_text(x)}): write `{named}` if it stands for that multiple of π, or '
                                        f'`fractions.Fraction("{x!r}")` for the decimal as written')
        if Fraction(x) == Fraction(repr(x)):   # its binary value is its decimal: say only why it is refused
            return MarbleError('usage', f'`{value!r}`{at} is a float, and a program reads exact numbers, not floats: '
                                        f'write `fractions.Fraction("{x!r}")`')
        return MarbleError('usage', f'`{value!r}`{at} is a float, which is not exact ({x!r} is {_exact_text(x)}): '
                                    f'write `fractions.Fraction("{x!r}")`')
    if is_complex(value):
        z = complex(value)
        if integer is not None:
            real = int(z.real) if z.imag == 0 and math.isfinite(z.real) and z.real.is_integer() else None
            return MarbleError('usage', f'`{value!r}`{at} is a Python complex, not an integer: '
                                        f'{_integer_advice(real, integer)}')
        if not (math.isfinite(z.real) and math.isfinite(z.imag)):
            return MarbleError('usage', f'`{value!r}`{at} is a Python complex with no exact value (an infinite or NaN '
                                        f'part): write an exact number, as `fractions.Fraction("0.1") + 2 * marble.i`')
        imaginary = f'{_part(z.imag)} * marble.i' if z.imag != 1 else 'marble.i'
        written = imaginary if z.real == 0 else f'{_part(z.real)} + {imaginary}'
        return MarbleError('usage', f'`{value!r}`{at} is a Python complex, a pair of floats: write the imaginary unit '
                                    f'as `marble.i`, as in `{written}`')
    if isinstance(value, str):
        if integer is not None:
            match = _INTEGER_TEXT.fullmatch(value)   # the integer it writes, as Python writes one (no leading zeros)
            written = match and match['sign'] + (match['digits'].lstrip('0_') or '0')
            return MarbleError('usage', f'`{value!r}`{at} is a string, not an integer: '
                                        f'{_integer_advice(written, integer)}')
        written = f'`fractions.Fraction({value!r})`' if is_fraction_text(value) else '`fractions.Fraction("0.1")`'
        return MarbleError('usage', f'`{value!r}`{at} is a string, not a number (`"1" + "2"` is `"12"`): write '
                                    f'{written}')
    if isinstance(value, Decimal) and not value.is_finite():
        advice = f'{integer} takes an integer' if integer is not None else 'write an exact number'
        return MarbleError('usage', f'`{value!r}`{at} is a Decimal with no exact value (NaN or infinite): {advice}')
    return None


def _number_bits(bits: int, budget, at) -> None:
    if budget is None:
        from marble_quantum._native.math import Budget
        budget = Budget()
    if bits > budget.number_bits:
        from marble_quantum._native.math import budget_advice
        advice = budget_advice('number_bits', budget.number_bits, str(bits))
        raise refusal('py.number-bits', 'number_bits', bits, budget.number_bits,
                      f'an exact number needs at least {bits} bits. {advice}', at)


def exact_rational(value, budget=None, at=None) -> Fraction | None:
    """Read an exact number within number_bits. A Decimal's digit count and exponent bound the work of conversion;
    for integers and Fractions the size is already available without allocating another number."""
    if isinstance(value, (bool, float, complex, str)):
        return None
    if isinstance(value, Fraction):
        _number_bits(max(value.numerator.bit_length(), value.denominator.bit_length()), budget, at)
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        if value.is_zero():
            _number_bits(1, budget, at)
            return Fraction(0)
        _, digits, scale = value.as_tuple()
        # 10 > 2**3. With a negative scale, reduction can remove at most as much as the entire coefficient.
        places = len(digits) + scale - 1 if scale >= 0 else -scale - len(digits)
        _number_bits(max(0, places) * 3 + 1, budget, at)
        result = Fraction(value)
        _number_bits(max(result.numerator.bit_length(), result.denominator.bit_length()), budget, at)
        return result
    try:
        integer = operator.index(value)
    except TypeError:
        return None
    _number_bits(max(1, integer.bit_length()), budget, at)
    return Fraction(integer)


def decimal_rational(text: str, budget=None, at=None) -> Fraction | None:
    """Read decimal text, including exponents beyond Decimal's own range."""
    try:
        return exact_rational(Decimal(text), budget, at)
    except InvalidOperation as error:
        coefficient, marker, exponent = text.strip().replace('_', '').lower().partition('e')
        digits = exponent[1:] if exponent.startswith(('+', '-')) else exponent
        if marker and digits.isascii() and digits.isdecimal():
            try:
                value = Decimal(coefficient)
            except InvalidOperation:
                pass
            else:
                if value.is_zero():
                    return exact_rational(value, budget, at)
                if value.is_finite():
                    from marble_quantum._native.math import budget_maximum
                    maximum = budget_maximum('number_bits')
                    # Even cancellation by the entire written coefficient leaves more bits than the knob permits.
                    bound = str(maximum + len(coefficient))
                    magnitude = digits.lstrip('0')
                    if (len(magnitude), magnitude) > (len(bound), bound):
                        _number_bits(maximum + 1, budget, at)
        raise ValueError(f'not a decimal literal: {text!r}') from error
