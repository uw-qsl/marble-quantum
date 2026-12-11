"""Exact rational oracles for report digits; no binary or decimal floating-point comparisons."""
from fractions import Fraction
from math import isqrt


def sqrt_enclosure(value, bits=128):
    value = Fraction(value)
    denominator = 1 << bits
    low = isqrt((value.numerator << (2 * bits)) // value.denominator)
    return Fraction(low, denominator), Fraction(low + 1, denominator)


def rounded(value, digits=10, direction='nearest'):
    """Round a rational to significant digits, ties to even; the result is another rational."""
    if not value:
        return Fraction(0)
    magnitude = abs(value)
    place = 0
    while magnitude >= 10:
        magnitude /= 10
        place += 1
    while magnitude < 1:
        magnitude *= 10
        place -= 1
    unit = Fraction(10) ** (place - digits + 1)
    quotient, remainder = divmod(value / unit, 1)
    if direction == 'up':
        quotient += bool(remainder)
    elif direction == 'nearest':
        quotient += remainder > Fraction(1, 2) or (remainder == Fraction(1, 2) and quotient % 2)
    return quotient * unit


def scalar_cases():
    """Cancellation depth varies independently of output precision; include the successful neighbours."""
    for k in (100, 1000, 2000, 3000, 4000, 10000):
        n = 1 << k
        for label, coefficient in (('cancel', 100 * n), ('tiny', 1)):
            low, high = sqrt_enclosure(n * n + coefficient, 2 * k + 128)
            yield f'{label}-{k}', f'sqrt(2^(2*{k})+{100 if label == "cancel" else 1}' + \
                (f'*2^{k}' if label == 'cancel' else '') + f')-2^{k}', (low - n, high - n)
    n = 1 << 10000
    for name, expression, value in (('large', '2^10000', Fraction(n)),
                                     ('small', '1/2^10000', Fraction(1, n)),
                                     ('complex', '3+4*im', Fraction(5)),
                                     ('complex-large', '2^10000*(3+4*im)', Fraction(5*n)),
                                     ('complex-small', '(3+4*im)/2^10000', Fraction(5, n))):
        yield name, expression, (value, value)
    for sign in (-1, 1):
        for name, middle, expression in (('integer', Fraction(1), '1'),
                                         ('midpoint', Fraction(2000000001, 2000000000), '1+1/2000000000')):
            value = middle + Fraction(sign, n)
            yield f'{name}-{sign}', f'{expression}+({sign})/2^10000', (value, value)
    for count in (8, 32, 100):
        for cancelling in (False, True):
            terms = [sqrt_enclosure(n*n + i*n if cancelling else i, 20128)
                     for i in range(2, count + 2)]
            low = sum(t[0] for t in terms) - (count*n if cancelling else 0)
            high = sum(t[1] for t in terms) - (count*n if cancelling else 0)
            expression = ' + '.join(f'(sqrt(2^20000+{i}*2^10000)-2^10000)' if cancelling else f'sqrt({i})'
                                    for i in range(2, count + 2))
            yield f'sum-{"cancel-" if cancelling else ""}{count}', expression, (low, high)
    low, high = sqrt_enclosure(n*n + 100*n, 20128)
    low, high = sqrt_enclosure((low-n)**2 + 9)[0], sqrt_enclosure((high-n)**2 + 9)[1]
    yield 'complex-cancel', '(sqrt(2^20000+100*2^10000)-2^10000)+3*im', (low, high)


def check_decimal(text, enclosure, direction='nearest'):
    """Default-budget digits must be available and certified by this independent enclosure."""
    low, high = (rounded(end, direction=direction) for end in enclosure)
    assert low == high, 'oracle enclosure does not decide rounding'
    assert text != 'unknown'
    assert Fraction(text) == low, (text, direction, str(low)[:100])


def scalar_program(expression):
    return f'[| [i == j] * ({expression}) | i, j : Range 2 |]\n'


def power_cases(family):
    """Scalar powers with a known phase of zero and a certified norm, including both DEC2 programs."""
    from mpmath.ctx_iv import MPIntervalContext
    from mpmath.libmp import to_rational

    iv = MPIntervalContext()
    iv.prec = 160
    z = '(phase(1, 3) + phase(3, 5) + 1)'
    modulus = abs(1 + iv.exp(2 * iv.j * iv.pi / 3) + iv.exp(6 * iv.j * iv.pi / 5))
    near = (iv.mpf(1001) / 1000) ** (iv.mpf(1) / 7)
    base = '((1001/1000)^(1/7))'
    for k in (60, 300):
        if family in ('square', 'halves'):
            exponent = -k // 2 if family == 'halves' else -k
            term = f'{z}^({exponent})'
            expression, value = f'{term} * {term}', modulus ** (2 * exponent)
        elif family == 'positive':
            expression, value = f'(3^(1/7))^({k})', iv.mpf(3) ** (iv.mpf(k)/7)
        elif family == 'fractional':
            expression, value = f'{base}^({k+1}/3)', near ** (iv.mpf(k+1) / 3)
        elif family == 'near-one':
            expression, value = f'{base}^({k})', near ** k
        elif family == 'product':
            offsets = (-5, -1, 0, 2, 4)
            expression = ' * '.join(f'{base}^({k+i})' for i in offsets)
            value = near ** sum(k+i for i in offsets)
        elif family == 'exp':
            expression, value = f'exp({k}/7)', iv.exp(iv.mpf(k) / 7)
        else:
            # Same input length. Rounding a literal can cost the bits the source actually contains.
            n = 10**200 + k
            assert family in ('large-rational', 'tiny-rational')
            value = Fraction(n, 7) if family == 'large-rational' else Fraction(7, n)
            yield k, f'{value.numerator}/{value.denominator}', (value, value)
            continue
        yield k, expression, tuple(Fraction(*to_rational(end)) for end in value._mpi_)
