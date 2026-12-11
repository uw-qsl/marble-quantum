"""Whether an exact angle is a rational multiple of π, and which, is decided exactly (marble_math's
ExactExprs::pi_multiple_of) for the class it states: a rational combination of π and of arccos, arctan and arg of
algebraic values. For such an angle θ = πk₀ + u·Σ nⱼφⱼ (the nⱼ coprime integers), e^(i·Σ nⱼφⱼ) is algebraic and is a
root of unity exactly when θ is in πQ, which FLINT decides; θ's ball then gives the one integer number of turns left.
An exact angle that is 0, which no ball separates from 0, stopped a headline circuit.

Generated: members of πQ (arctan, arccos and arg of tan, cos and 1 + i·tan of rational multiples of π written as nested
radicals by the half-angle formulas, and Machin-like sums), alone and in combinations with rational weights and a π
term; and angles that are none (arctan, arccos and arg of rationals and radicals, the same combinations with one member
replaced by one of them, and members a hair off). mpmath at 300 digits is the oracle, never the decision: a yes must
be the oracle's value to 250 digits, a no must leave no rational of denominator at most 10^6 within 10^-250 of θ/π,
every member must be decided yes, and no angle that is none may be decided yes. Then the programs that met such angles:
every headline writes its circuit."""
import native_override  # noqa: F401  first: MARBLE_NATIVE
import itertools
from fractions import Fraction

import mpmath
import numpy as np
import pytest

import marble_quantum as marble
import oracle_matrices as O
from frontier_soundness import check_at
from marble_quantum._native import math as native

PRECISION = 300 # digits of the reference values, built below at import
mpmath.mp.dps = PRECISION
DIGITS = mpmath.mpf(10) ** -250
DENOMINATORS = 10 ** 6


class E:
    """An exact value written twice: its text, which marble_math reads, and its value in mpmath."""

    def __init__(self, text, value):
        self.text, self.value = text, value

    @staticmethod
    def of(q):
        q = Fraction(q)
        return E(f'({q.numerator}/{q.denominator})' if q.denominator != 1 else f'({q.numerator})',
                 mpmath.mpf(q.numerator) / q.denominator)

    def __add__(self, o): return E(f'({self.text} + {o.text})', self.value + o.value)
    def __sub__(self, o): return E(f'({self.text} - {o.text})', self.value - o.value)
    def __mul__(self, o): return E(f'({self.text} * {o.text})', self.value * o.value)
    def __truediv__(self, o): return E(f'({self.text} / {o.text})', self.value / o.value)


def fn(name, a, f):
    return E(f'{name}({a.text})', f(a.value))


def sqrt(a): return fn('sqrt', a, mpmath.sqrt)
def arctan(a): return fn('arctan', a, mpmath.atan)
def arccos(a): return fn('arccos', a, mpmath.acos)
def arg(a): return fn('arg', a, mpmath.arg)


ONE, TWO, PI, I = E.of(1), E.of(2), E('pi', mpmath.pi), E('I', mpmath.mpc(0, 1))


def cosines():
    """cos(πr) for r in [0, 1], as nested radicals: cos(π/3), cos(π/5) and cos(2π/5), halved by
    cos(x/2) = √((1 + cos x)/2), then cos(π − x) = −cos x."""
    out = {Fraction(0): ONE, Fraction(1, 2): E.of(0), Fraction(1, 3): E.of(Fraction(1, 2)),
           Fraction(1, 5): (ONE + sqrt(E.of(5))) / E.of(4), Fraction(2, 5): (sqrt(E.of(5)) - ONE) / E.of(4)}
    for r in list(out):
        c = out[r]
        for _ in range(2):
            r, c = r / 2, sqrt((ONE + c) / TWO)
            out.setdefault(r, c)
    for r in list(out):
        out.setdefault(1 - r, E.of(0) - out[r])
    return out


COS = cosines()


def sine(r):
    return sqrt(ONE - COS[r] * COS[r])


def members():
    """(name, angle, r) with the angle exactly πr."""
    out = []
    for r in sorted(COS):
        if 0 < r < Fraction(1, 2):
            out.append((f'arctan(tan({r}pi))', arctan(sine(r) / COS[r]), r))
            out.append((f'arg(1 + i tan({r}pi))', arg(ONE + I * (sine(r) / COS[r])), r))
            out.append((f'arctan(-tan({r}pi))', arctan(E.of(0) - sine(r) / COS[r]), -r))
        if 0 < r < 1:
            out.append((f'arccos(cos({r}pi))', arccos(COS[r]), r))
            out.append((f'arg(cos + i sin)({r}pi)', arg(COS[r] + I * sine(r)), r))
            out.append((f'arctan(tan({r}pi / 2)) by the half-angle', arctan(sine(r) / (ONE + COS[r])), r / 2))
    machin = [((4, 5), (-1, 239)), ((1, 2), (1, 3)), ((2, 3), (1, 7)), ((2, 2), (-1, 7)), ((5, 7), (2, Fraction(79, 3)))]
    for terms in machin:
        angle = E.of(0)
        for k, d in terms:
            angle = angle + E.of(k) * arctan(E.of(Fraction(1) / Fraction(d)))
        out.append((f'Machin {terms}', angle, Fraction(1, 4)))
    # a loader's Walsh angle (ExactDecideTest): arccos(1/3) - 1/2 arccos(4 sqrt(2)/9) = pi/4; 2 arctan(1/2) = arctan(4/3)
    out.append(('Walsh arccos', arccos(E.of(Fraction(1, 3))) - E.of(Fraction(1, 2)) * arccos(E.of(Fraction(4, 9)) * sqrt(TWO)),
                Fraction(1, 4)))
    out.append(('double arctan', E.of(2) * arctan(E.of(Fraction(1, 2))) - arctan(E.of(Fraction(4, 3))), Fraction(0)))
    return out


NONE = [('arctan(1/2)', arctan(E.of(Fraction(1, 2)))), ('arctan(sqrt 2)', arctan(sqrt(TWO))),
        ('arccos(1/3)', arccos(E.of(Fraction(1, 3)))), ('arg(2 + i)', arg(TWO + I)),
        ('arctan(golden ratio)', arctan((ONE + sqrt(E.of(5))) / TWO)),
        ('arccos(sqrt 2 / 3)', arccos(sqrt(TWO) / E.of(3))),
        ('arctan(tan(pi/12) + 10^-40)', arctan(sine(Fraction(1, 12)) / COS[Fraction(1, 12)] + E.of(Fraction(1, 10 ** 40)))),
        ('arccos(cos(pi/5) - 10^-60)', arccos(COS[Fraction(1, 5)] - E.of(Fraction(1, 10 ** 60))))]
WEIGHTS = [Fraction(1), Fraction(-1), Fraction(1, 2), Fraction(2), Fraction(-1, 3), Fraction(3, 4), Fraction(1, 8),
           Fraction(-5, 6)]
TARGETS = [Fraction(0), Fraction(1, 7), Fraction(-1, 4), Fraction(2)]


def combinations():
    """(name, angle, r or None): weighted sums of one to three members and a π term making the target, and the same
    with one member replaced by an angle that is none."""
    alone = members()
    out = [(name, angle, r) for name, angle, r in alone]
    out += [(name, angle, None) for name, angle in NONE]
    for k, chosen in enumerate(itertools.combinations(range(len(alone)), 2)):
        if k % 7:
            continue
        picks = [alone[i] for i in chosen] + ([alone[(chosen[0] * 5 + 3) % len(alone)]] if k % 3 == 0 else [])
        weights = [WEIGHTS[(k + 3 * n) % len(WEIGHTS)] for n in range(len(picks))]
        target = TARGETS[k % len(TARGETS)]
        offset = target - sum(w * r for w, (_, _, r) in zip(weights, picks))
        angle = E.of(offset) * PI
        for w, (_, a, _) in zip(weights, picks):
            angle = angle + E.of(w) * a
        names = ' + '.join(f'{w}*{name}' for w, (name, _, _) in zip(weights, picks))
        out.append((f'{names} + {offset}pi', angle, target))
        stranger = NONE[k % len(NONE)]
        out.append((f'{names} with {stranger[0]}', angle + E.of(weights[0]) * stranger[1], None))
    return out


CASES = combinations()


def oracle(value):
    """θ/π's rational of denominator at most 10^6 within 10^-250, else None."""
    with mpmath.workdps(PRECISION): # the precision is a global another test file may set lower in the same process
        ratio = value / mpmath.pi
        near = Fraction(mpmath.nstr(ratio, 120, strip_zeros=False)).limit_denominator(DENOMINATORS)
        return near if abs(ratio - mpmath.mpf(near.numerator) / near.denominator) < DIGITS else None


@pytest.mark.parametrize('name, angle, r', CASES, ids=[c[0] for c in CASES])
def test_a_rational_multiple_of_pi_is_decided_exactly(name, angle, r):
    want = oracle(angle.value)
    assert want == r, f'the generator and the oracle disagree: {name}'
    holds, multiple = native.ExactExpressions().parse(angle.text).pi_multiple()
    if r is not None:
        assert holds == native.Tri.true_, f'{name}: not decided'
    assert holds != native.Tri.true_ or multiple == want, f'{name}: decided {multiple}, the oracle says {want}'
    assert holds != native.Tri.false_ or want is None, f'{name}: decided none, the oracle says {want}'


WITNESSES = [
    ('param N >= 3\n[| phase(1, 3) * [i == (j + 4) mod N] + im * [(i + 1) mod 3 == j] | i, j : Range N |]\n', {'N': 5}),
    ('param n >= 2\n[| [i == j div 2] * (if i == (j - 2) mod 2^n then conj(im * i + 1) else phase(1, 3) * conj(im * i + 1))'
     ' | i, j : Range (2^n) |]\n', {'n': 3}),
    ('param N >= 1\n[| [i == (2 * j) mod N] * (if i < j and j < 3 then sqrt(2) else i) + phase(1, 3) * (if j < 0 then i '
     'else j + 2) | i, j : Range N |]\n', {'N': 5}),
    ('param M >= 1\nparam N >= 1\n[| [j == i div 2] * ((if i < j and j < 2 then j + 1 else phase(1, 3)) + (if i == j then '
     '2 * [i == j] else 2 * [i == j])) + im * (i - j) | i : Range N, j : Range M |]\n', {'N': 3, 'M': 5}),
]


@pytest.mark.parametrize('src, point', WITNESSES, ids=[f'{k}' for k in range(len(WITNESSES))])
def test_an_angle_that_is_zero_does_not_stop_a_headline(src, point):
    seen = check_at(marble.check_source(src), point, {})
    assert not [f for f in seen.findings if f.kind == 'headline circuit not written'], seen.findings


def test_the_phase_of_a_cyclotomic_zero_is_written():
    """1 + ζ + ζ² + ζ³ + ζ⁴ at ζ = e^(2πi/5) is 0 exactly, so its phase is arg 0 = 0 and the per-value loader writes
    it; every claim is held to the matrix, 5 where 5 divides i on the diagonal, else 0."""
    src = 'param N\n[| (sum t : Range 5. phase(t * i, 5)) * [i == j] | i, j : Range N |]\n'
    assert O.check(src, O.sizes_of('Range N'),
                   lambda p: np.diag([5.0 if k % 5 == 0 else 0.0 for k in range(p['N'])]).astype(complex)) == []
