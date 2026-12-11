"""A repeated summand or factor costs no more than the recorded ceilings (found by
test_a_zero_part_never_costs).

A sum that repeats a summand (2 + [i == j] + [i == j]) is the same matrix as one that writes its multiple
(2 + 2 * [i == j]), and a product is the same either way round. When a right side is read without its zero parts, what is
compared with the members is the spelling that is added, not the spelling with the zero parts (the pin reading writes
a product of a pin and a factor that is zero there as 0 * 1: a zero term and a wrapper that were counted as parts of
the spelling the class was to gain). Counted so, the right side that writes the repeated summand as its multiple was
turned away as "the member's combination with more parts", and the class never held the cheaper spelling.

The class: F * (b + [i == j] * k) (k = 2, 3) as written with the summand repeated, with its multiple, and with the factors
in the other order; F one of four sums of triangles and a ramp, b one of two bases. Each case (id: F, b, k, form) is
held to the alpha and the T + R (at that alpha) of the build before the pin reading (a release build,
N = 4); a case that gets BETTER is fine. Run as a script with --record to print the ceilings as JSON."""
import json
import re
import sys
from fractions import Fraction
from functools import lru_cache

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

N = 4
FIRSTS = {'a': '([j < i] + (i + 1))', 'b': '([i < j] + (i + 2))', 'c': '([j < i] + 1)',
          'd': '([j < i] + [i < j] + (i + 1))'}
BASES = {'two': '2', 'col': '(j + 1)'}


def cases():
    out = {}
    for f, first in FIRSTS.items():
        for b, base in BASES.items():
            for k in (2, 3):
                repeated = base + ''.join(' + [i == j]' for _ in range(k))
                multiple = f'{base} + {k} * [i == j]'
                out[f'{f}-{b}-k{k}-repeated'] = f'{first} * ({repeated})'
                out[f'{f}-{b}-k{k}-multiple'] = f'{first} * ({multiple})'
                out[f'{f}-{b}-k{k}-first'] = f'({repeated}) * {first}'
    return out


@lru_cache(maxsize=None)
def compiled(body):
    src = f'param N >= 2\n[| {body} | i : Range (N), j : Range (N) |]\n'
    report, *_ = compiler.compile(core_mlir.program(marble.check_source(src)), {'N': [str(N)]}, {}, False, False, False,
                                  without_rules=[])
    return json.loads(report)


def at(member, field):
    value = member[field]
    return value['at'][0] if isinstance(value, dict) and 'at' in value else value


def least_alpha_cost(body):
    points = compiled(body)['frontier']
    alpha = str(at(points[0], 'alpha'))
    same = [m for m in points if str(at(m, 'alpha')) == alpha]
    return alpha, min(int(at(m, 't')) + int(at(m, 'r')) for m in same)


def value(alpha):
    match = re.fullmatch(r'(?:(\S+) \* )?sqrt\((\d+)\)|(\S+)', alpha)
    assert match, alpha
    if match.group(3) is not None:
        return Fraction(match.group(3)), 1
    return Fraction(match.group(1) or 1), int(match.group(2))


def at_most(alpha, other):
    (a, p), (b, q) = value(alpha), value(other)
    return a * a * p <= b * b * q


CEILING = {
    'a-two-k2-repeated': ('46', 418),
    'a-two-k2-multiple': ('46', 418),
    'a-two-k2-first': ('46', 418),
    'a-two-k3-repeated': ('50', 418),
    'a-two-k3-multiple': ('50', 418),
    'a-two-k3-first': ('50', 418),
    'a-col-k2-repeated': ('84', 1298),
    'a-col-k2-multiple': ('84', 1218),
    'a-col-k2-first': ('84', 1298),
    'a-col-k3-repeated': ('88', 1298),
    'a-col-k3-multiple': ('88', 1218),
    'a-col-k3-first': ('88', 1298),
    'b-two-k2-repeated': ('60', 1166),
    'b-two-k2-multiple': ('60', 742),
    'b-two-k2-first': ('60', 1166),
    'b-two-k3-repeated': ('67', 1650),
    'b-two-k3-multiple': ('67', 742),
    'b-two-k3-first': ('67', 1650),
    'b-col-k2-repeated': ('106', 2210),
    'b-col-k2-multiple': ('106', 1630),
    'b-col-k2-first': ('106', 2210),
    'b-col-k3-repeated': ('113', 2726),
    'b-col-k3-multiple': ('113', 1630),
    'b-col-k3-first': ('113', 2726),
    'c-two-k2-repeated': ('16', 258),
    'c-two-k2-multiple': ('16', 258),
    'c-two-k2-first': ('16', 258),
    'c-two-k3-repeated': ('17', 258),
    'c-two-k3-multiple': ('17', 258),
    'c-two-k3-first': ('17', 258),
    'c-col-k2-repeated': ('30', 738),
    'c-col-k2-multiple': ('30', 738),
    'c-col-k2-first': ('30', 738),
    'c-col-k3-repeated': ('31', 738),
    'c-col-k3-multiple': ('31', 738),
    'c-col-k3-first': ('31', 738),
    'd-two-k2-repeated': ('56', 2090),
    'd-two-k2-multiple': ('56', 1194),
    'd-two-k2-first': ('56', 2090),
    'd-two-k3-repeated': ('62', 2794),
    'd-two-k3-multiple': ('62', 1194),
    'd-two-k3-first': ('62', 2794),
    'd-col-k2-repeated': ('100', 3966),
    'd-col-k2-multiple': ('100', 3190),
    'd-col-k2-first': ('100', 3966),
    'd-col-k3-repeated': ('106', 4918),
    'd-col-k3-multiple': ('106', 3190),
    'd-col-k3-first': ('106', 4918),
}


@pytest.mark.parametrize('case', sorted(CEILING))
def test_a_repeated_summand_costs_no_more_than_the_tip(case):
    alpha, cost = least_alpha_cost(cases()[case])
    ceiling_alpha, ceiling_cost = CEILING[case]
    assert at_most(alpha, ceiling_alpha), (case, alpha, ceiling_alpha)
    if at_most(ceiling_alpha, alpha):  # equal alpha
        assert cost <= ceiling_cost, (case, cost, ceiling_cost)


def test_the_ceilings_cover_the_generator():
    assert sorted(CEILING) == sorted(cases())


if __name__ == '__main__' and '--record' in sys.argv:
    print(json.dumps({k: least_alpha_cost(v) for k, v in cases().items()}))
