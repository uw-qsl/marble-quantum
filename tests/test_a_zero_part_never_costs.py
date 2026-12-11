"""A part proved zero never costs: it blocks no cheaper spelling, and it is never written into a circuit that has a
spelling without it.

Exploration adds a rule's right side to a class only when the class has no member that reads as it does, so that a class
holding S and S + Z does not grow to S + 2Z, S + 3Z, .... A right side that held a class decided zero must not be turned
away on the thought that the same matrix without the zero parts is spelled from the other parts. Where a member is S + Z
+ Z with Z proved zero by its value only, nothing ever writes S alone, so every right side that would improve the member
(`like terms` writing 2·Z + ..., `common scale` taking a factor out) would be refused, and the dearest spelling would
stay alone: on the witness the least-subnormalization circuit would go from T 23,260 to 28,020 at the same
subnormalization. The right side is read without its zero parts and, where something is added, it is spelled without
them.

The class: a sum that, multiplied out, holds a proved-zero group written k >= 2 times. The generator, c * (F1 * F2 [* F3])
at N = 4 (a case is its source text):
  c   a common factor, irrational (sqrt(2), sqrt(3)), rational (3, 5, 1/2) or none;
  F1  a sum of 2 or 3 of the pieces [i < j], [j < i], i + 1, i + 2, [(i + j) == (N - 1)], [j < 3];
  F2  a base (i + 1, j + 1, 2) plus a zero maker written k = 2 or 3 times: [i == j] (the product [i < j] * [i == j] is a
      zero group, in F1 times F2), a zero in the sum itself ([i < j] * [j < i], [i == j] * [i < j], (i - i) * [i == j]);
  F3  absent or (i + 1) + [j < 3].
Two properties of every case (one compile each):
  1. the cheaper spelling is kept: the least subnormalization is no larger than the ceiling and, where it is the
     ceiling, T + R is no larger. The ceilings are recorded from a build before that right-side test; a case that gets
     BETTER is fine and is printed (pytest -rP). The first 31 cases are the ones a first finding generated (15 of them
     were worse with the right-side test as it was); the others widen the shapes of the zero (their ceilings are from a build
     with the turning away of a right side holding a zero removed, which reproduced the 31 ceilings exactly).
  2. no zero is written: the compiler's own warning[zero-matrix] (a piece of the least-alpha or least-cost realization
     that exploration decided is the zero matrix, realized as written) does not fire.
Run as a script with --record it prints, per case, alpha, T, R and the realization's head as JSON lines (used to fill the
ceilings and to count the cases that are worse on a build)."""
import itertools
import json
import random
import re
import sys
from fractions import Fraction
from functools import lru_cache

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

N = 4
COMMON = ['sqrt(2)', 'sqrt(3)', '3', '5', '(1 / 2)']
FIRST = ['[i < j]', '(i + 1)', '[(i + j) == (N - 1)]', '[j < 3]', '(i + 2)']
BASES = ['(i + 1)', '(j + 1)', '2']
WIDE_COMMON = COMMON + [None]
WIDE_FIRST = ['[i < j]', '[j < i]', '(i + 1)', '(i + 2)', '[(i + j) == (N - 1)]', '[j < 3]']
ZEROS = ['[i == j]', '([i < j] * [j < i])', '([i == j] * [i < j])', '((i - i) * [i == j])']


def source(c, first, base, k, third):
    f1 = '(' + ' + '.join(first) + ')'
    f2 = '(' + base + ''.join(' + [i == j]' for _ in range(k)) + ')'
    body = f'{c} * ({f1} * {f2}' + (' * ((i + 1) + [j < 3])' if third else '') + ')'
    return f'param N >= 2\n[| {body} | i : Range (N), j : Range (N) |]\n'


def wide_source(c, first, base, zero, k, third):
    f1 = '(' + ' + '.join(first) + ')'
    f2 = '(' + base + ''.join(f' + {zero}' for _ in range(k)) + ')'
    body = f'{f1} * {f2}' + (' * ((i + 1) + [j < 3])' if third else '')
    body = f'{c} * ({body})' if c else f'({body})'
    return f'param N >= 2\n[| {body} | i : Range (N), j : Range (N) |]\n'


def finding_cases():
    """The 31 cases of the seed-12 finding (a growth of the pools only adds cases at the end)."""
    rng = random.Random(7)
    pools = []
    for c in COMMON:
        for size in (2, 3):
            for first in itertools.combinations(FIRST, size):
                for base in BASES:
                    for k in (2, 3):
                        for third in (False, True):
                            pools.append((c, first, base, k, third))
    witness = ('sqrt(2)', ('[i < j]', '(i + 1)', '[(i + j) == (N - 1)]'), '(i + 1)', 2, True)
    chosen = [p for p in rng.sample(pools, 31) if p != witness][:30]
    chosen.insert(0, witness)
    return [source(*case) for case in chosen]


def widened_cases():
    """Cases with more zero makers, drawn by a seed: every zero maker at least twice, with and without a common factor."""
    rng = random.Random(11)
    pools = []
    for c in WIDE_COMMON:
        for size in (2, 3):
            for first in itertools.combinations(WIDE_FIRST, size):
                for base in BASES:
                    for zero in ZEROS:
                        for k in (2, 3):
                            for third in (False, True):
                                pools.append((c, first, base, zero, k, third))
    return [wide_source(*case) for case in rng.sample(pools, 36)]


def cases():
    return finding_cases() + widened_cases()


def name(src):
    body = src.split('[| ', 1)[1].split(' | i : Range', 1)[0]
    return re.sub(r'[^A-Za-z0-9]+', '_', body)[:90].strip('_')


@lru_cache(maxsize=None)
def compiled(src, n=N):
    prog = marble.check_source(src)
    report, *_ = compiler.compile(core_mlir.program(prog), {'N': [str(n)]}, {}, False, False, False, without_rules=[])
    return json.loads(report)


def at(member, field):
    value = member[field]
    return value['at'][0] if isinstance(value, dict) and 'at' in value else value


def least_alpha_cost(report):
    """(alpha text, least T + R among the points of the least alpha, that point's realization head)."""
    points = report['frontier']
    alpha = str(at(points[0], 'alpha'))
    same = [m for m in points if str(at(m, 'alpha')) == alpha]
    best = min(same, key=lambda m: int(at(m, 't')) + int(at(m, 'r')))
    return alpha, int(at(best, 't')) + int(at(best, 'r')), best['realization'][:120]


def value(alpha):
    """An alpha text as the compiler writes it ('500 * sqrt(2)', '559/2', '1980') as (a, p): a * sqrt(p)."""
    match = re.fullmatch(r'(?:(\S+) \* )?sqrt\((\d+)\)|(\S+)', alpha)
    assert match, alpha
    if match.group(3) is not None:
        return Fraction(match.group(3)), 1
    return Fraction(match.group(1) or 1), int(match.group(2))


def at_most(alpha, other):
    """alpha <= other, exactly (a * sqrt(p) against b * sqrt(q): squares)."""
    (a, p), (b, q) = value(alpha), value(other)
    return a * a * p <= b * b * q


CEILING = {
    'param N >= 2\n[| sqrt(2) * (([i < j] + (i + 1) + [(i + j) == (N - 1)]) * ((i + 1) + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('500 * sqrt(2)', 11214),
    'param N >= 2\n[| 3 * (([i < j] + [j < 3] + (i + 2)) * ((i + 1) + [i == j] + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('1980', 10242),
    'param N >= 2\n[| sqrt(3) * (((i + 1) + [j < 3]) * (2 + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('50 * sqrt(3)', 306),
    'param N >= 2\n[| 5 * (([(i + j) == (N - 1)] + [j < 3]) * ((j + 1) + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('130', 458),
    'param N >= 2\n[| sqrt(2) * (([(i + j) == (N - 1)] + (i + 2)) * ((i + 1) + [i == j] + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('111 * sqrt(2)', 650),
    'param N >= 2\n[| sqrt(2) * (([i < j] + (i + 1) + (i + 2)) * ((j + 1) + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('178 * sqrt(2)', 2870),
    'param N >= 2\n[| (1 / 2) * (([i < j] + (i + 1) + [j < 3]) * ((j + 1) + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('265', 8654),
    'param N >= 2\n[| sqrt(2) * (((i + 1) + [(i + j) == (N - 1)] + [j < 3]) * ((i + 1) + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('102 * sqrt(2)', 1154),
    'param N >= 2\n[| 5 * (([i < j] + [j < 3]) * ((j + 1) + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('170', 982),
    'param N >= 2\n[| (1 / 2) * (([(i + j) == (N - 1)] + [j < 3] + (i + 2)) * ((j + 1) + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('559/2', 6126),
    'param N >= 2\n[| sqrt(2) * (([j < 3] + (i + 2)) * (2 + [i == j] + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('66 * sqrt(2)', 322),
    'param N >= 2\n[| (1 / 2) * (((i + 1) + (i + 2)) * ((j + 1) + [i == j] + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('855/2', 2306),
    'param N >= 2\n[| sqrt(3) * (((i + 1) + [(i + j) == (N - 1)] + [j < 3]) * ((j + 1) + [i == j] + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('518 * sqrt(3)', 6126),
    'param N >= 2\n[| sqrt(2) * (((i + 1) + (i + 2)) * ((j + 1) + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('162 * sqrt(2)', 114),
    'param N >= 2\n[| sqrt(2) * (([i < j] + [(i + j) == (N - 1)] + (i + 2)) * (2 + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('70 * sqrt(2)', 1234),
    'param N >= 2\n[| 5 * (([i < j] + [(i + j) == (N - 1)] + (i + 2)) * ((i + 1) + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('590', 2294),
    'param N >= 2\n[| 5 * (([i < j] + (i + 1) + [j < 3]) * ((j + 1) + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('530', 1874),
    'param N >= 2\n[| sqrt(2) * (([i < j] + (i + 1) + [j < 3]) * (2 + [i == j] + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('335 * sqrt(2)', 5574),
    'param N >= 2\n[| 3 * (([i < j] + [(i + j) == (N - 1)]) * ((i + 1) + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('84', 1326),
    'param N >= 2\n[| sqrt(2) * (([i < j] + [j < 3] + (i + 2)) * ((j + 1) + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('620 * sqrt(2)', 14450),
    'param N >= 2\n[| (1 / 2) * (([i < j] + [(i + j) == (N - 1)] + (i + 2)) * ((i + 1) + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('59', 2294),
    'param N >= 2\n[| 5 * (([i < j] + (i + 1) + (i + 2)) * ((j + 1) + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('4450', 7854),
    'param N >= 2\n[| (1 / 2) * (((i + 1) + [(i + j) == (N - 1)] + [j < 3]) * ((j + 1) + [i == j] + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('107/2', 1194),
    'param N >= 2\n[| sqrt(3) * (([i < j] + [(i + j) == (N - 1)]) * ((i + 1) + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('140 * sqrt(3)', 7146),
    'param N >= 2\n[| sqrt(3) * (((i + 1) + [j < 3] + (i + 2)) * ((i + 1) + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('900 * sqrt(3)', 3874),
    'param N >= 2\n[| sqrt(2) * (([i < j] + (i + 1) + [(i + j) == (N - 1)]) * ((j + 1) + [i == j] + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('110 * sqrt(2)', 2554),
    'param N >= 2\n[| (1 / 2) * (((i + 1) + [j < 3] + (i + 2)) * ((j + 1) + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('450', 14010),
    'param N >= 2\n[| (1 / 2) * (([(i + j) == (N - 1)] + [j < 3] + (i + 2)) * (2 + [i == j] + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('200', 3450),
    'param N >= 2\n[| 5 * (([(i + j) == (N - 1)] + [j < 3]) * (2 + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('100', 232),
    'param N >= 2\n[| sqrt(2) * (([(i + j) == (N - 1)] + (i + 2)) * ((j + 1) + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('489 * sqrt(2)', 4834),
    'param N >= 2\n[| sqrt(3) * (((i + 1) + [(i + j) == (N - 1)] + (i + 2)) * (2 + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('100 * sqrt(3)', 570),
}

WIDENED = {
    'param N >= 2\n[| (1 / 2) * (([(i + j) == (N - 1)] + [j < 3]) * ((j + 1) + [i == j] + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('77', 2918),
    'param N >= 2\n[| (([i < j] + [j < i] + (i + 2)) * ((i + 1) + [i == j] + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('625', 13130),
    'param N >= 2\n[| (1 / 2) * (([i < j] + [j < i] + [j < 3]) * (2 + ((i - i) * [i == j]) + ((i - i) * [i == j])) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('50', 2826),
    'param N >= 2\n[| (1 / 2) * (([(i + j) == (N - 1)] + [j < 3]) * ((i + 1) + ([i == j] * [i < j]) + ([i == j] * [i < j]) + ([i == j] * [i < j]))) | i : Range (N), j : Range (N) |]\n': ('19', 730),
    'param N >= 2\n[| (1 / 2) * (((i + 1) + [(i + j) == (N - 1)] + [j < 3]) * ((j + 1) + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('49', 1194),
    'param N >= 2\n[| (([j < i] + (i + 1) + (i + 2)) * ((j + 1) + ([i < j] * [j < i]) + ([i < j] * [j < i]) + ([i < j] * [j < i])) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('1341', 10382),
    'param N >= 2\n[| sqrt(3) * (([j < i] + (i + 2) + [j < 3]) * (2 + ([i < j] * [j < i]) + ([i < j] * [j < i]) + ([i < j] * [j < i])) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('690 * sqrt(3)', 7530),
    'param N >= 2\n[| sqrt(3) * (([j < i] + (i + 2) + [(i + j) == (N - 1)]) * ((i + 1) + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('570 * sqrt(3)', 7826),
    'param N >= 2\n[| (1 / 2) * (((i + 2) + [(i + j) == (N - 1)] + [j < 3]) * (2 + [i == j] + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('200', 3450),
    'param N >= 2\n[| (1 / 2) * (([i < j] + (i + 2) + [(i + j) == (N - 1)]) * ((j + 1) + [i == j] + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('129/2', 2554),
    'param N >= 2\n[| (((i + 2) + [(i + j) == (N - 1)] + [j < 3]) * ((j + 1) + ([i == j] * [i < j]) + ([i == j] * [i < j]) + ([i == j] * [i < j])) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('699', 9718),
    'param N >= 2\n[| sqrt(3) * (([j < i] + (i + 2) + [(i + j) == (N - 1)]) * ((j + 1) + ([i == j] * [i < j]) + ([i == j] * [i < j]) + ([i == j] * [i < j]))) | i : Range (N), j : Range (N) |]\n': ('150 * sqrt(3)', 2874),
    'param N >= 2\n[| sqrt(2) * (((i + 1) + (i + 2) + [j < 3]) * ((i + 1) + ([i < j] * [j < i]) + ([i < j] * [j < i]) + ([i < j] * [j < i]))) | i : Range (N), j : Range (N) |]\n': ('280 * sqrt(2)', 16),
    'param N >= 2\n[| (1 / 2) * (((i + 2) + [(i + j) == (N - 1)]) * ((j + 1) + ([i < j] * [j < i]) + ([i < j] * [j < i]))) | i : Range (N), j : Range (N) |]\n': ('66', 1278),
    'param N >= 2\n[| 3 * (((i + 1) + [(i + j) == (N - 1)] + [j < 3]) * ((j + 1) + ([i == j] * [i < j]) + ([i == j] * [i < j]) + ([i == j] * [i < j]))) | i : Range (N), j : Range (N) |]\n': ('366', 2142),
    'param N >= 2\n[| sqrt(3) * (((i + 2) + [j < 3]) * ((j + 1) + [i == j] + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('570 * sqrt(3)', 12346),
    'param N >= 2\n[| sqrt(2) * (([j < i] + [(i + j) == (N - 1)] + [j < 3]) * (2 + ((i - i) * [i == j]) + ((i - i) * [i == j])) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('80 * sqrt(2)', 1510),
    'param N >= 2\n[| (([j < i] + [j < 3]) * (2 + ([i == j] * [i < j]) + ([i == j] * [i < j])) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('130', 3986),
    'param N >= 2\n[| sqrt(2) * (([(i + j) == (N - 1)] + [j < 3]) * ((i + 1) + ((i - i) * [i == j]) + ((i - i) * [i == j]) + ((i - i) * [i == j]))) | i : Range (N), j : Range (N) |]\n': ('20 * sqrt(2)', 30),
    'param N >= 2\n[| (([j < i] + (i + 2) + [(i + j) == (N - 1)]) * ((i + 1) + ([i == j] * [i < j]) + ([i == j] * [i < j]) + ([i == j] * [i < j])) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('750', 12774),
    'param N >= 2\n[| 5 * (([j < i] + [(i + j) == (N - 1)] + [j < 3]) * ((i + 1) + ([i == j] * [i < j]) + ([i == j] * [i < j]) + ([i == j] * [i < j]))) | i : Range (N), j : Range (N) |]\n': ('310', 1890),
    'param N >= 2\n[| (1 / 2) * (([(i + j) == (N - 1)] + [j < 3]) * ((j + 1) + ((i - i) * [i == j]) + ((i - i) * [i == j])) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('50', 398),
    'param N >= 2\n[| sqrt(3) * (([i < j] + [j < i] + [j < 3]) * (2 + ([i < j] * [j < i]) + ([i < j] * [j < i]))) | i : Range (N), j : Range (N) |]\n': ('44 * sqrt(3)', 1314),
    'param N >= 2\n[| sqrt(2) * (([j < i] + (i + 1)) * ((i + 1) + ([i < j] * [j < i]) + ([i < j] * [j < i])) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('580 * sqrt(2)', 9038),
    'param N >= 2\n[| (([j < i] + (i + 1)) * ((j + 1) + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('84', 1298),
    'param N >= 2\n[| sqrt(2) * (([i < j] + (i + 1) + [j < 3]) * ((j + 1) + ([i == j] * [i < j]) + ([i == j] * [i < j]) + ([i == j] * [i < j]))) | i : Range (N), j : Range (N) |]\n': ('128 * sqrt(2)', 2774),
    'param N >= 2\n[| sqrt(2) * (([i < j] + (i + 1) + [(i + j) == (N - 1)]) * ((i + 1) + ((i - i) * [i == j]) + ((i - i) * [i == j]) + ((i - i) * [i == j])) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('400 * sqrt(2)', 2378),
    'param N >= 2\n[| sqrt(2) * (((i + 2) + [(i + j) == (N - 1)]) * ((i + 1) + ([i == j] * [i < j]) + ([i == j] * [i < j]))) | i : Range (N), j : Range (N) |]\n': ('112 * sqrt(2)', 1262),
    'param N >= 2\n[| sqrt(3) * (([j < i] + (i + 2) + [j < 3]) * (2 + ((i - i) * [i == j]) + ((i - i) * [i == j]))) | i : Range (N), j : Range (N) |]\n': ('54 * sqrt(3)', 386),
    'param N >= 2\n[| 3 * (((i + 2) + [(i + j) == (N - 1)]) * ((j + 1) + ([i == j] * [i < j]) + ([i == j] * [i < j]) + ([i == j] * [i < j])) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('1827', 7210),
    'param N >= 2\n[| (([j < i] + (i + 2) + [j < 3]) * (2 + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('66', 586),
    'param N >= 2\n[| sqrt(2) * (((i + 1) + [(i + j) == (N - 1)]) * ((i + 1) + ((i - i) * [i == j]) + ((i - i) * [i == j]))) | i : Range (N), j : Range (N) |]\n': ('68 * sqrt(2)', 34),
    'param N >= 2\n[| (1 / 2) * (([i < j] + [j < i] + [j < 3]) * ((j + 1) + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('115', 18066),
    'param N >= 2\n[| 5 * (([j < i] + (i + 2)) * ((j + 1) + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('2550', 13894),
    'param N >= 2\n[| (1 / 2) * (((i + 1) + [(i + j) == (N - 1)]) * ((j + 1) + [i == j] + [i == j]) * ((i + 1) + [j < 3])) | i : Range (N), j : Range (N) |]\n': ('403/2', 4914),
    'param N >= 2\n[| (([j < i] + (i + 1) + [(i + j) == (N - 1)]) * (2 + [i == j] + [i == j] + [i == j])) | i : Range (N), j : Range (N) |]\n': ('64', 810),
}


def ceiling(src):
    return CEILING[src] if src in CEILING else WIDENED[src]


@pytest.mark.parametrize('src', cases(), ids=name)
def test_the_cheaper_spelling_is_kept(src):
    alpha, tr, _ = least_alpha_cost(compiled(src))
    want_alpha, want_tr = ceiling(src)
    assert at_most(alpha, want_alpha), f'the least alpha is larger: {alpha} against {want_alpha}'
    if at_most(want_alpha, alpha):
        assert tr <= want_tr, f"T + R {tr} against the ceiling's {want_tr}"
        if tr < want_tr:
            print(f'BETTER: T + R {tr} against {want_tr} at alpha {alpha}')
    else:
        print(f'BETTER: alpha {alpha} against {want_alpha}')


@pytest.mark.parametrize('src', cases(), ids=name)
def test_no_part_proved_zero_is_written_into_the_circuit(src):
    warned = [w['message'][:160] for w in compiled(src)['warnings'] if w['code'] == 'zero-matrix']
    assert not warned, warned


if __name__ == '__main__':
    if '--record' in sys.argv:
        for src in cases():
            try:
                report = compiled(src)
                a, tr, head = least_alpha_cost(report)
                zero = [w['message'][:100] for w in report['warnings'] if w['code'] == 'zero-matrix']
                print(json.dumps({'src': src, 'alpha': a, 'tr': tr, 'head': head, 'zero': len(zero)}, ensure_ascii=False), flush=True)
            except Exception as err:  # a case the compiler refuses is reported, not hidden
                print(json.dumps({'src': src, 'error': str(err)[:200]}), flush=True)
