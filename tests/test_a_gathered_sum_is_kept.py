"""A Kronecker factor distributed over a sum is gathered, and the gathered spelling is kept.

`I kron A + I kron B` is the matrix I kron (A + B): one product where the first is a sum of two, the same matrix with
fewer top-level parts and cheaper to realize. Exploration adds a rule's right side to a class only when the class holds
no member that reads as it does; were the gathered side turned away (the right side I kron (A + B) "represented" by the
sum that the class already holds), the class would keep the dearer spelling alone, and on the witness (the MERGING
program of test_exploration_limits, N = 3) the least subnormalization would go from 8.246 to 8.472 and T from 4 to 32.
The invariant may turn a right side away only where the class holds a member that is the same combination with as few or
fewer parts; a right side that gathers (fewer top-level parts) is a member of the class.

The class: a common Kronecker factor F distributed over a sum, over generated pairs and triples of summands at N = 3:
  shapes   F kron A + F kron B, with F the identity I (the indicator [i == j]), a dense matrix or a triangular one;
           A kron F + B kron F with F the identity; three summands F kron A + F kron B + F kron C;
           F kron (A - A) + F kron B, a factor that nets out to nothing (that summand is zero);
  pairs    two indicators, i + j with i - j, two weighted indicators, a dense pair, an indicator with a dense one.
Two properties of every case (one compile each):
  1. the least subnormalization is no larger than the ceiling, and at the ceiling T + R is no larger. The ceilings are
     from a recorded build before that right-side test; a case that gets BETTER is fine and is printed (pytest -rP).
  2. where that build's least-subnormalization realization holds no sum of two products with a common factor, neither
     does this one (the sum is gathered, not merely as cheap).
Run as a script with --record it prints, per case, alpha, T + R, and whether the realization holds such a sum, as JSON
lines (used to fill the ceilings from that build)."""
import json
import re
import sys
from functools import lru_cache

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

N = 3
IDENTITY = 'def F = [| [i == j] | i, j : Range N |]\n'
DENSE = 'def F = [| i + 2 * j + 1 | i, j : Range N |]\n'
TRIANGULAR = 'def F = [| [i <= j] | i, j : Range N |]\n'
PAIRS = [
    ('[i == j]', '[i < j]'),
    ('i + j', 'i - j'),
    ('2 * [i == j]', '3 * [i < j]'),
    ('i + j + 1', 'i - j + 2'),
    ('[i == j]', 'i + 1'),
]
TRIPLES = [
    ('[i == j]', '[i < j]', '[j < i]'),
    ('i + j', 'i - j', 'i + 1'),
    ('i + j + 1', 'i - j + 2', '2 * i + j'),
]


def matrix(body):
    return f'[| {body} | i, j : Range 2 |]'


def cases():
    """(id, source) for every case; an id reads shape-factor-pair (pair k of PAIRS, triple k of TRIPLES)."""
    out = []
    for k, (a, b) in enumerate(PAIRS, 1):
        out.append((f'identity-left-pair-{k}', f'param N >= 1\n{IDENTITY}F kron {matrix(a)} + F kron {matrix(b)}'))
        out.append((f'identity-right-pair-{k}', f'param N >= 1\n{IDENTITY}{matrix(a)} kron F + {matrix(b)} kron F'))
        out.append((f'dense-left-pair-{k}', f'param N >= 1\n{DENSE}F kron {matrix(a)} + F kron {matrix(b)}'))
        out.append((f'triangular-left-pair-{k}', f'param N >= 1\n{TRIANGULAR}F kron {matrix(a)} + F kron {matrix(b)}'))
        # a factor that nets out to nothing (A - A): that summand is zero and costs nothing
        out.append((f'identity-left-zero-pair-{k}',
                    f'param N >= 1\n{IDENTITY}F kron ({matrix(a)} - {matrix(a)}) + F kron {matrix(b)}'))
    for k, (a, b, c) in enumerate(TRIPLES, 1):
        out.append((f'identity-left-triple-{k}',
                    f'param N >= 1\n{IDENTITY}F kron {matrix(a)} + F kron {matrix(b)} + F kron {matrix(c)}'))
    return out


CASES = dict(cases())


@lru_cache(maxsize=None)
def compiled(src):
    prog = marble.check_source(src)
    report, *_ = compiler.compile(core_mlir.program(prog), {'N': [str(N)]}, {}, False, False, False, without_rules=[])
    return json.loads(report)


def at(member, field):
    value = member[field]
    return value['at'][0] if isinstance(value, dict) and 'at' in value else value


def least_alpha_cost(report):
    """(alpha decimal text, least T + R among the points of the least alpha, that point's realization)."""
    points = report['frontier']
    alpha = points[0]['alpha']['decimal'][0]
    same = [m for m in points if at_most(m['alpha']['decimal'][0], alpha)]
    best = min(same, key=lambda m: int(at(m, 't')) + int(at(m, 'r')))
    return alpha, int(at(best, 't')) + int(at(best, 'r')), best['realization']


def at_most(alpha, other):
    """alpha <= other, on the compiler's decimal text (ten digits), with the last digit's slack."""
    return float(alpha) <= float(other) * (1 + 1e-9)


def split(text, separator):
    """text split at `separator` where it stands outside every bracket."""
    parts, depth, start = [], 0, 0
    for k, ch in enumerate(text):
        depth += 1 if ch in '(⟨[' else -1 if ch in ')⟩]' else 0
        if depth == 0 and text.startswith(separator, k):
            parts.append(text[start:k])
            start = k + len(separator)
    return parts + [text[start:]]


def holds_common_factor_sum(realization):
    """True where some sum in the realization has two summands that are products sharing a factor."""
    def groups(text):
        depth, stack, found = 0, [], []
        for k, ch in enumerate(text):
            if ch == '(':
                stack.append(k)
            elif ch == ')' and stack:
                found.append(text[stack.pop() + 1:k])
        return found
    for inner in groups(realization):
        summands = [s.strip() for s in split(inner, ' + ')]
        if len(summands) < 2:
            continue
        factors = [set(f.strip() for f in split(s.strip('() '), ' ⊗ ')) if ' ⊗ ' in s else None for s in summands]
        for first in range(len(factors)):
            for second in range(first + 1, len(factors)):
                if factors[first] and factors[second] and factors[first] & factors[second]:
                    return True
    return False


CEILING = {  # case: (least alpha, T + R at it, whether that realization holds a sum of products with a common factor)
    'identity-left-pair-1': ('1.618033989', 8, False),
    'identity-right-pair-1': ('1.618033989', 8, False),
    'dense-left-pair-1': ('33.97871376', 210, False),
    'triangular-left-pair-1': ('4.854101966', 26, False),
    'identity-left-zero-pair-1': ('1.000000000', 4, False),
    'identity-left-pair-2': ('2.828427125', 4, False),
    'identity-right-pair-2': ('2.828427125', 4, False),
    'dense-left-pair-2': ('59.39696962', 216, False),
    'triangular-left-pair-2': ('8.485281374', 22, False),
    'identity-left-zero-pair-2': ('1.000000000', 4, False),
    'identity-left-pair-3': ('4.000000000', 8, False),
    'identity-right-pair-3': ('4.000000000', 8, False),
    'dense-left-pair-3': ('84.00000000', 210, False),
    'triangular-left-pair-3': ('12.00000000', 26, False),
    'identity-left-zero-pair-3': ('3.000000000', 4, False),
    'identity-left-pair-4': ('8.246211251', 5, False),
    'identity-right-pair-4': ('8.246211251', 5, False),
    'dense-left-pair-4': ('173.1704363', 222, False),
    'triangular-left-pair-4': ('24.73863375', 23, False),
    'identity-left-zero-pair-4': ('4.236067977', 10, False),
    'identity-left-pair-5': ('4.130648587', 10, False),
    'identity-right-pair-5': ('4.130648587', 10, False),
    'dense-left-pair-5': ('86.74362032', 236, False),
    'triangular-left-pair-5': ('12.39194576', 28, False),
    'identity-left-zero-pair-5': ('3.162277660', 5, False),
    'identity-left-triple-1': ('2.000000000', 10, False),
    'identity-left-triple-2': ('5.830951895', 5, False),
    'identity-left-triple-3': ('11.74240011', 10, False),
}


@pytest.mark.parametrize('case', CASES)
def test_a_distributed_factor_costs_no_more_than_before(case):
    src = CASES[case]
    alpha, tr, _ = least_alpha_cost(compiled(src))
    want_alpha, want_tr, _ = CEILING[case]
    assert at_most(alpha, want_alpha), f'the least alpha is larger: {alpha} against {want_alpha}'
    if at_most(want_alpha, alpha):
        assert tr <= want_tr, f"T + R {tr} against the ceiling's {want_tr}"
        if tr < want_tr:
            print(f'BETTER: T + R {tr} against {want_tr} at alpha {alpha}')
    else:
        print(f'BETTER: alpha {alpha} against {want_alpha}')


@pytest.mark.parametrize('case', CASES)
def test_a_gathered_sum_stays_gathered(case):
    src = CASES[case]
    _, _, realization = least_alpha_cost(compiled(src))
    _, _, before_holds = CEILING[case]
    if before_holds:
        pytest.skip('the build before c85b242a held such a sum itself')
    assert not holds_common_factor_sum(realization), realization[:300]


if __name__ == '__main__':
    if '--record' in sys.argv:
        for key, src in CASES.items():
            try:
                a, tr, realization = least_alpha_cost(compiled(src))
                print(json.dumps({'id': key, 'src': src, 'alpha': a, 'tr': tr, 'holds': holds_common_factor_sum(realization),
                                  'realization': realization[:160]}, ensure_ascii=False), flush=True)
            except Exception as err:  # a case the compiler refuses is reported, not hidden
                print(json.dumps({'id': key, 'src': src, 'error': str(err)[:200]}), flush=True)
