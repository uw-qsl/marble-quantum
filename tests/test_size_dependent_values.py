"""A value that depends on the target size is computed at the size it is used at, whatever sizes are requested with
it and in whatever order. Two generated families:
- entries that depend on the size: M = f(n)·I + J on Qubits n, J the all-ones matrix, whose σ₁ is
  max(|2^n + f(n)|, |f(n)|) by hand (J has the eigenvalue 2^n on the uniform vector and 0 on every vector orthogonal to
  it), with f growing, shrinking and changing sign with n; f written directly (the neighbours, right), as a
  table's entry (a Value table's only entry and its second one, an Index table's), and as a const times an entry;
- bounds whose best one changes between sizes: a pin past its family, M_ij = i + 1 + c·j for i < N − 1 (the uniform
  witness and an entry cross between N = 2 and 3), and a difference of two Pauli chains whose best product state moves
  with n; σ₁ from the denotation;
- sizes that change what applies: a per-value loader under a 32-bit budget, whose counts are past it at n = 20 only
  (each size's status given by hand), a beam whose constructions' regimes change with m, and the fourth-order
  derivative, whose characters hold from n >= j (sizes below and above their thresholds in one request);
- two parameters: the torus Laplacian on Lx by Ly sites.
Each program is compiled at each of its sizes alone, at every two and at every three, in every order of each
parameter's sizes (lowering off), and:

  refused alone       each size, valid alone, compiles alone with a frontier member (asserted, never listed);
  internal error      no request stops with one;
  fails together      nothing that compiles at each of its sizes alone fails together;
  status              where each size's status is known by hand (priced, counts past a budget, alpha unknown), every
                      member has it at that size in every request;
  alpha below sigma1, lower bound above sigma1    at every size of every request;
  tight claim false   a tight claim, alpha <= C sigma1 from its threshold on (compiler/lib/Certify/Tight.h), holds at
                      each size of its request from the threshold, and at the threshold and the two sizes after it,
                      each compiled alone;
  order changes       the same sizes in another order compile or fail alike, and give each size the same members (as a
                      multiset of names) with the same values (the status, alpha, T, R, lo, the verdicts and the tight
                      claim);
  differs together    a size's values in a request are the ones it has in the request of the least size and itself
                      (a compile cuts the domain at its least size: tests/test_sizes_alone_and_together.py), compared
                      for the members present in both (the frontier may differ between sizes), including the tight constant
                      and threshold.

What fails is listed in tests/ledger/size_dependent_values.tsv, one row per finding, each naming its fault
(tests/ledger/faults.tsv), compared as multisets (tools/expected_failures.py): a fix removes its rows.

Which test should have caught the class: tests/test_certificate_soundness.py compiles several sizes together and checks
every lower bound against sigma1, but its tables' entries are all numbers, so no entry read the size; and
tests/test_target_order.py reverses a request but never compares a size with the size alone, nor with three orders."""
from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pytest

import corpus_compile as C  # first: MARBLE_NATIVE, via native_override
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum._native import math as math_bindings
from marble_quantum.diagnostics import MarbleError
from marble_quantum.report_certificate import certificate_at
from marble_quantum.syntax import core_mlir

import expected_failures as E

LEDGER = E.LEDGERS / 'size_dependent_values.tsv'
FAULTS = E.LEDGERS / 'faults.tsv'
AFTER_THRESHOLD = 2  # a tight claim is also checked at the two sizes after its threshold, each compiled alone
RELATIVE = 1e-8      # alpha and lo against sigma1: their decimals carry ten significant digits

# f(n): its text in a program and its value.
GROWS = ('4.0^n', lambda n: Fraction(4) ** n)
SHRINKS = ('4.0^(-n)', lambda n: Fraction(1, 4 ** n))
CHANGES_SIGN = ('(3 - 2*n)', lambda n: Fraction(3 - 2 * n))
LINEAR = ('n', lambda n: Fraction(n))
CONST = Fraction(-2)  # the const's value where f is a const times a table's entry
ENTRY_VALUES = (('grows', GROWS), ('shrinks', SHRINKS), ('changes sign', CHANGES_SIGN))

HEADER = 'param n >= 1\n'
BODY = '[| {w} * [i == j] + 1 | i, j : Qubits n |]\n'


def program(spelling: str, f: tuple) -> tuple[str, dict, object]:
    """(the program's text, its consts, f's value at n) for one spelling of f."""
    text, value = f
    if spelling == 'direct':
        return HEADER + BODY.format(w=f'({text})'), {}, value
    if spelling == 'value table':
        return HEADER + f'table w : Range 1 -> Value = ({text})\n' + BODY.format(w='w[0]'), {}, value
    if spelling == 'second entry':
        return HEADER + f'table w : Range 2 -> Value = (1, {text})\n' + BODY.format(w='w[1]'), {}, value
    if spelling == 'index table':
        return HEADER + f'table w : Range 1 -> Index = ({text})\n' + BODY.format(w='w[0]'), {}, value
    assert spelling == 'const times'
    return (HEADER + f'const c\ntable w : Range 1 -> Value = (c * {text})\n' + BODY.format(w='w[0]'),
            {'c': str(CONST)}, lambda n: CONST * value(n))


Point = tuple  # one size: (parameter, value) pairs sorted by the parameter: (('n', 3),)
Request = tuple  # each parameter's sizes in the order requested, sorted by the parameter: (('n', (3, 1)),)


@dataclass(frozen=True)
class Member:
    """One program of a family: its text and consts, each parameter's sizes it is compiled at (the request's points are
    their product), σ₁ at a point (by hand, or from the denotation: none past the size it writes out), the budget it is
    compiled under (the fields set, None for the default) and, where it is known by hand, each point's status
    (STATUSES) for every frontier member."""
    text: str
    consts: dict
    sizes: dict[str, tuple[int, ...]]
    sigma1: Callable[[dict], float | None]
    budget: dict | None = None
    status: dict[Point, str] | None = None


# A member's status at a size: its alpha and its counts known, its counts past a budget (alpha known), or alpha past
# a budget or left to lowering.
PRICED, COUNTS_PAST, ALPHA_UNKNOWN = 'priced', 'counts past a budget', 'alpha unknown'


def by_hand(value) -> Callable[[dict], float]:
    """σ₁ of f(n)·I + J on 2^n rows."""
    return lambda point: float(max(abs(2 ** point['n'] + value(point['n'])), abs(value(point['n']))))


def of_denotation(text: str, consts: dict) -> Callable[[dict], float | None]:
    def sigma1(point: dict) -> float | None:
        try:
            matrix = marble.evaluate_with_doubles(marble.check_source(text), point,
                                     {c: complex(Fraction(v)) for c, v in consts.items()}).matrix
        except MarbleError:  # past the size the denotation writes out (2^8 rows)
            return None
        return float(np.linalg.svd(np.asarray(matrix, dtype=complex), compute_uv=False)[0])
    return sigma1


def entry_member(spelling: str, f: tuple) -> Member:
    text, consts, value = program(spelling, f)
    return Member(text, consts, {'n': (1, 2, 3)}, by_hand(value))


def crossing_member(text: str, sizes: dict[str, tuple[int, ...]], **known) -> Member:
    return Member(text, {}, sizes, of_denotation(text, {}), **known)


PIN = 'param N >= 2\n[| sum k : Range N. [k == i + 1] * (k + {c} * j) | i, j : Range N |]\n'
CHAINS = ('param n >= 3\nuse pauli(Qubits n)\n(sum k : Range n. Z(k) @ Z((k + 1) mod n) + X(k)) - '
          '(sum k : Range (n - 1). Z(k) @ Z(k + 1) + {a} * X(k))\n')
# A per-value loader (the Hilbert matrix) under a 32-bit budget: its R is 4 at n = 1 and 16 at n = 2, but 2^40 at
# n = 20, past the budget there only (alpha, 2^n, is still known); the status by hand.
LOADER = 'param n >= 1\n[| 1.0 / (i + j + 1) | i, j : Qubits n |]\n'
# A beam with supports (the evaluation's row 43): its constructions apply in regimes that change with m (the tight
# gather's alpha is priced at the least size of a request only).
BEAM = (C.ROOT / 'eval' / 'programs' / 'fem_q4_elasticity_beam.mb').read_text()
# Two parameters: the torus Laplacian on Lx by Ly sites (C(Lx) ⊗ I + I ⊗ C(Ly)), whose tight verdict's evidence is
# chosen per request.
TORUS = (C.ROOT / 'tests' / 'programs' / 'stress' / 'K' / 'K1.mb').read_text()
# Sizes below a bound's threshold beside sizes above it: the fourth-order first derivative on 2^n points (the
# evaluation's), whose characters at 2π·p/2^j hold from n >= j.
DERIVATIVE = (C.ROOT / 'eval' / 'programs' / 'first_derivative_order4_periodic.mb').read_text()
FAMILY = {f'{spelling}, {name}': entry_member(spelling, f)
          for spelling in ('direct', 'value table', 'second entry', 'const times')
          for name, f in ENTRY_VALUES}
FAMILY.update({f'index table, {name}': entry_member('index table', f)
               for name, f in (('changes sign', CHANGES_SIGN), ('grows', LINEAR))})
FAMILY.update({f'pin past its family, c = {c}': crossing_member(PIN.format(c=c), {'N': (2, 3, 4)}) for c in (1, 2)})
FAMILY.update({f'difference of chains, a = {a}': crossing_member(CHAINS.format(a=a), {'n': (3, 4, 5)}) for a in (2, 3)})
FAMILY['loader past a budget at one size'] = crossing_member(
    LOADER, {'n': (1, 2, 20)}, budget={'number_bits': 32},
    status={(('n', 1),): PRICED, (('n', 2),): PRICED, (('n', 20),): COUNTS_PAST})
FAMILY['beam with regimes that change with m'] = crossing_member(BEAM, {'m': (1, 2, 3)})
FAMILY['torus on two sizes'] = crossing_member(TORUS, {'Lx': (2, 3), 'Ly': (1, 3)})
FAMILY['derivative below and above its characters\' thresholds'] = crossing_member(DERIVATIVE, {'n': (0, 1, 2)})


def orders(sizes: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Each size alone, every two and every three, in every order."""
    return [order for count in range(1, len(sizes) + 1) for chosen in itertools.combinations(sizes, count)
            for order in itertools.permutations(chosen)]


def requests(sizes: dict[str, tuple[int, ...]]) -> list[Request]:
    """Every combination of each parameter's orders."""
    names = sorted(sizes)
    return [tuple(zip(names, choice)) for choice in itertools.product(*(orders(sizes[p]) for p in names))]


def points(request: Request) -> list[Point]:
    """The request's sizes: the product of each parameter's."""
    names = [p for p, _ in request]
    return [tuple(zip(names, values)) for values in itertools.product(*(vs for _, vs in request))]


def in_order(request: Request) -> Request:
    return tuple((p, tuple(sorted(vs))) for p, vs in request)


def alone(point: Point) -> Request:
    return tuple((p, (v,)) for p, v in point)


def with_least(request: Request, point: Point) -> Request:
    """The request of the request's least sizes and the point's (a compile cuts the domain at its least sizes)."""
    at = dict(point)
    return tuple((p, tuple(sorted({min(vs), at[p]}))) for p, vs in request)


def request_text(request: Request) -> str:
    return ' '.join(f'{p}=' + ','.join(map(str, vs)) for p, vs in request)


def point_text(point: Point) -> str:
    return ' '.join(f'{p}={v}' for p, v in point)


def compiled(prog, member: Member, request: Request) -> tuple[dict | None, str]:
    """Each point's members, (realization, values) sorted, else None with the refusal ('internal error' kept in it)."""
    budget = None
    if member.budget:
        budget = math_bindings.Budget()
        for field, value in member.budget.items():
            setattr(budget, field, value)
    try:
        text, _, diagnostics, failed = compiler.compile(core_mlir.program(prog),
                                                        {p: [str(v) for v in vs] for p, vs in request}, member.consts,
                                                        False, False, False, budget)
    except compiler.CompilerError as err:
        return None, str(err)
    report = json.loads(text)
    if failed or not report['frontier']:
        return None, diagnostics or 'no frontier'
    out = {}
    for k, target in enumerate(report['targets']):
        point = tuple(sorted((p, int(v)) for p, v in target.items()))
        out[point] = sorted((m['realization'], values_at(m, k)) for m in report['frontier'])
    return out, ''


def values_at(member: dict, k: int) -> tuple:
    """A member's values at the request's k-th size, as compared: its status, alpha, its counts, lo and the verdicts."""
    certificate = certificate_at(member, k)
    tight, bounded = certificate['verdicts']['tight'], certificate['verdicts']['bounded']
    alpha, t, r = member['alpha']['decimal'][k], member['t']['at'][k], member['r']['at'][k]
    if member.get('excludedAtSize') and member['excludedAtSize'][k]:
        status = 'excluded'
    elif alpha == 'unknown':
        status = ALPHA_UNKNOWN
    else:
        status = COUNTS_PAST if 'unknown' in (t, r) else PRICED
    return (('status', status), ('alpha', alpha), ('t', t), ('r', r), ('lo', certificate['lo']['decimal']),
            ('tight', tight['verdict']), ('bounded', bounded['verdict']),
            ('tight claim', (tight['constant'], tuple(sorted((tight['from'] or {}).items())))))


def number(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def by_name(listed: list) -> dict[str, list]:
    out = defaultdict(list)
    for name, values in listed:
        out[name].append(values)
    return out


def differences(where: str, kind: str, first: list, second: list) -> list[tuple]:
    """The members of one name present in both of two requests at one size, field by field:
    (at, kind, member, field)."""
    ones, others = by_name(first), by_name(second)
    out = []
    for name in sorted(ones.keys() & others.keys()):
        a, b = sorted(ones[name]), sorted(others[name])
        if len(a) != len(b):
            out.append((where, kind, name, 'members of this name'))
            continue
        out += [(where, kind, name, x[0]) for va, vb in zip(a, b) for x, y in zip(va, vb)
                if x != y]
    return out


def presence(where: str, first: list, second: list) -> list[tuple]:
    """The members' names in two requests of the same sizes at one size, compared as multisets: each name more often
    in one of them a finding (at, 'order changes', member, 'present'), once for each time more."""
    a, b = Counter(name for name, _ in first), Counter(name for name, _ in second)
    return [(where, 'order changes', name, 'present') for name in sorted(((a - b) + (b - a)).elements())]


def every_point(member: Member) -> list[Point]:
    return points(tuple((p, member.sizes[p]) for p in sorted(member.sizes)))


def refused_alone(member: Member, results: dict) -> list[Point]:
    """The sizes, each valid alone, whose compile alone was refused or has no frontier member."""
    return [point for point in every_point(member) if not results[alone(point)][0]]


def request_findings(member: Member, results: dict) -> list[tuple]:
    """What the requests' outcomes show against each other: (request, at, kind, member, field). An internal error;
    a request that fails where each of its sizes compiles alone; between two orders of the same sizes, one that
    compiles where the other does not, a member present more often in one, and each field that differs; between a
    request and the one of its least sizes and a size, each field of the members present in both (the frontier may
    differ: a member dominated at one size need not be at another)."""
    out = [(request_text(request), '-', 'internal error', '-', '-')
           for request, (_, refusal) in results.items() if C.is_compiler_fault(refusal)]
    for request, (members, refusal) in results.items():
        text = request_text(request)
        every_alone = all(results[alone(point)][0] for point in points(request))
        if members is None and every_alone and len(points(request)) > 1 and not C.is_compiler_fault(refusal):
            out.append((text, '-', 'fails together', '-', '-'))
        ordered = results[in_order(request)][0]
        if request != in_order(request) and (members is None) != (ordered is None):
            out.append((text, '-', 'order changes', '-', 'compiles'))
        if members is None:
            continue
        for point in points(request):
            at = point_text(point)
            if request != in_order(request) and ordered is not None:
                out += [(text, *d) for d in presence(at, ordered[point], members[point])]
                out += [(text, *d) for d in differences(at, 'order changes', ordered[point], members[point])]
            apart_request = with_least(request, point)
            apart = results[apart_request][0] if apart_request in results else None
            if apart is not None and apart_request != in_order(request):
                out += [(text, *d) for d in differences(at, 'differs together', apart[point], members[point])]
    return out


def status_findings(member: Member, results: dict) -> list[tuple]:
    """Where a member's status at each size is known by hand: each frontier member's status at each size of every
    request against it (request, at, 'status', member, the status seen)."""
    if member.status is None:
        return []
    return [(request_text(request), point_text(point), 'status', name, dict(values)['status'])
            for request, (members, _) in results.items() for point, listed in (members or {}).items()
            for name, values in listed if dict(values)['status'] != member.status[point]]


def bound_findings(results: dict, sigma1: dict) -> list[tuple]:
    """alpha below and lo above sigma1 at every size of every request: (request, at, kind, member, field)."""
    out = []
    for request, (members, _) in results.items():
        for point, listed in (members or {}).items():
            if sigma1[point] is None:
                continue
            for name, values in listed:
                got = dict(values)
                alpha, lo = number(got['alpha']), number(got['lo'])
                at = (request_text(request), point_text(point))
                if alpha is not None and alpha < sigma1[point] * (1 - RELATIVE):
                    out.append((*at, 'alpha below sigma1', name, 'alpha'))
                if lo is not None and lo > sigma1[point] * (1 + RELATIVE):
                    out.append((*at, 'lower bound above sigma1', name, 'lo'))
    return out


def claim_findings(prog, member: Member, results: dict, sigma1: dict) -> list[tuple]:
    """Each tight claim against sigma1 at its request's sizes from its threshold, and at the threshold and the sizes
    after it (each parameter one and two more) compiled alone: (request, at, kind, member, field)."""
    out, compiled_alone = [], {}
    for request, (members, _) in results.items():
        claims = {(name, dict(v)['tight claim']) for listed in (members or {}).values() for name, v in listed
                  if dict(v)['tight'] == 'yes'}
        for name, (constant, start) in sorted(claims):
            c = float(Fraction(constant)) * (1 + 1e-9)
            least = {p: min(vs) for p, vs in request}
            threshold = {p: max(least[p], int(dict(start).get(p, least[p]))) for p in least}
            checked = [(point, members) for point in points(request)
                       if all(v >= threshold[p] for p, v in point)]
            for step in range(AFTER_THRESHOLD + 1):
                point = tuple(sorted((p, v + step) for p, v in threshold.items()))
                if point not in compiled_alone:
                    compiled_alone[point] = compiled(prog, member, alone(point))[0]
                    sigma1.setdefault(point, member.sigma1(dict(point)))
                checked.append((point, compiled_alone[point]))
            for point, at in checked:
                for other, v in (at or {}).get(point, []):
                    alpha = number(dict(v)['alpha'])
                    if other == name and alpha is not None and sigma1[point] is not None and \
                            alpha > c * sigma1[point] * (1 + RELATIVE):
                        out.append((request_text(request), point_text(point), 'tight claim false', name,
                                    f'C {constant}'))
    return sorted(set(out))


def outcomes(prog, member: Member) -> dict:
    return {request: compiled(prog, member, request) for request in requests(member.sizes)}


def findings(prog, member: Member, results: dict) -> list[tuple]:
    """Every finding of one program over every request: (request, at, kind, member, field)."""
    sigma1 = {point: member.sigma1(dict(point)) for point in every_point(member)}
    return sorted(request_findings(member, results) + status_findings(member, results) +
                  bound_findings(results, sigma1) + claim_findings(prog, member, results, sigma1))


def ledger_rows(name: str) -> list[tuple]:
    return [(r['request'], r['at'], r['finding'], r['member'], r['field']) for r in E.read_rows(LEDGER)
            if r['program'] == name]


@pytest.mark.parametrize('name', sorted(FAMILY))
def test_a_value_that_depends_on_the_size_is_computed_at_its_size(name):
    member = FAMILY[name]
    prog = marble.check_source(member.text, name)
    results = outcomes(prog, member)
    assert not refused_alone(member, results), f'{name}: refused alone at {refused_alone(member, results)}'
    unlisted, gone = E.differences(ledger_rows(name), findings(prog, member, results))
    message = E.described(unlisted, gone, LEDGER.name)
    assert not message, f'{name}:\n{message}'


def test_each_ledger_row_names_a_known_fault_and_a_family_member():
    known = {row['fault'] for row in E.read_rows(FAULTS)}
    for row in E.read_rows(LEDGER):
        assert row['program'] in FAMILY and row['fault'] in known, row


def test_the_family_is_its_own_neighbour_written_directly():
    """Every spelling of one f denotes the same matrix as f written directly (the denotation, n = 1 and 2)."""
    for spelling in ('value table', 'second entry', 'const times'):
        for name in ('grows', 'shrinks', 'changes sign'):
            text, consts, _ = program(spelling, dict(ENTRY_VALUES)[name])
            direct, _, value = program('direct', dict(ENTRY_VALUES)[name])
            for n in (1, 2):
                got = marble.evaluate_with_doubles(marble.check_source(text), {'n': n}, {c: complex(Fraction(v))
                                                                            for c, v in consts.items()})
                want = marble.evaluate_with_doubles(marble.check_source(direct), {'n': n})
                scale = float(CONST) if spelling == 'const times' else 1.0
                # the const scales f only: M = c f I + J against f I + J
                assert all(abs(complex(g) - (complex(w) if i != j else complex(w) - float(value(n)) +
                                             scale * float(value(n)))) < 1e-12
                           for i, (grow, wrow) in enumerate(zip(got.matrix, want.matrix))
                           for j, (g, w) in enumerate(zip(grow, wrow))), (spelling, name, n)


SYNTHETIC = Member('', {}, {'n': (1, 2, 3)}, lambda point: None)


def listed(*names: str) -> list:
    """A size's members as compiled() lists them: each of these names, priced, with the same values."""
    values = (('status', PRICED), ('alpha', '1.000000000'), ('t', '0'), ('r', '0'), ('lo', '1.000000000'),
              ('tight', 'unknown'), ('bounded', 'unknown'), ('tight claim', (None, ())))
    return sorted((name, values) for name in names)


def each(*names: str) -> dict:
    """Every request of SYNTHETIC compiled, each of its sizes with these members."""
    return {request: ({point: listed(*names) for point in points(request)}, '') for request in requests(SYNTHETIC.sizes)}


def test_a_refusal_alone_or_in_one_order_is_found():
    refused = {request: (None, 'error: no route') for request in requests(SYNTHETIC.sizes)}
    assert refused_alone(SYNTHETIC, refused) == [(('n', 1),), (('n', 2),), (('n', 3),)]
    compiled_every = each('a')
    assert refused_alone(SYNTHETIC, compiled_every) == [] and request_findings(SYNTHETIC, compiled_every) == []
    compiled_every[(('n', (3, 1)),)] = (None, 'error: no route')
    assert sorted(request_findings(SYNTHETIC, compiled_every)) == [('n=3,1', '-', 'fails together', '-', '-'),
                                                                    ('n=3,1', '-', 'order changes', '-', 'compiles')]


def test_a_member_lost_in_one_order_is_found_and_between_other_sizes_is_not():
    both = each('a', 'b')
    lost = dict(both)
    lost[(('n', (2, 1)),)] = ({(('n', 1),): listed('a', 'b'), (('n', 2),): listed('a')}, '')
    assert request_findings(SYNTHETIC, lost) == [('n=2,1', 'n=2', 'order changes', 'b', 'present')]
    smaller = dict(both)  # a member dominated alone at n = 1 is no finding: the frontier may differ between sizes
    smaller[(('n', (1,)),)] = ({(('n', 1),): listed('a')}, '')
    assert request_findings(SYNTHETIC, smaller) == []


def test_a_request_of_two_parameters_is_every_pair_of_their_orders():
    sizes = {'N': (2, 3), 'M': (2, 3)}
    assert len(requests(sizes)) == 16  # each parameter's 4 orders
    assert points((('M', (3, 2)), ('N', (2,)))) == [(('M', 3), ('N', 2)), (('M', 2), ('N', 2))]
    assert with_least((('M', (3, 2)), ('N', (3, 2))), (('M', 3), ('N', 2))) == (('M', (2, 3)), ('N', (2,)))
