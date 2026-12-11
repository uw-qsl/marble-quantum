"""At the same request minima, each size reads the same family. A program at two or three of its sizes is compiled at
each size alone, at each size with the request's least size, then at all of them together, in order and reversed
(each parameter's sizes as one request: their product, every point of which is compiled alone too), lowering off;
every compile's outcome is kept (its members, or its refusal, an internal error told apart), and:

  internal error    no compile of any of these requests stops with an internal error;
  fails together    nothing that compiles alone at every point fails together, in order or reversed;
  differs together  a member present apart and together has the same alpha, lower bound, counts (T, R, qubits, gates)
                    and verdicts (efficient, exact, alpha polylog, tight and bounded), including the tight constant and
                    threshold at a point. Each differing field is a finding. "Apart" is the point with the request's least size (a compile cuts the
                    domain at its least size: a Range of 1 is no axis there, corpus_compile.py, so a point alone and
                    the same point in a request from a smaller size may rightly be two plans under one name; with the
                    least size in both, the cut is the same: the property decided for this test). Where the point and
                    the least size are the whole request, apart is the request itself and is not compared again. The
                    frontier itself may differ, since a member dominated at one size may not be at another;
  order changes     the reversed request compiles exactly when the request in order does, with the same members and
                    the same values at each point, the tight claim's constant and threshold too;
  alpha below sigma1, lower bound above sigma1: at every point of every request, where the front end writes the
                    matrix out (at most 2^8 rows), against its largest singular value (0 too);
  tight claim false a "tight" verdict's claim, alpha(N) <= C b(N) from its threshold N0 on for some lower bound b
                    (compiler/lib/Certify/Verdicts.cpp, Tight.h), checked with the claiming request's own alpha and
                    lower bounds of that member (lo and the others it reports), at each of its points at or past N0,
                    and alpha <= C sigma1 there; a claim whose threshold no point of its request reaches is checked at
                    N0 itself, compiled alone (each value at most THRESHOLD_MOST), else recorded.

With the same least sizes and no budget cut, a size's values are independent of its neighbours and their order.
Under a cut every claim remains valid, and a weaker certificate names the budget to raise for its size in
verdicts.stoppedBy and in a warning. Standalone requests on another domain are checked against the matrix. Only tight
claims whose threshold could not be checked are recorded in tests/ledger/sizes_recorded.tsv.

What is wrong is listed in tests/ledger/sizes_faults.tsv, each row naming its fault (tests/ledger/faults.tsv):
one row per finding (the point, the kind, the member's full realization, the field or the request it is in), compared
as multisets (tools/expected_failures.py), so a new member, a new field or a partial fix shows. A program the ledgers
name is never skipped: it is compiled at the requests they name, and a front end that now refuses it fails. The default
run checks the ledgers' requests of DEFAULT_PROGRAMS and CONTROLS (a few seconds); MARBLE_LONG=1 checks every request
of the ledgers and every program of the corpora that has two sizes or more (a program the front end refuses is listed
in tests/ledger/frontier_unchecked.tsv; a program of one size has nothing to combine), about three CPU-minutes; split
it with tools/pytest_shard.py:

    MARBLE_LONG=1 PYTHONPATH=tools .venv/bin/python -m pytest -q -p no:cacheprovider \
        tests/test_sizes_alone_and_together.py
"""
from __future__ import annotations

import itertools
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pytest

import corpus_compile as C
import frontier_soundness as F
from marble_quantum._native import compiler
from marble_quantum.diagnostics import MarbleError
from marble_quantum.report_certificate import certificate_at
from marble_quantum.syntax import core_mlir

import expected_failures as E

ROOT = F.ROOT
LEDGER = E.LEDGERS / 'sizes_faults.tsv'
RECORDED = E.LEDGERS / 'sizes_recorded.tsv'
FAULTS = E.LEDGERS / 'faults.tsv'
LONG = os.environ.get('MARBLE_LONG') == '1'
COUNTS = ('t', 'r', 'qubits', 'gates')
MOST_POINTS = 27     # a request of more points takes each parameter's first two sizes
THRESHOLD_MOST = 64  # a tight claim's threshold compiled alone where each of its values is at most this
TIGHT_DIGITS = 1e-9  # the tight constant's decimal carries ten significant digits
# Right, compiled at several sizes: a corpus program of one parameter and one of two, and two whose table entry
# reads the size (once evaluated at the first size requested: tests/test_size_dependent_values.py has the family).
CONTROLS = ('tests/programs/corpus/L12.mb', 'tests/programs/corpus/L28.mb',
            'tests/fault_cases/table-entry-changing-sign.mb', 'tests/fault_cases/table-entry-shrinking.mb')
# The default run's programs: one or more for each fault whose site was read (tests/ledger/faults.tsv); the long run
# checks every row of the ledger, those of the faults not yet attributed to a site too.
DEFAULT_PROGRAMS = ('tests/programs/rules/image-extraction-shift.mb', 'tests/programs/stress/A/A4.mb',
                    'tests/integration_cases/scaled_difference_minus.mb', 'tests/programs/normalize/V17.mb')

INTERNAL = 'internal error'
FAILS = 'fails together'
DIFFERS = 'differs together'
ORDER = 'order changes'
TIGHT = 'tight claim false'
KINDS = (INTERNAL, FAILS, DIFFERS, ORDER, F.ALPHA_BELOW, F.LOWER_ABOVE, TIGHT)
CLAIM_UNREACHED = 'tight claim unchecked'
RECORDED_KINDS = (CLAIM_UNREACHED,)
# The requests' names, as a finding's `field` names the request a wrong bound or claim is in.
IN_ORDER, REVERSED, AT_LEAST_SIZE, ALONE_REQUEST = 'in order', 'reversed', 'with the least size', 'alone'


@dataclass
class Compiled:
    """One request's outcome: each point's members (realization, its values there), else the refusal, with an
    internal error told apart."""
    members: dict | None
    refusal: str = ''
    internal: bool = False


def request_text(sizes: dict) -> str:
    """A request as the ledger writes it: `n=1,2,3`, `L=2,3 d=2,3`."""
    return ' '.join(f'{p}={",".join(str(v) for v in vs)}' for p, vs in sorted(sizes.items()))


def request_of(text: str) -> dict:
    return {p: [int(v) for v in vs.split(',')] for p, vs in (part.split('=') for part in text.split())}


def request_for(points: list[dict]) -> dict:
    """Each parameter's sizes over the points, in their order; each parameter's first two where their product would
    pass MOST_POINTS."""
    sizes = {p: list(dict.fromkeys(point[p] for point in points)) for p in sorted(points[0])}
    if len(list(itertools.product(*sizes.values()))) > MOST_POINTS:
        sizes = {p: vs[:2] for p, vs in sizes.items()}
    return sizes


def point_text(point: tuple) -> str:
    return ' '.join(f'{p}={v}' for p, v in point)


def compiled(prog, consts: dict, sizes: dict) -> Compiled:
    try:
        text, _, diagnostics, failed = compiler.compile(core_mlir.program(prog),
                                                        {p: [str(v) for v in vs] for p, vs in sizes.items()},
                                                        consts, False, False, False)
    except compiler.CompilerError as err:
        return Compiled(None, C.refusal(str(err)), C.is_compiler_fault(str(err)))
    report = json.loads(text)
    if failed or not report['frontier']:
        return Compiled(None, C.refusal(diagnostics or 'no frontier'), C.is_compiler_fault(diagnostics or ''))
    out = {}
    for k, target in enumerate(report['targets']):
        point = tuple(sorted((p, int(v)) for p, v in target.items()))
        out[point] = sorted((m['realization'], values_at(m, k)) for m in report['frontier'])
    return Compiled(out)


def values_at(member: dict, k: int) -> tuple:
    """A member's values at the request's k-th point, as compared: alpha exactly, its decimal, lo's decimal, the counts
    and the verdicts' words; then the tight claim's constant and threshold, and every lower bound the certificate
    holds there (lo and the others, compiler/include/marble/compiler/Report.h's `also`), by which a tight claim is
    earned: some lower bound b with alpha <= C b from the threshold on (compiler/lib/Certify/Verdicts.cpp)."""
    certificate = certificate_at(member, k)
    tight, lo = certificate['verdicts']['tight'], certificate['lo']
    exclusions = member.get('excludedAtSize')
    return (('exclusion', (exclusions[k] or '') if exclusions else ''),
            ('alpha', member['alpha']['at'][k]), ('alpha decimal', member['alpha']['decimal'][k]),
            ('lo', lo['decimal']),
            *((c, member[c]['at'][k]) for c in COUNTS),
            ('efficient', member['efficient']), ('counts are', member['countsAre'][k]),
            ('alpha polylog', member['alphaPolylog']['verdict']), ('tight', tight['verdict']),
            ('bounded', certificate['verdicts']['bounded']['verdict']),
            ('tight claim', (tight['constant'], tuple(sorted((tight.get('from') or {}).items())))),
            ('lower bounds', tuple([lo['decimal']] + [also['decimal'] for also in lo['also']])))


COMPARED = slice(0, -1)  # every field including the tight constant and threshold, apart from alternative witnesses


def sigma1_at(prog, consts: dict, point: tuple) -> float | None:
    try:
        den = F.marble.evaluate_with_doubles(prog, dict(point), {c: complex(Fraction(v)) for c, v in consts.items()})
    except MarbleError:
        return None
    matrix = np.asarray(den.matrix, dtype=complex)
    if not np.isfinite(matrix).all():
        return None
    return float(np.linalg.svd(matrix, compute_uv=False)[0]) if matrix.size else 0.0


def number(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def field_differences(name: str, first: list, second: list, labels: tuple[str, str], where: str, kind: str,
                      compared: slice) -> list[tuple]:
    """A member's values in two requests at one point (each a list: a realization may name two members), each field
    that differs a finding (where, kind, member, field, detail)."""
    first, second = sorted(v[compared] for v in first), sorted(v[compared] for v in second)
    if len(first) != len(second):
        return [(where, kind, name, 'members of this name', f'{len(first)} {labels[0]}, {len(second)} {labels[1]}')]
    out = []
    for a_values, b_values in zip(first, second):
        out += [(where, kind, name, a[0], f'{a[1]} {labels[0]}, {b[1]} {labels[1]}')
                for a, b in zip(a_values, b_values) if a != b]
    return out


def by_name(listed: list) -> dict[str, list]:
    out = defaultdict(list)
    for name, values in listed:
        out[name].append(values)
    return out


def compare_at(where: str, single: list, together: list, labels: tuple[str, str], kind: str,
               compared: slice) -> list[tuple]:
    """The members present in both, field by field."""
    ones, both = by_name(single), by_name(together)
    return [f for name in sorted(ones.keys() & both.keys())
            for f in field_differences(name, ones[name], both[name], labels, where, kind, compared)]


def check(prog, consts: dict, sizes: dict) -> tuple[list[tuple], list[tuple]]:
    """(the findings, the recorded differences) of a program combined at `sizes`: each (point, kind, member, field,
    detail)."""
    points = [tuple(sorted(zip(sizes, values))) for values in itertools.product(*sizes.values())]
    least = {p: min(vs) for p, vs in sizes.items()}
    alone = {point: compiled(prog, consts, {p: [v] for p, v in point}) for point in points}
    apart_request = {point: {p: sorted({least[p], v}) for p, v in point} for point in points}
    whole = {p: sorted(vs) for p, vs in sizes.items()}
    forward = compiled(prog, consts, sizes)
    backward = compiled(prog, consts, {p: list(reversed(vs)) for p, vs in sizes.items()})
    apart = {point: alone[point] if dict(point) == least else forward if apart_request[point] == whole else
             compiled(prog, consts, apart_request[point]) for point in points}
    requests = [(IN_ORDER, forward), (REVERSED, backward)] + \
        [(f'{ALONE_REQUEST} at {point_text(point)}', alone[point]) for point in points] + \
        [(f'{AT_LEAST_SIZE} at {point_text(point)}', apart[point]) for point in points
         if apart[point] is not alone[point] and apart[point] is not forward]
    findings = [('-', INTERNAL, '-', label, result.refusal) for label, result in requests if result.internal]
    if all(result.members is not None for result in alone.values()):
        findings += [('-', FAILS, '-', label, result.refusal) for label, result in ((IN_ORDER, forward),
                     (REVERSED, backward)) if result.members is None and not result.internal]
    if (forward.members is None) != (backward.members is None):
        findings.append(('-', ORDER, '-', 'compiles', 'in order only' if backward.members is None else 'reversed only'))
    sigma1 = {point: sigma1_at(prog, consts, point) for point in points}
    for point in points:
        where = point_text(point)
        together = (forward.members or {}).get(point, [])
        if apart[point] is not forward:
            findings += compare_at(where, (apart[point].members or {}).get(point, []), together,
                                   ('apart', 'together'), DIFFERS, COMPARED)
        if forward.members is not None and backward.members is not None:
            ahead, behind = by_name(forward.members[point]), by_name(backward.members[point])
            findings += [(where, ORDER, name, 'present', 'in order only' if name in ahead else 'reversed only')
                         for name in sorted(ahead.keys() ^ behind.keys())]
            findings += compare_at(where, forward.members[point], backward.members[point], (IN_ORDER, REVERSED),
                                   ORDER, COMPARED)
        if sigma1[point] is None:
            continue
        for label, result in requests:
            for name, values in (result.members or {}).get(point, []):
                bounds = dict(values)
                alpha, lo = number(bounds['alpha decimal']), number(bounds['lo'])
                if alpha is not None and alpha < sigma1[point] * (1 - F.RELATIVE):
                    findings.append((where, F.ALPHA_BELOW, name, label.split(' at ')[0],
                                     f'alpha {alpha:.9g}, sigma1 {sigma1[point]:.9g}'))
                if lo is not None and lo > sigma1[point] * (1 + F.RELATIVE) + F.EPS * 64:
                    findings.append((where, F.LOWER_ABOVE, name, label.split(' at ')[0],
                                     f'lo {lo:.9g}, sigma1 {sigma1[point]:.9g}'))
    claims, unreached = tight_claims(prog, consts, requests, sigma1)
    return sorted(findings + claims), sorted(unreached)


def tight_claims(prog, consts: dict, requests: list, sigma1: dict) -> tuple[list[tuple], list[tuple]]:
    """Each request's tight claims, each checked with that request's own values of its member: alpha <= C lo (the
    certificate) and alpha <= C sigma1 at each of its points at or past the threshold; a claim no point reaches, at its
    threshold compiled alone. (findings, the claims recorded as unchecked)."""
    findings, unreached, seen = [], [], set()
    for label, result in requests:
        request = label.split(' at ')[0]
        claims = {}  # (member, constant, threshold): the request's least point, where its threshold leaves a parameter
        for point, listed in sorted((result.members or {}).items()):
            for name, values in listed:
                bounds = dict(values)
                constant, start = bounds['tight claim']
                if bounds['tight'] == 'yes' and constant not in (None, ''):
                    claims.setdefault((name, constant, start), point)
        for (name, constant, start), point in sorted(claims.items()):
            claim = float(Fraction(constant)) * (1 + TIGHT_DIGITS)
            reached = [(at, dict(v)) for at, listed in sorted(result.members.items()) for n, v in listed
                       if n == name and dict(v)['tight claim'] == (constant, start)
                       and all(dict(at).get(p, 0) >= int(x) for p, x in start)]
            for at, there in reached:
                findings += claim_violations(point_text(at), name, request, claim, there, sigma1.get(at))
            if reached or (name, constant, start) in seen:
                continue
            seen.add((name, constant, start))
            threshold = tuple(sorted({**dict(point), **{p: int(x) for p, x in start}}.items()))
            where = point_text(threshold)
            if any(v > THRESHOLD_MOST for _, v in threshold):
                unreached.append((where, CLAIM_UNREACHED, name, request, f'C {constant} from {dict(start)}'))
                continue
            there = compiled(prog, consts, {p: [v] for p, v in threshold})
            found = [dict(v) for n, v in (there.members or {}).get(threshold, []) if n == name]
            if not found:
                unreached.append((where, CLAIM_UNREACHED, name, request,
                                  f'C {constant} from {dict(start)}: the member is not at its threshold alone'))
            for values_there in found:
                findings += claim_violations(where, name, f'{request}, at its threshold alone', claim, values_there,
                                             sigma1_at(prog, consts, threshold))
    return findings, unreached


def claim_violations(where: str, name: str, request: str, claim: float, bounds: dict,
                     sigma1: float | None) -> list[tuple]:
    """A tight claim C at one point against its member's values there: alpha <= C b for its largest lower bound b
    (the certificate: some bound earns it), and alpha <= C sigma1."""
    out = []
    alpha = number(bounds['alpha decimal'])
    known = [b for b in map(number, bounds['lower bounds']) if b is not None]
    if alpha is not None and known and alpha > claim * max(known) * (1 + F.RELATIVE):
        out.append((where, TIGHT, name, f'{request}: alpha <= C lo', f'C {claim:.9g}: alpha {alpha:.9g}, largest lower '
                                                                       f'bound {max(known):.9g}'))
    if sigma1 is not None and alpha is not None and alpha > claim * sigma1 * (1 + F.RELATIVE):
        out.append((where, TIGHT, name, f'{request}: alpha <= C sigma1',
                    f'C {claim:.9g}: alpha {alpha:.9g}, sigma1 {sigma1:.9g}'))
    return out


def by_program(path) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for row in E.read_rows(path):
        out[row['program']].append(row)
    return dict(out)


def collected(program: str) -> dict | None:
    """A corpus program's own request (its sizes combined), else None: the front end refuses it, or it has one
    size."""
    path = ROOT / program
    try:
        prog = F.marble.check_file(path)
        core_mlir.program(prog)
    except MarbleError:
        return None
    points, _ = F.program_sizes(prog, path.read_text())
    sizes = request_for(points) if len(points) > 1 else None
    return sizes if sizes and len(list(itertools.product(*sizes.values()))) > 1 else None


def runs() -> list[tuple[str, dict]]:
    """(program, the request): the ledgers' requests of DEFAULT_PROGRAMS and the controls'; in the long run, every
    request the ledgers name and every corpus program's own."""
    named = defaultdict(list)
    for path in (LEDGER, RECORDED):
        for program, rows in by_program(path).items():
            named[program] += [row['request'] for row in rows]
    out = [(program, request_of(request)) for program, requests in sorted(named.items())
           for request in dict.fromkeys(requests) if LONG or program in DEFAULT_PROGRAMS]
    others = [str(p.relative_to(ROOT)) for p in F.corpus_programs()] if LONG else (*CONTROLS, *DEFAULT_PROGRAMS)
    seen = {(program, request_text(sizes)) for program, sizes in out}
    for program in others:
        sizes = collected(program)
        if program in CONTROLS:
            assert sizes, f'{program}: a control with nothing to combine'
        if sizes and (program, request_text(sizes)) not in seen:
            out.append((program, sizes))
    return out


def identity(finding: tuple) -> tuple:
    return finding[:4]


def row_identity(row: dict) -> tuple:
    return row['at'], row['finding'], row['member'], row['field']


RUNS = runs()


@pytest.mark.parametrize('program, sizes', RUNS, ids=[f'{p} {request_text(s)}' for p, s in RUNS])
def test_a_sizes_results_do_not_depend_on_the_sizes_compiled_with_it(program, sizes):
    path = ROOT / program
    try:
        prog = F.marble.check_file(path)
        core_mlir.program(prog)
    except MarbleError as err:
        pytest.fail(f'{program}: the front end refuses it ({err.code}), and a ledger names it at {request_text(sizes)}')
    _, consts = F.program_sizes(prog, path.read_text())
    request = request_text(sizes)
    found, recorded = check(prog, consts, sizes)
    message = []
    for path_of, observed in ((LEDGER, found), (RECORDED, recorded)):
        rows = [row_identity(row) for row in by_program(path_of).get(program, []) if row['request'] == request]
        unlisted, gone = E.differences(rows, [identity(f) for f in observed])
        details = {identity(f): f[4] for f in observed}
        unlisted = [(*u, details[u]) for u in unlisted]
        message.append(E.described(unlisted, gone, path_of.name))
    message = '\n'.join(filter(None, message))
    assert not message, f'{program} at {request}:\n{message}'


def test_each_ledger_row_names_a_known_fault_a_kind_and_a_corpus_program():
    known = {row['fault'] for row in E.read_rows(FAULTS)}
    programs = {str(p.relative_to(ROOT)) for p in F.corpus_programs()}
    for path, allowed in ((LEDGER, KINDS), (RECORDED, RECORDED_KINDS)):
        for program, rows in by_program(path).items():
            assert program in programs, program
            for row in rows:
                assert row['finding'] in allowed and row['request'] and row['at'] != '*' and row['field'], row
                assert row['fault'] in known if path == LEDGER else row['fault'] == '-', row


def test_a_request_is_written_and_read_back():
    assert request_text({'n': [1, 2, 3]}) == 'n=1,2,3' and request_of('L=2,3 d=4') == {'L': [2, 3], 'd': [4]}
    assert request_for([{'n': 2, 'm': 1}, {'n': 3, 'm': 1}]) == {'m': [1], 'n': [2, 3]}
    wide = [{p: v for p in 'abcd'} for v in (1, 2, 3)]
    assert request_for(wide) == {p: [1, 2] for p in 'abcd'}  # 81 points past MOST_POINTS: the first two of each


def members(**fields) -> list:
    base = {'alpha': '2', 'alpha decimal': '2.000000000', 'lo': '1.000000000', 't': '0', 'r': '0', 'qubits': '1',
            'gates': '1', 'efficient': True, 'counts are': 'exact', 'alpha polylog': 'yes', 'tight': 'yes',
            'bounded': 'yes',
            'tight claim': ('2', (('n', '1'),)), 'lower bounds': ('1.000000000', 'unknown')}
    return [('m', tuple({**base, **fields}.items()))]


def test_each_changed_field_is_a_finding_of_its_own_and_an_extra_member_shows():
    one = compare_at('n=2', members(), members(lo='1.5', t='3'), ('apart', 'together'), DIFFERS, COMPARED)
    assert [f[3] for f in one] == ['lo', 't']
    two = compare_at('n=2', members() * 2, members(), ('apart', 'together'), DIFFERS, COMPARED)
    assert [f[3] for f in two] == ['members of this name']


@pytest.mark.parametrize('labels, kind', [((IN_ORDER, REVERSED), ORDER), (('apart', 'together'), DIFFERS)])
def test_requests_with_the_same_least_sizes_compare_the_tight_claim_too(labels, kind):
    changed = members(**{'tight claim': ('3', (('n', '6'),))})
    findings = compare_at('n=2', members(), changed, labels, kind, COMPARED)
    assert [f[3] for f in findings] == ['tight claim']


def test_a_tight_claim_is_checked_as_its_certificate_and_against_sigma1_zero_too():
    """alpha 2, lo 1, sigma1 2, C 1: the norm holds (2 <= 2) and the certificate does not (2 > 1); another lower
    bound of 2 earns it."""
    bounds = dict(members()[0][1])
    assert [f[3] for f in claim_violations('n=2', 'm', IN_ORDER, 1.0, bounds, 2.0)] == ['in order: alpha <= C lo']
    earned = dict(members(**{'lower bounds': ('1.000000000', '2.000000000')})[0][1])
    assert claim_violations('n=2', 'm', IN_ORDER, 1.0, earned, 2.0) == []
    zero = dict(members(**{'alpha decimal': '1.000000000', 'lower bounds': ('1.000000000',)})[0][1])
    assert [f[3] for f in claim_violations('n=2', 'm', IN_ORDER, 1.0, zero, 0.0)] == ['in order: alpha <= C sigma1']
