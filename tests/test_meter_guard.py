"""The meter is a guard, never a policy: MARBLE tries every recipe, a recipe that runs away stops at its
fixed limit (Budget::attempt_steps) and the report says so. Each property over the corpus's one-parameter programs,
at budgets small enough that recipes stop: prices on the same family domain are
independent of request order; raising every limit changes nothing where nothing stopped; with every recipe stopped
each program still compiles to its circuit (the fallbacks are no recipes), and an answer the stops made
worse is reported; no budget makes an internal error. Then a size's circuit with others asked for, a many-size compile
of two evaluation families against smaller requests on the same domain (twenty sizes in one compile must not spend
the shared work and fall back to the entry loader), and the coupling construction's work on the second-order Carleman matrix,
each sum of an operand's siblings made once."""
from fractions import Fraction
from functools import cache
import json
import re

import numpy as np
import pytest

from selection_coverage import stage_step_limits
import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler, math as M
from marble_quantum import report_certificate
from marble_quantum.report_certificate import certificate_at
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir

ROOT = native_override._ROOT
CORPUS = ROOT / 'tests' / 'programs' / 'corpus'
# one parameter each, no const, every route applying from 4 on (L24's sum of four shifts applies from N = 4)
PROGRAMS = ['L02', 'L04', 'L05', 'L06', 'L09', 'L12', 'L16', 'L23', 'L24', 'L25', 'L29', 'L32', 'W07']
SIZES = [4, 5, 8, 16]
# The budgets a property is tested at, each program's own: the default, and the work it spends there divided by these
# (an eighth stops most of its recipes, a half some), so that every program is tested where its recipes stop, whatever
# its size; no budget is a number of steps fixed for all of them.
SHARES = [None, 2, 8]
# ... and the sweep of the guard itself, down to where the compilation cannot fit: a geometric one, a fourth each.
SWEEP = [1, 4, 16, 64, 256]


def core_of(source: str) -> tuple[str, str]:
    [param] = re.findall(r'^param (\w+)', source, re.M)
    return core_mlir.program(marble.check_source(source)), param


def program(name: str) -> tuple[str, str]:
    return core_of((CORPUS / f'{name}.mb').read_text())


def compiled(core: str, param: str, sizes: list, budget=None, lower=False, consts=None) -> tuple[dict, list, bool]:
    report, files, _, failed = compiler.compile(core, {param: [str(s) for s in sizes]}, consts or {}, False, False,
                                                lower, budget)
    return json.loads(report), files, failed


def numbers_at(member: dict, k: int) -> tuple:
    """A member's α (its decimal, else its expression), T, R and qubits at target k."""
    return (member['alpha']['decimal'][k] if member['alpha']['decimal'] else member['alpha']['expression'],
            member['t']['at'][k], member['r']['at'][k], member['qubits']['at'][k])


def members(report: dict, k: int, *, with_exact_alpha=False) -> dict:
    """Each frontier member's numbers at target k, by its realization's text: a sorted list, since two realizations can
    print alike (L32's diagonal of two spellings of one angle, 2 arccos(√2·√n / (2√n)) and 2 arccos(√(n / 2n)), one
    priced and one stopped under a cut), and a dict by text would keep only the last of them."""
    out: dict = {}
    for m in report['frontier']:
        numbers = numbers_at(m, k)
        if with_exact_alpha:
            numbers = (*numbers, m['alpha']['at'][k])
        out.setdefault(m['realization'], []).append(numbers)
    return {text: sorted(found) for text, found in out.items()}


def unpriced_members_at(report: dict, text: str, k: int) -> int:
    """How many members of that realization text the report keeps without their counts at target k: each count
    `unknown` there, as its countsAre says (a value past a budget at that size)."""
    return sum(m['realization'] == text and m['countsAre'][k] == 'unknown' and
               all(m[cost]['at'][k] == 'unknown' for cost in ('t', 'r', 'qubits')) for m in report['frontier'])


def assert_stops_recorded(report: dict) -> None:
    """No member is listed twice (its realization and its costs' expressions), and a count the report does not give is
    a stop it records: a member's count `unknown` at a size only where selectionNotFinished names a stopped attempt."""
    identities = [(m['realization'], m['alpha']['expression'], m['t']['expression'], m['r']['expression'],
                   m['qubits']['expression'], m['gates']['expression']) for m in report['frontier']]
    assert len(set(identities)) == len(identities), identities
    for m in report['frontier']:
        for cost in ('t', 'r', 'qubits'):
            if 'unknown' in m[cost]['at']:
                assert report['selectionNotFinished'], (m['realization'], cost, m[cost]['at'])


def spent(core: str, param: str, sizes: list) -> int:
    """The steps the program spends at the default budget."""
    return compiled(core, param, sizes)[0]['work']['steps']


def budget_of(core: str, param: str, sizes: list, share) -> M.Budget:
    """The defaults, or the same fraction of observed work in each stage's allowance."""
    return (M.Budget() if share is None
            else M.Budget(**stage_step_limits(max(1, spent(core, param, sizes) // share))))


def test_each_budget_field_has_an_independent_default():
    defaults = M.Budget()
    fields = M.budget_knobs()
    assert set(name for name, *_ in fields) == {
        name for name, value in vars(M.Budget).items() if isinstance(value, property)}
    for name, initial, maximum, unit, outcome in fields:
        assert getattr(defaults, name) == initial and 0 < initial <= maximum and unit and outcome
        for value in (0, initial + 1):
            assigned = M.Budget()
            setattr(assigned, name, value)
            for replaced in (M.Budget(**{name: value}), assigned):
                for other, expected, *_ in fields:
                    assert getattr(replaced, other) == (value if name == other else expected)


def refused_or(core: str, param: str, sizes: list, budget) -> dict | None:
    """The report, or None where the guard refused the compilation (any other error fails the test)."""
    try:
        return compiled(core, param, sizes, budget)[0]
    except compiler.CompilerError as e:
        assert not is_compiler_fault(str(e)) and 'of work (the budget)' in str(e), str(e)
        return None


def display_cut_at(report: dict, k: int) -> bool:
    """Whether the report's pricing warning says a decimal display at its target k was cut short (with the setting)."""
    at = ', '.join(f'{name} = {value}' for name, value in report['targets'][k].items())
    return any(w['code'] == 'pricing' and f"decimal display at {at or 'its one size'} was cut short" in w['message']
               and 'Raise ' in w['message'] for w in report['warnings'])


def shown(member: dict) -> tuple:
    """Everything Compile/Frontier.cpp's shownAlike compares: the realization, its parts, efficient, every cost
    expression, the polylog verdict and, under a model other than t+r, the model's four expressions."""
    model = member.get('model') or {}
    return (member['realization'], tuple(member['parts']), member['efficient'], member['alphaPolylog']['verdict'],
            *(member[cost]['expression'] for cost in ('alpha', 't', 'r', 'qubits', 'gates', 'alphaCost')),
            *((model.get(part) or {}).get('expression') for part in ('cost', 'synthesisT', 'cliffords',
                                                                      'synthesisCliffords')))


def priced(member: dict) -> frozenset:
    """The sizes at which the member has prices (its T is `unknown` exactly where its values are past a budget)."""
    return frozenset(k for k, at in enumerate(member['t']['at']) if at != 'unknown')


def dominated_twins(report: dict) -> list:
    """Each listed member that the report should have left out (Compile/Frontier.cpp's listedInstead): not a
    headline, without prices at some size, and shown alike with another listed member that has prices at every size
    it has and at more, or at the same sizes and comes first. Two whose priced sizes overlap without one holding the
    other's are both listed."""
    frontier = report['frontier']
    out = []
    for i, member in enumerate(frontier):
        if member['headline'] or len(priced(member)) == len(member['t']['at']):
            continue
        for j, other in enumerate(frontier):
            if j != i and shown(other) == shown(member) and priced(member) <= priced(other) and (
                    priced(member) < priced(other) or j < i):
                out.append((i, j, member['realization'][:60], sorted(priced(member)), sorted(priced(other))))
    return out


def assert_listed_once_with_its_headlines(report: dict) -> None:
    """No member listed beside a twin that covers its prices, and each headline on one member: these programs have no
    member excluded at every size, which the report leaves out, so a headline missing would be one that a twin's
    removal took."""
    assert not dominated_twins(report), dominated_twins(report)
    marks = [m['headline'] for m in report['frontier']]
    assert sum(mark in ('least α', 'both') for mark in marks) == 1, marks
    assert sum(mark not in (None, 'least α') for mark in marks) == 1, marks


def ladder(name: str, cost: str):
    """Each report down a ladder of budgets from the work the program spends, a fifth less at each rung."""
    core, param = program(name)
    targets = {param: [str(s) for s in SIZES]}
    steps = json.loads(compiler.compile(core, targets, {}, False, False, False, None, cost=cost)[0])['work']['steps']
    while steps > 1:
        steps = steps * 4 // 5
        try:
            yield json.loads(compiler.compile(core, targets, {}, False, False, False,
                                              M.Budget(**stage_step_limits(steps)), cost=cost)[0])
        except compiler.CompilerError as e:
            assert not is_compiler_fault(str(e)) and 'of work (the budget)' in str(e), str(e)


@pytest.mark.parametrize('cost', ['t+r', 'clifford+t@1e-3'])
@pytest.mark.parametrize('name', PROGRAMS)
def test_no_member_is_listed_twice_at_any_budget(name, cost):
    """Down the ladder, under the default model and under one that counts Cliffords (whose members show their
    Cliffords and the model's cost too): a report lists no member twice, keeps each headline and records every stop.
    Under a cut selection can hold one realization priced in one attempt and stopped in another; L16 was then listed
    twice at every budget from 206 to 472 steps of its 3,828, between the shares the other tests try (an eighth was
    478), and L04 at 163."""
    for report in ladder(name, cost):
        assert_stops_recorded(report)
        assert_listed_once_with_its_headlines(report)


@pytest.mark.parametrize('share', SHARES)
@pytest.mark.parametrize('name', PROGRAMS)
def test_a_size_is_built_on_the_same_family_domain(name, share):
    """Each member kept with the minimum and this size keeps its prices in the larger request. The guard may
    refuse the larger compilation if it exceeds its work budget. The larger request shares one allowance among more
    sizes, so under a cut (nothing is promised beyond validity and a reported cut) it may leave out a
    member that the pair keeps or keep it without its counts at that size, with one stop in `selectionNotFinished`
    for each unpriced member. Every reported count and exact alpha agree. Either request may leave a decimal display
    `unknown` where its pricing warning records the display cut at that size. Two members may print one realization
    text, so each of the pair's members is looked for among all of that text."""
    core, param = program(name)
    budget = budget_of(core, param, SIZES, share)
    many = refused_or(core, param, SIZES, budget)
    if many is None:
        return
    assert_stops_recorded(many)
    for k, size in enumerate(SIZES):
        pair = sorted({min(SIZES), size})
        apart = refused_or(core, param, pair, budget)
        if apart is None:
            continue  # the guard refused the pair at this budget, as it may the larger request: nothing to compare
        assert_stops_recorded(apart)
        pair_index = pair.index(size)
        many_display_cut = display_cut_at(many, k)
        pair_display_cut = display_cut_at(apart, pair_index)
        together = members(many, k, with_exact_alpha=True)
        for text, found in members(apart, pair_index, with_exact_alpha=True).items():
            kept = together.get(text, [])
            unpriced = unpriced_members_at(many, text, k)  # each answers one of the pair's members, once
            for numbers in found:
                if numbers in kept:
                    continue
                if not kept and many['selectionNotFinished']:
                    continue  # a stopped candidate, recorded: left out
                if unpriced > 0 and many['selectionNotFinished']:
                    unpriced -= 1
                    continue  # a stopped candidate, recorded: kept without its counts at this size
                if any(other[1:] == numbers[1:] and (
                    (other[0] == 'unknown' and many_display_cut) or (numbers[0] == 'unknown' and pair_display_cut)
                ) for other in kept):
                    continue  # exact alpha and counts match at the recorded display cut
                assert numbers in kept, (size, text, kept)


def tight_guarantees(member: dict, least: int) -> set[tuple[float, int]]:
    """Read the raw report independently. Each proof for this realization applies throughout its stated domain."""
    tight = member['verdicts']['tight']
    claims = {(float(c), max(least, int(start.get('N', least))))
            for yes, c, start in zip(tight['verdict'], tight['constant'], tight['from'], strict=True) if yes == 'yes'}
    claims.update((float(c['constant']), max(least, int(c['from'].get('N', least))))
                  for row in tight.get('also', []) for c in row)
    return claims


def test_dirichlet_keeps_the_early_guarantee_and_the_tighter_tail():
    core = (ROOT / 'compiler/test/certificate-dirichlet-trace.mlir').read_text()
    prog = marble.check_file(ROOT / 'tests/programs/stress/E/E1.mb')
    # 59/64 of the two-size base compile's work. The singleton proves C=2 from 3 and the joint proves 17/16 from 6.
    budget = M.Budget(**stage_step_limits(201995))
    for sizes in ([1024, 3], [3, 1024], [1024, 3, 2048], [3, 1024, 2048]):
        report, _, _ = compiled(core, 'N', sizes, budget)
        member = next(m for m in report['frontier'] if m['alpha']['at'][sizes.index(3)] == '4')
        claims = {(float(c['constant']), max(3, int(c['from'].get('N', 3))))
                  for c in report_certificate.family_tight_claims(member)}
        assert claims == tight_guarantees(member, 3)
        for constant, start in [(2, 3), (17 / 16, 6)]:
            assert any(c <= constant and n <= start for c, n in claims), (sizes, claims, constant, start)
        for size in (3, 4, 5, 6, 7):
            matrix = np.asarray(marble.evaluate_with_doubles(prog, {'N': size}).matrix, dtype=complex)
            sigma = np.linalg.svd(matrix, compute_uv=False)[0]
            assert all(4 <= c * sigma * (1 + 1e-9) for c, n in claims if size >= n)


@pytest.mark.parametrize('case, least, larger, work', [
    ('certificate-dirichlet-trace', 3, 1024, 201995),
    ('sigma1-rank-one-ritz', 3, 1000, 164764),
])
def test_pair_to_triple_work_budget_regressions(case, least, larger, work):
    core = (ROOT / 'compiler' / 'test' / f'{case}.mlir').read_text()
    budget = M.Budget(**stage_step_limits(work))
    smaller = [[least, larger], [larger, least]]
    bigger = [[least, larger, 2 * larger], [2 * larger, larger, least]]
    # These particular work budgets retain the pair's proof on extension.
    def bounds(sizes):
        report, _, _ = compiled(core, 'N', sizes, budget)
        return {(n, m['realization']): float(m['lo']['decimal'][k]) for k, n in enumerate(sizes)
                for m in report['frontier'] if m['lo']['decimal'][k] != 'unknown'}
    pairs = [bounds(sizes) for sizes in smaller]
    for sizes in bigger:
        joint = bounds(sizes)
        for pair in pairs:
            for key, value in pair.items():
                assert key in joint and joint[key] >= value, (sizes, key, value, joint.get(key))


@pytest.mark.parametrize('case, sizes, work, expected', [
    ('certificate-dirichlet-trace', [1024, 3], 201995, {(2, 3), (17 / 16, 6)}),
    ('certificate-dirichlet-trace', [3, 4, 5, 1024], 112980, {(2, 3), (17 / 16, 6)}),
    ('certificate-dirichlet-trace', [3, 4, 5, 1024], 68473, {(2, 3), (17 / 16, 6)}),
    ('sigma1-dirichlet-laplacian', [1024, 8, 2048, 4096], 137251, {(17 / 16, 8)}),
])
def test_each_earlier_dirichlet_proof_adds_a_guarantee(case, sizes, work, expected):
    core = (ROOT / 'compiler/test' / f'{case}.mlir').read_text()
    report, _, _ = compiled(core, 'N', sizes, M.Budget(**stage_step_limits(work)))
    member = next(m for m in report['frontier'] if m['alpha']['expression'] == '4')
    least = min(sizes)
    assert tight_guarantees(member, least) == expected
    tight = member['verdicts']['tight']
    primary = [(float(c), max(least, int(start.get('N', least))))
               for yes, c, start in zip(tight['verdict'], tight['constant'], tight['from'], strict=True) if yes == 'yes']
    earlier = [(float(p['constant']), max(least, int(p['from'].get('N', least))))
               for row in tight.get('also', []) for p in row]
    for i, (constant, start) in enumerate(earlier):
        assert not any(c <= constant and n <= start for c, n in primary + earlier[:i] + earlier[i+1:])


@cache
def witness_fixture_norm(source, size):
    if size <= 8:
        prog = marble.check_file(ROOT / 'tests' / source)
        matrix = np.asarray(marble.evaluate_with_doubles(prog, {'N': size}).matrix, dtype=complex)
    elif source.endswith('E1.mb'):
        # The Dirichlet sine mode with the largest eigenvalue.
        return 2 + 2 * np.cos(np.pi / (size + 1))
    elif source.endswith('rank_one_minus_identity.mb'):
        matrix = np.outer(np.arange(1, size + 1), np.ones(size)) - np.eye(size)
    else:
        assert source.endswith('first_derivative_with_ends.mb')
        matrix = sum(c * (np.eye(size, k=d) - np.eye(size, k=-d)) for d, c in [(1, 2/3), (2, -1/12)])
    return np.linalg.svd(matrix, compute_uv=False)[0]


def check_cut_certificate(report, uncut, source, *, budget_names=('compilation_steps', 'certificate_steps_per_size', 'attempt_steps',
                                                                   'decision_steps')):
    """Check each claim against the matrix and return the targets with unexplained losses."""
    def numeric(text, absent):
        return absent if text == 'unknown' else float(text)

    missing = set()
    warnings = [w['message'] for w in report['warnings'] if w['code'] == 'certificate']
    sizes = [int(target['N']) for target in report['targets']]
    least = min(sizes)
    rank_one = source.endswith('rank_one_minus_identity.mb')
    reference = {m['realization']: m for m in uncut['frontier']}
    for member in report['frontier']:
        claims = tight_guarantees(member, least)
        # The stencils have bounded norm and their entry loaders have linear α. Both rank-one routes
        # have quadratic α and the norm grows quadratically (‖u 1ᵀ‖ = ‖u‖ √N, subtracting I costs 1).
        is_tight = rank_one or 'entry loader' not in member['realization']
        for k, size in enumerate(sizes):
            sigma = witness_fixture_norm(source, size)
            current = certificate_at(member, k)
            lo = current['lo']
            for lower in [lo['decimal'], *(b['decimal'] for b in lo['also'])]:
                if lower != 'unknown':
                    assert float(lower) <= sigma * (1 + 1e-9)
            alpha = float(member['alpha']['decimal'][k])
            assert sigma <= alpha * (1 + 1e-9)
            assert all(alpha <= c * sigma * (1 + 1e-9) for c, start in claims if size >= start)
            verdicts = current['verdicts']
            assert verdicts['bounded']['verdict'] in ('unknown', 'no' if rank_one else 'yes')
            assert verdicts['tight']['verdict'] in ('unknown', 'yes' if is_tight else 'no')
            if member['realization'] not in reference:
                continue
            original = reference[member['realization']]
            old = certificate_at(original, k)
            weaker = (numeric(lo['decimal'], 0) < numeric(old['lo']['decimal'], 0)
                      or numeric(current['hi']['decimal'], np.inf) > numeric(old['hi']['decimal'], np.inf)
                      or any(verdicts[key]['verdict'] == 'unknown' and old['verdicts'][key]['verdict'] != 'unknown'
                             for key in ('tight', 'bounded'))
                      or any(not any(c <= constant and n <= start for c, n in claims)
                             for constant, start in tight_guarantees(original, least)))
            rows = member['verdicts'].get('stoppedBy')
            resources = rows[k] if rows else []
            assert len(resources) == len(set(resources))
            for resource in resources:
                matching = [w for w in warnings if w.startswith(f'The σ₁ certificate at N = {size} was cut short.')
                            and re.search(rf'Raise {resource}\b', w)]
                assert len(matching) == 1 and 'rais' in matching[0].lower(), (size, resource, matching)
            if weaker and not set(resources).intersection(budget_names):
                missing.add(size)
    return missing


def least_certificate_steps_proving_a_size_alone(core: str, size: int, limits: dict) -> int:
    """The least certificate_steps_per_size at which `size`, compiled ALONE, has the lower bound it has uncut, found by
    bisection on the build under test (no count of the test is measured on one build; what an allowance shows every
    larger one shows: tests/test_certificate_cut_independence.py). The sizes asked beside it play no part in the
    search, so that a test of what they cost it does not assert its own premise."""
    uncut, _, _ = compiled(core, 'N', [size])

    def proved(steps):
        limited, _, _ = compiled(core, 'N', [size], M.Budget(**(limits | dict(certificate_steps_per_size=steps))))
        return all(before['lo']['decimal'] == after['lo']['decimal']
                   for before, after in zip(limited['frontier'], uncut['frontier'], strict=True))
    cut, proves = 0, M.Budget().certificate_steps_per_size
    assert proved(proves)
    while proves - cut > 1:
        middle = cut + (proves - cut) // 2
        cut, proves = (cut, middle) if proved(middle) else (middle, proves)
    return proves


# The Dirichlet case's certificate limit (None: found at test time) is the least at which the least size, compiled
# alone, has its own bound (2 + √2 at N = 3): it cuts N = 1024's witness search before its best Ritz bound is found.
# At that limit no size's bound need be lowered: a bound's digits are made by the certificate that completes
# (BoundValues::noteBound), so the least limit that shows the least size's bound may show every size's. At half of it
# a bound is lowered or not shown, and each such size names the certificate's limit.
@pytest.mark.parametrize('case, source, sizes, limits', [
    ('certificate-dirichlet-trace', 'programs/stress/E/E1.mb', sizes,
     stage_step_limits(201995) | dict(certificate_steps_per_size=None))
    for sizes in ([1024, 3], [1024, 2048, 4096, 8192, 3])
] + [
    ('sigma1-rank-one-ritz', 'integration_cases/rank_one_minus_identity.mb', sizes, stage_step_limits(91208))
    for sizes in ([3, 1000], [1000, 3])
])
def test_certificates_remain_valid_when_more_sizes_or_another_order_cost_a_proof(case, source, sizes, limits):
    core = (ROOT / 'compiler/test' / f'{case}.mlir').read_text()
    found = limits.get('certificate_steps_per_size', 0) is None
    if found:
        limits = limits | dict(
            certificate_steps_per_size=least_certificate_steps_proving_a_size_alone(core, min(sizes), limits))
    limited, _, _ = compiled(core, 'N', sizes, M.Budget(**limits))
    uncut, _, _ = compiled(core, 'N', sizes)
    assert not check_cut_certificate(limited, uncut, source)
    if found:
        # A certificate limit that cuts a larger size's witness: the least size keeps the proof it has alone at that
        # limit, whatever sizes are asked beside it and even when listed last, and each size whose bound the cut
        # lowered names the certificate's limit.
        least = sizes.index(min(sizes))
        for before, after in zip(limited['frontier'], uncut['frontier'], strict=True):
            assert before['lo']['decimal'][least] == after['lo']['decimal'][least] == '3.414213562'
            for k in range(len(sizes)):
                assert witness_fixture_norm(source, sizes[k]) - float(after['lo']['decimal'][k]) < 1e-8
        halved, _, _ = compiled(core, 'N', sizes, M.Budget(**(limits | dict(
            certificate_steps_per_size=limits['certificate_steps_per_size'] // 2))))
        assert not check_cut_certificate(halved, uncut, source)
        lowered = 0
        for before, after in zip(halved['frontier'], uncut['frontier'], strict=True):
            for k in range(len(sizes)):
                now = before['lo']['decimal'][k]
                if now == 'unknown' or float(now) < float(after['lo']['decimal'][k]):
                    lowered += 1
                    assert 'certificate_steps_per_size' in before['verdicts']['stoppedBy'][k]
                    assert now == 'unknown' or 2 <= float(now) <= witness_fixture_norm(source, sizes[k])
        assert lowered, [m['lo']['decimal'] for m in halved['frontier']]


def test_a_repeated_size_has_one_warning_for_each_certificate_budget():
    core = (ROOT / 'compiler/test/sigma1-derivative-with-ends.mlir').read_text()
    report, _, _ = compiled(core, 'N', [8, 8], M.Budget(attempt_steps=0, decision_steps=0))
    assert report['targets'] == [{'N': '8'}]
    for member in report['frontier']:
        assert member['verdicts'].get('stoppedBy') == [['decision_steps']]
    warnings = [w['message'] for w in report['warnings'] if w['code'] == 'certificate']
    assert len(warnings) == 1 and 'N = 8' in warnings[0] and 'Raise decision_steps' in warnings[0]


def least_steps_with_a_bound(core: str, resource: str) -> int:
    """The least value of `resource` (a certificate's budget) at which the fixture's members have their lower bound at
    N = 8, found by bisection on the build under test from 0 (no count of the test is measured on one build)."""
    def bounded(steps):
        report, _, _ = compiled(core, 'N', [8], M.Budget(**{resource: steps}))
        return all(m['lo']['decimal'] != ['unknown'] for m in report['frontier'])
    if bounded(0):
        return 0
    cut, bound = 0, getattr(M.Budget(), resource)
    assert bounded(bound)
    while bound - cut > 1:
        middle = cut + (bound - cut) // 2
        cut, bound = (cut, middle) if bounded(middle) else (middle, bound)
    return bound


# certificate_steps_per_size: one step below the least that bounds every member; decision_steps: the least that bounds
# every member, where the witness search is still cut (the trace bound decides a polynomial's sign over the sizes, a
# decision that keeps what it writes, so its own limit may need a step or more). Both found at test time.
@pytest.mark.parametrize('resource', ['certificate_steps_per_size', 'decision_steps'])
def test_raising_the_reported_certificate_budget_restores_the_bound(resource):
    core = (ROOT / 'compiler/test/sigma1-derivative-with-ends.mlir').read_text()
    limit = least_steps_with_a_bound(core, resource) - (resource == 'certificate_steps_per_size')
    raised, _, _ = compiled(core, 'N', [8], M.Budget())
    limited, _, _ = compiled(core, 'N', [8], M.Budget(**{resource: limit}))
    assert limited['frontier'] and raised['frontier']
    restored = '1.278386405'
    assert all(m['lo']['decimal'] == [restored] for m in raised['frontier'])
    if resource == 'certificate_steps_per_size':
        # One step below the first allowance that bounds every member, at least one still has no lower bound.
        assert any(member['lo']['decimal'] == ['unknown'] for member in limited['frontier'])
    else:
        # The decision cut ends the witness search. The bounds established in the certificate allowance stand.
        assert all(member['verdicts'].get('stoppedBy') == [['decision_steps']] for member in limited['frontier'])
        upper_bounds = {tuple(member['hi']['decimal']) for member in raised['frontier']}
        assert upper_bounds == {tuple(member['hi']['decimal']) for member in limited['frontier']}
        for member in limited['frontier']:
            [lower] = member['lo']['decimal']
            assert lower != 'unknown'
            assert 0 < Fraction(lower) < Fraction(restored)
    assert not check_cut_certificate(limited, raised, 'integration_cases/first_derivative_with_ends.mb',
                                     budget_names=(resource,))


# The four work-budget scans from the shared-answer regression, including the rank-one Ritz bound and
# the Laplacian at a size below two of its trace thresholds. Compare requests on the same domain.
@pytest.mark.parametrize('case, source, least, larger', [
    ('sigma1-dirichlet-laplacian', 'programs/stress/E/E1.mb', 8, 1024),
    ('sigma1-derivative-with-ends', 'integration_cases/first_derivative_with_ends.mb', 8, 1024),
    ('sigma1-rank-one-ritz', 'integration_cases/rank_one_minus_identity.mb', 3, 1000),
    ('certificate-dirichlet-trace', 'programs/stress/E/E1.mb', 3, 1024),
])
def test_shared_witness_work_budget_regressions(case, source, least, larger):
    core = (ROOT / 'compiler' / 'test' / f'{case}.mlir').read_text()
    norm = witness_fixture_norm(source, least)
    requests = [(least,), (larger, least), (least, larger)]
    uncut = {order: compiled(core, 'N', order)[0] for order in requests}
    full = uncut[larger, least]['work']['steps']
    compared_under_cut = False
    lost_claims = []
    missing_cuts = []
    for step in [*range(1, 65), None]:
        budget = M.Budget(**stage_step_limits(max(1, full * step // 64))) if step else M.Budget()
        reports = {order: refused_or(core, 'N', order, budget) for order in requests}
        for order, report in reports.items():
            if report is not None:
                missing = check_cut_certificate(report, uncut[order], source)
                if missing:
                    missing_cuts.append((budget.compilation_steps, order, sorted(missing)))
        alone = reports[least,]
        for order in requests[1:]:
            many = reports[order]
            if alone is None or many is None:
                continue  # the whole compilation can exceed its guard
            k = order.index(least)
            by_name = {m['realization']: m for m in many['frontier']}
            for member in alone['frontier']:
                other = by_name[member['realization']]
                before, after = certificate_at(member, 0), certificate_at(other, k)
                if step is None:
                    assert members(alone, 0)[member['realization']] == members(many, k)[member['realization']]
                    assert before['lo']['decimal'] == after['lo']['decimal']
                    assert tight_guarantees(member, least) == tight_guarantees(other, least)
                    assert before['verdicts']['bounded'] == after['verdicts']['bounded']
                    assert before['verdicts']['tight']['verdict'] == after['verdicts']['tight']['verdict']
                lower = [c['lo']['decimal'] for c in (before, after)]
                if lower[0] != 'unknown':
                    assert lower[1] != 'unknown' and float(lower[1]) >= float(lower[0]), (step, order, lower)
                if lower[1] != 'unknown':
                    assert float(lower[1]) <= norm * (1 + 1e-9), (step, order, after)
                assert float(other['alpha']['decimal'][k]) >= norm * (1 - 1e-9)
                for name in ('tight', 'bounded'):
                    old, new = before['verdicts'][name], after['verdicts'][name]
                    if old['verdict'] in ('yes', 'no'):
                        assert new['verdict'] == old['verdict'], (step, order, name)
                    if name == 'tight' and old['verdict'] == 'yes':
                        gained = tight_guarantees(other, least)
                        for constant, start in tight_guarantees(member, least):
                            if not any(c <= constant and n <= start for c, n in gained):
                                lost_claims.append((step, budget.compilation_steps, order, member['realization'],
                                                    (constant, start), gained))
                compared_under_cut |= any(w['code'] == 'certificate' for w in many['warnings'])
    assert compared_under_cut
    assert not lost_claims, lost_claims
    assert not missing_cuts, missing_cuts


@pytest.mark.parametrize('name', PROGRAMS)
def test_the_order_of_the_sizes_changes_nothing(name):
    core, param = program(name)
    budget = budget_of(core, param, [4, 8, 16], 2)
    ordered = refused_or(core, param, [4, 8, 16], budget)
    shuffled = refused_or(core, param, [16, 4, 8], budget)
    assert (ordered is None) == (shuffled is None)
    if ordered is None:
        return
    def by_size(report):  # each target's members, by its size
        return {t[param]: members(report, k) for k, t in enumerate(report['targets'])}

    assert by_size(ordered) == by_size(shuffled)


@pytest.mark.parametrize("name", ["L29", "L16", "L24"])
def test_cut_certificate_and_price_work_are_independent_of_request_order(name):
    core, param = program(name)
    orders = ([4, 8, 16], [16, 4, 8])
    full = spent(core, param, orders[0])
    budgets = [M.Budget(certificate_steps_per_size=0), M.Budget(certificate_steps_per_size=1)]
    budgets.extend(M.Budget(**stage_step_limits(max(1, full * 10 // tenth))) for tenth in range(11, 81))

    def view(report):
        return report["work"]["steps"], {
            target[param]: (
                members(report, slot, with_exact_alpha=True),
                sorted(json.dumps(certificate_at(m, slot), sort_keys=True) for m in report["frontier"]),
            )
            for slot, target in enumerate(report["targets"])
        }

    comparisons_with_a_cut = 0
    for budget in budgets:
        ordered, shuffled = [refused_or(core, param, order, budget) for order in orders]
        assert (ordered is None) == (shuffled is None)
        if ordered is None:
            continue
        comparisons_with_a_cut += any(warning["code"] == "certificate" for warning in ordered["warnings"])
        assert view(ordered) == view(shuffled), (name, budget.compilation_steps, budget.certificate_steps_per_size)
    assert comparisons_with_a_cut


def fixed_stops(report: dict) -> list:
    """The attempts that stopped where no setting raises the limit (its advice names none to raise: L25's dense core
    at its scope restriction), which no limit raised changes."""
    return [entry for entry in report['selectionNotFinished'] if '--budget ' not in entry['advice']]


@pytest.mark.parametrize('name', PROGRAMS)
def test_raising_every_limit_changes_nothing_where_nothing_stopped(name):
    """At the default budget nothing stops at a limit a setting raises (each program fits it at 4 and 8); raising
    every limit then changes nothing: the same members, headlines and fixed stops."""
    core, param = program(name)
    default, _, _ = compiled(core, param, [4, 8])
    assert default['selectionNotFinished'] == fixed_stops(default), default['selectionNotFinished']
    raised, _, _ = compiled(core, param, [4, 8], M.Budget(**stage_step_limits(10 ** 10)))
    assert raised['selectionNotFinished'] == fixed_stops(default)
    for k in (0, 1):
        assert members(raised, k) == members(default, k)
    assert [m.get('headline') for m in raised['frontier']] == [m.get('headline') for m in default['frontier']]


@pytest.mark.parametrize('name', PROGRAMS)
def test_with_every_recipe_stopped_a_program_still_compiles(name):
    """recipe = 0: every construction of the catalogue stops, the fallbacks build each piece (they are no recipes), and
    a circuit is written; an answer worse than the default's comes with a selection warning."""
    core, param = program(name)
    stopped, files, failed = compiled(core, param, [4], M.Budget(attempt_steps=0, decision_steps=0), lower=True)
    assert not failed
    assert f'{param}=4.qasm' in [n for n, _ in files]
    default, _, _ = compiled(core, param, [4])
    least = lambda r: min(float(m['alpha']['decimal'][0]) for m in r['frontier'])
    if least(stopped) > least(default):
        # the stop that made it worse is recorded: a candidate's (with the selection warning), or an exploration
        # rule's, whose alternative never reached selection (explorationNotFinished, with the setting to raise)
        assert stopped['selectionNotFinished'] or stopped.get('explorationNotFinished'), stopped['warnings']
        if not stopped.get('explorationNotFinished'):
            assert any(w['code'] == 'selection' for w in stopped['warnings'])
        assert all(entry['advice'].count('--budget ') == 1 or 'no setting' in entry['advice']
                   for entry in stopped['selectionNotFinished'] + stopped.get('explorationNotFinished', []))


@pytest.mark.parametrize('share', SWEEP)
@pytest.mark.parametrize('name', PROGRAMS)
def test_no_budget_makes_an_internal_error(name, share):
    """A compilation at any budget compiles or refuses: a value priced from a part past its budget must never reach
    the report (L05 at a work of 700, about a fourth of what it spends, must not give an internal price mismatch
    from the Valuer's memo)."""
    core, param = program(name)
    try:
        compiled(core, param, [4, 8], budget_of(core, param, [4, 8], share))
    except compiler.CompilerError as e:
        assert not is_compiler_fault(str(e)), str(e)


@pytest.mark.parametrize('share', SWEEP)
@pytest.mark.parametrize('name', PROGRAMS)
def test_the_guards_bound_the_whole_compilation(name, share):
    """`work` bounds a compilation (each of a size's scopes must not have the whole guard, or a size's
    comparisons could spend it again and again): its own work, and for each size its prices and comparisons together,
    the σ₁ certificate's share and its circuit, each at most `work`."""
    core, param = program(name)
    sizes = [4, 8]
    budget = budget_of(core, param, sizes, share)
    try:
        report, _, _ = compiled(core, param, sizes, budget, lower=True)
    except compiler.CompilerError as e:
        assert not is_compiler_fault(str(e)), str(e)
        return
    assert report['work']['steps'] <= budget.compilation_steps * (1 + 3 * len(sizes))


def test_every_stop_is_reported_in_its_phase():
    """With every recipe stopped (recipe = 0) the certificate and selection each warn about the stops in their own phase."""
    core, param = program('L23')
    report, _, _ = compiled(core, param, [4, 8], M.Budget(attempt_steps=0, decision_steps=0), lower=True)
    certificate = [w['message'] for w in report['warnings'] if w['code'] == 'certificate']
    assert certificate and all('σ₁ certificate at' in m for m in certificate)
    selection = [w['message'] for w in report['warnings'] if w['code'] == 'selection']
    assert report['selectionNotFinished'] and selection
    assert not any('certificate' in m for m in selection)


@pytest.mark.parametrize('name', ['L02', 'L05', 'L09', 'L16', 'L23', 'L32'])
def test_a_sizes_circuit_does_not_depend_on_the_others(name):
    core, param = program(name)
    _, alone, _ = compiled(core, param, [4], lower=True)
    _, together, _ = compiled(core, param, [4, 8], lower=True)
    qasm = lambda files: dict(files)[f'{param}=4.qasm']
    assert qasm(alone) == qasm(together)


@pytest.mark.parametrize('file, param, consts, sizes', [
    ('queue_mm1', 'b', {'lam': '1', 'mu': '3/2'}, [*range(1, 13), 16, 20, 24, 32, 48, 64, 80, 100]),
    ('tfim_ring', 'n', {'J': '1', 'h': '1'}, [*range(3, 13), 16, 20, 24, 32, 48, 64, 80, 100]),
])
def test_an_evaluation_family_at_many_sizes_agrees_with_its_smaller_requests(file, param, consts, sizes):
    core, _ = core_of((ROOT / 'eval' / 'programs' / f'{file}.mb').read_text())
    many, _, _ = compiled(core, param, sizes, consts=consts)
    for k, size in enumerate(sizes):
        pair = sorted({min(sizes), size})
        apart, _, _ = compiled(core, param, pair, consts=consts)
        together = members(many, k)
        for text, found in members(apart, pair.index(size)).items():
            for numbers in found:
                assert numbers in together.get(text, []), (size, text)


# The second-order Carleman matrix of D2Q9: its coupling construction makes each partial sum once, the coupling's lemma once a
# plan, and an operand whose couplings cannot be the least α is passed over before its siblings' sum is built. The
# headlines as the evaluation records them (eval/results/R05.json), in fewer steps than `before`.
@pytest.mark.parametrize('omega, headlines, before', [
    ('1', {'least α': ('12.13945409', '3412', '116'), 'least α·(T + R)': ('14.25000000', '2146', '142')}, 8_157_328),
    ('3/2', {'least α': ('18.20100325', '21572', '462'), 'least α·(T + R)': ('25.56250000', '2146', '150')},
     5_648_209),
])
def test_the_coupling_move_makes_each_sum_once(omega, headlines, before):
    source = (ROOT / 'eval' / 'programs' / 'lbm_carleman_second_order_d2q9.mb').read_text()
    core = core_mlir.program(marble.check_source(source))
    report = json.loads(compiler.compile(core, {}, {'omega': omega}, False, False, False)[0])
    found = {}
    for m in report['frontier']:
        for mark in (['least α', 'least α·(T + R)'] if m.get('headline') == 'both' else [m.get('headline')]):
            found[mark] = (m['alpha']['decimal'][0], m['t']['at'][0], m['r']['at'][0])
    assert {mark: found.get(mark) for mark in headlines} == headlines
    assert report['work']['steps'] < before, report['work']['steps']


# The σ₁ witness's push reaches components of constant extent. The second-order Carleman matrix's are Range 10 and
# Q = Range 9: 90 tuples, past kSmallExtent, so the witness does not enter a push at its root (it would read 90 × 90
# entries a vector); its sub-classes on Q alone (9 tuples) are pushed. The steps stay within 8% of the figures recorded
# for this program (Release, with the comprehension rules: 2,740,992 at ω = 1, 4,175,491 at ω = 3/2; a build with assertions
# charges its checks too, 5% more), and the bound is 16.26 at ω = 3/2 (σ₁ is 18.2010, the program's α).
@pytest.mark.parametrize('omega, before, lo', [('1', 2_740_992, '12.13945409'), ('3/2', 4_175_491, '16.25583236')])
def test_the_witness_push_through_small_components_costs_bounded_work(omega, before, lo):
    source = (ROOT / 'eval' / 'programs' / 'lbm_carleman_second_order_d2q9.mb').read_text()
    core = core_mlir.program(marble.check_source(source))
    report = json.loads(compiler.compile(core, {}, {'omega': omega}, False, False, False)[0])
    assert report['frontier'][0]['lo']['decimal'][0] == lo
    assert report['work']['steps'] <= before * 108 // 100, report['work']['steps']


# The second-order Carleman matrix on its lattice at n = 16, where each partial sum past Budget::candidates_per_class is thinned by
# the headline rule (best). The rule orders two keys by their enclosures, α's times the cost rounded outward, and a
# product is made only where those overlap, once a member: the same headlines in fewer steps (Release; a build with
# assertions charges its checks too, under 1% more).
def test_the_headline_rule_orders_costs_by_their_enclosures():
    source = (ROOT / 'eval' / 'programs' / 'lbm_carleman_second_order_d2q9_lattice.mb').read_text()
    core = core_mlir.program(marble.check_source(source))
    report = json.loads(compiler.compile(core, {'n': ['16']}, {'omega': '1'}, False, False, False)[0])
    found = {}
    for m in report['frontier']:
        for mark in (['least α', 'least α·(T + R)'] if m.get('headline') == 'both' else [m.get('headline')]):
            found[mark] = (m['alpha']['decimal'][0], m['t']['at'][0], m['r']['at'][0])
    assert found['least α'] == ('12.13945409', '3412', '116')
    assert found['least α·(T + R)'] == ('14.25000000', '2146', '142')
    assert report['work']['steps'] <= 2_400_000, report['work']['steps']
