"""Selection coverage oracles: a missing alternative, and every written circuit against its denotation."""
import json
from fractions import Fraction

import numpy as np

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from frontier_order import Point, covers
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir

# The report prints alpha to ten significant digits. The numeric values in these fixtures are below one hundred.
TOLERANCE = 1e-8


def stage_step_limits(steps):
    """Explicit limits for compilation and independently bounded searches."""
    return dict(compilation_steps=steps, certificate_steps_per_size=steps,
                attempt_steps=steps // 2, decision_steps=steps // 2)


def budget(limits):
    result = math.Budget()
    for name, value in limits.items():
        setattr(result, name, value)
    return result


def selection_report(text):
    return json.loads(text)


def compiled(source, limits=None):
    text, _, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_source(source)), {}, {},
                                                     False, False, False, budget(limits or {}))
    assert not failed, diagnostics
    return selection_report(text)


def exact_order(left, right):
    """Only proved comparisons: rationals (as text or Fractions), identical exact expressions, or multiples (α, k) of
    one identical expression α."""
    if left == right:
        return 0
    if isinstance(left, tuple) and isinstance(right, tuple):
        return (left[1] > right[1]) - (left[1] < right[1]) if left[0] == right[0] else None
    try:
        a, b = Fraction(left), Fraction(right)
    except (TypeError, ValueError):
        return None  # no approximate equality or order supplies a dominance proof
    return (a > b) - (a < b)


def ordered(member):
    """A member as the published frontier's order reads it (tools/frontier_order.py): its efficiency, α, α·(T + R)
    and qubits; None for an unknown value."""
    def count(field):
        value = member[field]['at'][0]
        return None if value == 'unknown' else int(value)
    alpha, t, r = member['alpha']['at'][0], count('t'), count('r')
    alpha = None if alpha == 'unknown' else alpha
    try:
        cost = None if alpha is None or t is None or r is None else Fraction(alpha) * (t + r)
    except ValueError:
        cost = (alpha, t + r)  # α·(T + R), ordered against another only at the same α
    return Point(efficient=member['efficient'], alpha=alpha, alpha_cost=cost, qubits=count('qubits'))


def dominates(left, right):
    """Whether left matches or beats right in the published frontier's order, by proved comparisons only. An unknown
    value proves nothing: a member with one is neither covered nor covering."""
    a, b = ordered(left), ordered(right)
    if None in (a.alpha, a.alpha_cost, a.qubits, b.alpha, b.alpha_cost, b.qubits):
        return False
    if covers(a, b, exact_order) is not True:
        return False
    # the selector's first tie rung: of results equal in every judged cost, exact counts come before upper bounds, so a
    # tie that claims less does not stand for one whose counts are exact (the per-value loader, offered beside every
    # construction, ties a table's costs with bounded counts)
    exact = {'exact', 'written'}
    tied = covers(b, a, exact_order) is True
    return not (tied and right['countsAre'][0] in exact and left['countsAre'][0] not in exact)


def missing_candidates(report, alternatives):
    # `ordered` reads α·(T + R), the default cost model's α·cost: both reports must be priced under it (they name no
    # other model)
    assert 'costModel' not in report and 'costModel' not in alternatives, 'priced under another cost model'
    return [member['realization'] for member in alternatives['frontier']
            if 'unknown' not in [member[field]['at'][0] for field in ('alpha', 't', 'r', 'qubits')]
            and not any(dominates(other, member) for other in report['frontier'])]


def checked_circuits(source, want, limits=None, *, consts=None):
    """Every written circuit, every column, including padding; each reported alpha and bound against sigma1."""
    core = core_mlir.program(marble.check_source(source))
    rows = 1 << (want.shape[0] - 1).bit_length()
    columns = 1 << (want.shape[1] - 1).bit_length()
    padded = np.zeros((rows, columns), dtype=complex)
    padded[:want.shape[0], :want.shape[1]] = want
    text, runs, diagnostics = compiler.simulate_columns(core, {}, consts or {}, list(range(columns)),
                                                        budget=budget(limits or {}), frontier='⟨')
    report = selection_report(text)
    norm = np.linalg.svd(want, compute_uv=False)[0]
    for member in report['frontier']:
        alpha = member['alpha']['decimal'][0]
        if alpha != 'unknown':
            assert float(alpha) + TOLERANCE >= norm, (member['realization'], alpha, norm)
        lower = member['lo']['decimal'][0]
        if lower != 'unknown':
            assert float(lower) <= norm + TOLERANCE, (member['realization'], lower, norm)
    assert len(report['circuits']) == len(runs), diagnostics
    written = 0
    for circuit, run in zip(report['circuits'], runs):
        if circuit.get('refusal'):
            continue
        assert not run[3], (circuit['headline'], run[3])
        headline = circuit['headline']
        member = (report['frontier'][int(headline.split()[1])] if headline.startswith('frontier ')
                  else next(m for m in report['frontier'] if m.get('headline') == headline))
        alpha = float(member['alpha']['decimal'][0])
        got = np.zeros_like(padded)
        assert len(run[2]) == columns
        for column, entries in enumerate(run[2]):
            for row, amplitude in entries:
                if row < rows:
                    got[row, column] = alpha * amplitude
                else:
                    assert abs(alpha * amplitude) < TOLERANCE
        assert np.max(np.abs(got - padded)) < TOLERANCE, member['realization']
        written += 1
    assert written, diagnostics
    return report
