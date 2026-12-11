"""The anchored family's complicated terms grow polylogarithmically in the matrix's dimension: each lattice family of
tools/growth_families.py (lattice_families(): a weight that varies with the index, qubit positions at a stride, a sign
inside a factor, on an L x L torus) is compiled at L = 2, 4, 8, 16, 32, each member alone, lowering off, and at every
member:

  efficient  every headline efficient (MARBLE's verdict: polylog in the dimension 2^(lanes L^2)) and no per-value
             loader in it;
  known      the cost headline's T, R and qubits known (a number at the size);
  order      the cost headline's T, R and qubits grow in L with an order (tools/growth_targets.order, the slope of
             log(count) on log(L) over the members' upper half) of at most ORDER: polynomial in the qubits, at most
             (L^2)^1.25. No route is polylog in L itself (the words' unary iteration and the diagonalization's SELECT
             visit L^2 values); a per-value loader's 2^(L^2) fails at once.

What fails is listed in tests/ledger/complication_growth.tsv (family, measure, finding, fault), compared as
multisets (tools/expected_failures.py): a fix removes its rows. tools/growth.py run --only lattice_... measures the
same families with lowering, the circuits' counts too. About 45 compiles: a minute."""
import json

import pytest

import frontier_soundness as F  # first: MARBLE_NATIVE, via native_override
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

import expected_failures as E
import growth_families
import growth_targets
from work_measure import work

LEDGER = E.LEDGERS / 'complication_growth.tsv'
FAULTS = E.LEDGERS / 'faults.tsv'
ORDER = 2.5
LOADER = 'loader⟨'
FALLS_BACK = 'a headline not efficient or a loader'
UNKNOWN = "the cost headline's counts unknown"
GROWS = 'order above 2.5'
MEASURES = ('t', 'r', 'qubits')
COST = 'least α·(T + R)'  # the cost headline's mark (or 'both', where one member is both headlines)
FAMILIES = growth_families.lattice_families()


def headlines(source: str, size: int) -> list[dict]:
    report, _, _, _ = compiler.compile(core_mlir.program(F.marble.check_source(source)), {'L': [str(size)]}, {},
                                       False, False, False)
    return [m for m in json.loads(report)['frontier'] if m.get('headline')]


def observed(name: str) -> list[tuple]:
    counts = {m: [] for m in MEASURES}
    out = []
    for size, source in FAMILIES[name]['members']:
        heads = headlines(source, size)
        assert heads, (name, size)
        if not all(h['efficient'] and LOADER not in h['realization'] for h in heads):
            out.append((name, '-', FALLS_BACK))
        cost = next(h for h in heads if h['headline'] in ('both', COST))
        for m in MEASURES:
            if cost[m]['at'][0] == 'unknown':
                out.append((name, m, UNKNOWN))
            else:
                counts[m].append((size, float(cost[m]['at'][0])))
    for m in MEASURES:
        order = growth_targets.order([(x, max(c, 1.0)) for x, c in counts[m]])
        if order is not None and order > ORDER:
            out.append((name, m, GROWS))
    return sorted(set(out))


@pytest.mark.parametrize('name', sorted(FAMILIES))
def test_a_complicated_term_has_an_efficient_headline_that_grows_polynomially_in_the_qubits(name):
    listed = [(row['family'], row['measure'], row['finding']) for row in E.read_rows(LEDGER) if row['family'] == name]
    message = E.described(*E.differences(listed, observed(name)), LEDGER.name)
    assert not message, f'{name}:\n{message}'


def test_each_ledger_row_names_a_family_a_finding_and_a_known_fault():
    faults = {row['fault'] for row in E.read_rows(FAULTS)}
    for row in E.read_rows(LEDGER):
        assert row['family'] in FAMILIES and row['finding'] in (FALLS_BACK, UNKNOWN, GROWS), row
        assert row['fault'] in faults, row


# The pricing's work (AnchoredWeight.cpp's eventuallyPeriodic): a program, an 87-byte source at L = 2 (four
# index tuples), whose literal period m past the extent changes neither the matrix nor alpha (8)
PERIOD = 'param L >= 2\nuse pauli(Qubits L)\nsum x,y : Range L. (1 + ((x + y) mod {m})) * gamma0(x)\n'
STEPS_SLACK = 4  # the literal's own bits in the analyses of alpha's formula, which reads x + y mod m


def report_and_alpha(source: str, size: int) -> tuple[dict, str]:
    report, _, _, _ = compiler.compile(core_mlir.program(F.marble.check_source(source)), {'L': [str(size)]}, {}, False,
                                       False, False)
    report = json.loads(report)
    heads = [h for h in report['frontier'] if h.get('headline')]
    assert all('Pauli words' in h['realization'] for h in heads), [h['realization'] for h in heads]
    return report, heads[0]['alpha']['decimal'][0]


def steps_and_alpha(source: str, size: int) -> tuple[int, str]:
    """The meter's steps: the equalities below are in steps (an exact count across literals, an absolute slack)."""
    report, alpha = report_and_alpha(source, size)
    return report['work']['steps'], alpha


def test_the_pricing_work_does_not_grow_with_a_literal_period_past_the_extent():
    """A total is one formula of nested sums over min(T + p, E) classes an index, built once: at L = 2 the periods 12,
    20, 28 and 36 (one 2-adic class: the analyses of x + y mod m read its bits), and 12, 24, 48, 96, compile within
    STEPS_SLACK of one another. Before, the representatives numbered m^2 and each sum was appended a term at a time:
    5,714, 16,461, 58,553 steps at 12, 24, 48."""
    same = {m: steps_and_alpha(PERIOD.format(m=m), 2) for m in (12, 20, 28, 36)}
    alike = [s for s, _ in same.values()]
    assert max(alike) - min(alike) <= STEPS_SLACK and {a for _, a in same.values()} == {'8.000000000'}, same
    doubled = {m: steps_and_alpha(PERIOD.format(m=m), 2) for m in (12, 24, 48, 96)}
    counts = [s for s, _ in doubled.values()]
    assert max(counts) - min(counts) <= STEPS_SLACK and {a for _, a in doubled.values()} == {'8.000000000'}, doubled


def test_the_pricing_work_of_a_fixed_formula_does_not_grow_with_the_size():
    """Past L = T + p the classes stop growing: m = 12 at L = 16, 32, 64 compiles in steps within 1% of one another
    (8,347, 8,351, 8,357), while the index values grow from 256 to 4,096."""
    counts = [work(report_and_alpha(PERIOD.format(m=12), size)[0]) for size in (16, 32, 64)]
    assert max(counts) <= 1.01 * min(counts), counts
