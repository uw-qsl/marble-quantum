"""A claim the report makes is earned: what it says holds of the results it reports. Two claims, each against what is
derived by hand or found by a wider search:

  counts marked exact   a member whose counts are marked exact at a size (`countsAre`: T, R, qubits and gates are
                        its circuit's there) reports the counts derived by hand.
                        tests/fault_cases/phase-polynomial-counts.mb is (-1)^(i·i) on the diagonal, which is (-1)^i: a
                        Z on the lowest qubit, every phase a multiple of pi, so T = 0, R = 0 and n qubits at every n (as
                        written at n = 3 and n = 40);
  recorded stops        a report with no recorded selection stop
                        holds every member that a wider search finds and none of its members dominates (alpha, T, R,
                        qubits, and efficient: compiler/lib/Select/Selection.cpp's dominates), and its second headline
                        is the least alpha·(T + R) of them. tests/fault_cases/coupling-skipped.mb, searched again
                        with a recipe budget of 100 (math.Budget(attempt_steps=100)), finds two couplings.

What does not hold is listed in tests/ledger/claims_faults.tsv, one row per finding (the claim, the case, what
does not hold), each naming its fault (tests/ledger/faults.tsv), compared as multisets (tools/expected_failures.py):
a finding no row names fails, and a row no finding matches fails, so a fix removes its rows. Each check compiles a
program at most three times, lowering off (a second or two)."""
import json
from pathlib import Path

import pytest

import corpus_compile  # noqa: F401  (first: MARBLE_NATIVE, via native_override)
import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir

import compare_builds_judge as judge
import expected_failures as E
from compare_builds_reports import normal_member
from exact_prices import order

ROOT = Path(__file__).resolve().parent.parent

LEDGER = E.LEDGERS / 'claims_faults.tsv'
FAULTS = E.LEDGERS / 'faults.tsv'
PHASE_POLYNOMIAL = ROOT / 'tests' / 'fault_cases' / 'phase-polynomial-counts.mb'
COUPLING = ROOT / 'tests' / 'fault_cases' / 'coupling-skipped.mb'
COUNTS_EXACT = 'counts marked exact'
EVERY_CANDIDATE = 'every candidate considered'
WIDER_RECIPE = 100  # the recipe budget of the wider search
# n = 3 and 40 as written; n = 2^32, where the phase polynomial's counts are its bound
SIZES = (3, 40, 2 ** 32)


def report(path: Path, targets: dict, budget=None) -> dict:
    core = core_mlir.program(marble.check_file(path))
    return json.loads(compiler.compile(core, {p: [str(v)] for p, v in targets.items()}, {}, False, False, False,
                                       budget)[0])


def claims(member: dict) -> list[str]:
    """The member's claim on its counts at each requested size: "exact", "upper bounds" or "unknown"."""
    return member['countsAre']


def counts_by_hand(n: int) -> dict:
    return {'t': 0, 'r': 0, 'qubits': n}


def exact_counts_findings() -> list[tuple]:
    """(claim, case, what does not hold, detail) for each count marked exact that is not the count by hand."""
    out = []
    for n in SIZES:
        for member in report(PHASE_POLYNOMIAL, {'n': n})['frontier']:
            if claims(member)[0] != 'exact':
                continue
            for count, want in counts_by_hand(n).items():
                got = member[count]['at'][0]
                if got != str(want):
                    out.append((COUNTS_EXACT, f'n={n}', f'{member["realization"]}: {count}', f'{got} marked exact, '
                                                                                            f'{want} by hand'))
    return out


def values(member: dict) -> tuple | None:
    """(alpha, T, R, qubits) at the size as the report writes them, None where one is unknown."""
    out = tuple(member[field]['at'][0] for field in ('alpha', 't', 'r', 'qubits'))
    return None if any(value in (None, '', 'unknown') for value in out) else out


def dominates(a: dict, b: dict) -> bool:
    """Whether a matches or beats b in the published frontier's order (tools/frontier_order.py), read exactly by the
    record judge: alpha, alpha*(T + R) and qubits, efficient where b is."""
    if values(a) is None or values(b) is None:
        return False
    return judge.beats(normal_member(a, 0), normal_member(b, 0)) is True


def every_candidate_findings() -> list[tuple]:
    """(claim, case, what does not hold, detail) for a report that says it considered every candidate."""
    default = report(COUPLING, {})
    if default['selectionNotFinished']:
        return []
    wider = report(COUPLING, {}, math.Budget(attempt_steps=WIDER_RECIPE, decision_steps=WIDER_RECIPE))
    reported = {m['realization'] for m in default['frontier']}
    out = []
    for member in wider['frontier']:
        if member['realization'] in reported or values(member) is None:
            continue
        if not any(dominates(m, member) for m in default['frontier']):
            out.append((EVERY_CANDIDATE, COUPLING.name, f'{member["realization"]}: not reported, dominated by none',
                        f'alpha, T, R, qubits {values(member)}'))
    headline = next(m['alphaCost'] for m in default['frontier'] if m['headline'] in ('least α·(T + R)', 'both'))
    lower = [m['alphaCost'] for m in wider['frontier'] if values(m) is not None and
             order(m['alphaCost']['at'][0], headline['at'][0]) == -1]
    if lower:
        least = min(lower, key=lambda cost: float(cost['decimal'][0]))
        out.append((EVERY_CANDIDATE, COUPLING.name, 'least α·(T + R): a lower one found',
                    f'{least["decimal"][0]} found, the report\'s {headline["decimal"][0]}'))
    return out


CHECKS = {COUNTS_EXACT: exact_counts_findings, EVERY_CANDIDATE: every_candidate_findings}


@pytest.mark.parametrize('claim', sorted(CHECKS))
def test_a_claim_holds_of_the_results_it_reports_or_its_fault_is_listed(claim):
    found = CHECKS[claim]()
    rows = [(row['claim'], row['case'], row['what does not hold']) for row in E.read_rows(LEDGER)
            if row['claim'] == claim]
    unlisted, gone = E.differences(rows, [f[:3] for f in found])
    details = {f[:3]: f[3] for f in found}
    message = E.described([(*u, details[u]) for u in unlisted], gone, LEDGER.name)
    assert not message, message


def test_each_row_names_a_claim_checked_and_a_known_fault():
    faults = {row['fault'] for row in E.read_rows(FAULTS)}
    for row in E.read_rows(LEDGER):
        assert row['claim'] in CHECKS and row['case'] and row['what does not hold'], row
        assert row['fault'] in faults, row


def test_dominance_is_in_every_resource_and_efficient_where_the_other_is():
    def member(alpha, t, r, qubits, efficient=True):
        return {'alpha': {'at': [str(alpha)]}, 't': {'at': [str(t)]}, 'r': {'at': [str(r)]},
                'qubits': {'at': [str(qubits)]}, 'efficient': efficient}
    dense, coupled = member(4, 16, 8, 4), member(4, 8, 14, 7)
    assert not dominates(dense, coupled) and not dominates(coupled, dense)
    assert dominates(member(4, 8, 8, 4), coupled) and not dominates(member(4, 8, 8, 4, False), coupled)
    assert not dominates(member('unknown', 1, 1, 1), coupled)


def test_dominance_is_decided_in_exact_arithmetic():
    """α·(T + R) differences a double loses: 3(2^53 - 5)/2 against 3(2^53 - 6)/2, and 2·10^308 against 4·10^308, both
    past a double's range; an algebraic α is compared, not dropped."""
    def member(alpha, t, r=0, qubits=4):
        return {'alpha': {'at': [str(alpha)]}, 't': {'at': [str(t)]}, 'r': {'at': [str(r)]},
                'qubits': {'at': [str(qubits)]}, 'efficient': True}
    for n in range(2 ** 53 - 12, 2 ** 53 - 1):
        assert not dominates(member('1.5', n + 1), member('1.5', n)) and dominates(member('1.5', n), member('1.5', n + 1))
    good, worse = member(10 ** 308, 2), member(10 ** 308, 4)
    assert not dominates(worse, good) and dominates(good, worse)
    assert dominates(member('sqrt(2)', 3), member('sqrt(3)', 3)) and not dominates(member('sqrt(3)', 3),
                                                                                 member('sqrt(2)', 3))
