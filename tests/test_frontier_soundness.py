"""Every result of every program checked (tests/frontier_soundness.py): for every member of the frontier at a
program's smallest sizes, alpha at least sigma1, the lower bound at most sigma1, every written circuit the matrix, a
headline's circuit written, no internal error and no simulation stopped by a wrong circuit; and every result not
checked said so, with why.

Two ledgers, each strict both ways and compared as multisets (tools/expected_failures.py: one row per observation):
tests/ledger/frontier_faults.tsv lists what is wrong, each row naming its fault (tests/ledger/faults.tsv) by
the size, the kind and the member's full realization (for an internal error, its message's first clause);
tests/ledger/frontier_unchecked.tsv lists what is not checked (a program the front end refuses on purpose, a
size past the denotation's 2^8 rows, a compile declined by an obligation, a member whose alpha is unknown, a circuit
past the lowering budget). A wrong result or an unchecked one that no row names fails, one more of a kind already
listed fails, and a row that no longer shows fails, so a fix removes its rows and a lost check shows.

The default run (a few seconds) checks the programs of frontier_faults.tsv at the sizes it names, CONTROLS (programs
on the same routes that are right) and UNCHECKED_SLICE (one program for each reason a result is left
unchecked). MARBLE_LONG=1 checks every program of the corpora (frontier_soundness.CORPORA) at its smallest sizes, each
program a test, against both ledgers whole (about six CPU-minutes; split it with tools/pytest_shard.py):

    MARBLE_LONG=1 PYTHONPATH=tools .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_frontier_soundness.py
"""
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

import frontier_soundness as F

import expected_failures as E

ROOT = F.ROOT
LEDGER = E.LEDGERS / 'frontier_faults.tsv'
UNCHECKED = E.LEDGERS / 'frontier_unchecked.tsv'
FAULTS = E.LEDGERS / 'faults.tsv'
LONG = os.environ.get('MARBLE_LONG') == '1'
# Check the secondary frontier member with cancelling angles, and its neighbours.
CHECK_ALL_CIRCUITS = ('tests/fault_cases/loader-complex-rank-one-angle.mb',)
# Right, on the routes the ledger's faults are on: the diagonalization with a uniform weight, the fused sum on
# real vectors, shared blocks with present and absent pieces/residuals, the lookup map at degenerate sizes; the
# reference's two fixed faults; and the programs of the diagonalization's faults fixed since, a sign inside a factor
# that depends on earlier qubits, qubit positions that are not consecutive and a weight that depends on the index
# (tests/test_anchored_complications.py holds their class).
CONTROLS = ('tests/route_cases/diagonalization/v2-torus4-onsite-uniform-control.mb',
            'tests/route_cases/fused_orthogonal/v2-in-negative.mb',
            'tests/route_cases/blocks_shared/v2-neg-piece--scaled.mb',
            'tests/route_cases/blocks_shared/third-subterm-without-piece.mb',
            'tests/fault_cases/shared-blocks-no-piece-small-residual.mb',
            'tests/fault_cases/shared-blocks-no-residual.mb',
            'tests/fault_cases/shared-blocks-no-residual-sqrt.mb',
            'tests/fault_cases/loader-complex-angle-undecided.mb',
            'tests/programs/stress/K/K3.mb',
            'tests/programs/exactness/cancel.mb',            # the reference exact: 1e17 * A + B - 1e17 * A is B
            'tests/fault_cases/reduction-past-int64.mb',     # the reference's integers past 2^63 do not wrap
            'tests/route_cases/diagonalization/string-and-z-on-one-site.mb',
            'tests/route_cases/diagonalization/diagonalization-stride-expanded.mb',
            'tests/route_cases/diagonalization/v2-torus4-onsite-y-weight.mb')
# One program for each reason of tests/ledger/frontier_unchecked.tsv (UNCHECKED_REASONS), so that the default run
# sees each kind of unchecked result kept apart from a check.
UNCHECKED_SLICE = ('tests/programs/corpus/E05.mb',        # the front end refuses it
                   'tests/programs/corpus/W06.mb',        # declined: a convention reached
                   'tests/programs/corpus/L18.mb',        # past the denotation at L = 3; members of unknown alpha
                   'tests/fault_cases/tiny-amplitude.mb')  # ill-conditioned: an entry the comparison cannot see
# The reasons a result is left unchecked: the first words of a row's `why`.
UNCHECKED_REASONS = ('the front end refuses it', 'no size within', 'no denotation', 'the matrix has an entry past',
                     'the matrix derived by hand has another shape', 'refused', 'declined', 'alpha unknown',
                     'circuit refused', 'past the simulator', 'alpha past a double', 'ill-conditioned', 'no circuit')


def faults() -> dict[str, dict]:
    return {row['fault']: row for row in E.read_rows(FAULTS)}


def by_program(path: Path) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for row in E.read_rows(path):
        out[row['program']].append(row)
    return dict(out)


def point_of(sizes: str) -> dict:
    return {} if sizes == '-' else {p: int(v) for p, v in (part.split('=') for part in sizes.split())}


def runs() -> list[tuple[str, list[dict] | None]]:
    """(program, the sizes to check it at, None for its own): the ledger's programs, the controls and the unchecked
    slice, or every corpus program."""
    if LONG:
        return [(str(p.relative_to(ROOT)), None) for p in F.corpus_programs()]
    named = by_program(LEDGER)
    out = [(program, [point_of(s) for s in dict.fromkeys(row['sizes'] for row in rows)])
           for program, rows in sorted(named.items()) if program not in CHECK_ALL_CIRCUITS]
    return out + [(program, None) for program in CHECK_ALL_CIRCUITS] + [
        (program, None) for program in CONTROLS + UNCHECKED_SLICE if program not in named]


def finding_identity(sizes: str, finding: F.Finding) -> tuple:
    return sizes, finding.kind, finding.about()


def unchecked_identity(sizes: str, unchecked: F.Unchecked) -> tuple:
    return sizes, unchecked.what, unchecked.why


def observed(program: str, sizes: list[dict] | None) -> tuple[list[tuple], list[tuple], set[str]]:
    """(the findings' identities, the unchecked results' identities, the sizes observed) of a program."""
    whole, sizes_observed = F.check_program(ROOT / program, sizes, check_counts=program in CHECK_ALL_CIRCUITS)
    findings = [finding_identity(F.sizes_text(o.point), f) for o in sizes_observed for f in o.findings]
    unchecked = [unchecked_identity(F.sizes_text(o.point), u) for o in sizes_observed for u in o.unchecked]
    if whole is not None:
        unchecked.append(unchecked_identity('-', whole))
    return findings, unchecked, {F.sizes_text(o.point) for o in sizes_observed} | {'-'}


RUNS = runs()


@pytest.mark.parametrize('program, sizes', RUNS, ids=[program for program, _ in RUNS])
def test_every_result_is_sound_or_its_fault_is_listed_and_every_unchecked_one_says_why(program, sizes):
    findings, unchecked, sizes_observed = observed(program, sizes)
    listed = [(row['sizes'], row['finding'], row['about']) for row in by_program(LEDGER).get(program, [])
              if row['sizes'] in sizes_observed]
    known = [(row['sizes'], row['unchecked'], row['why']) for row in by_program(UNCHECKED).get(program, [])
             if row['sizes'] in sizes_observed]
    message = '\n'.join(filter(None, (E.described(*E.differences(listed, findings), LEDGER.name),
                                      E.described(*E.differences(known, unchecked), UNCHECKED.name))))
    assert not message, f'{program}:\n{message}'


def test_each_ledger_row_names_a_known_fault_a_kind_and_a_corpus_program():
    known, programs = faults(), {str(p.relative_to(ROOT)) for p in F.corpus_programs()}
    for program, rows in by_program(LEDGER).items():
        assert program in programs, f'{program}: not a program of the corpora {F.CORPORA}'
        for row in rows:
            assert row['fault'] in known and row['finding'] in F.KINDS and row['about'], row


def test_each_unchecked_row_names_a_corpus_program_and_a_known_reason():
    programs = {str(p.relative_to(ROOT)) for p in F.corpus_programs()}
    for program, rows in by_program(UNCHECKED).items():
        assert program in programs, f'{program}: not a program of the corpora {F.CORPORA}'
        for row in rows:
            assert row['why'].startswith(UNCHECKED_REASONS) and row['unchecked'], row
            assert (row['unchecked'] == F.PROGRAM) == (row['sizes'] == '-' and row['why'].startswith(
                ('the front end refuses it', 'no size within'))), row


def test_the_unchecked_slice_holds_each_kind_of_unchecked_size():
    rows = by_program(UNCHECKED)
    reasons = {row['why'].split(':')[0] for program in UNCHECKED_SLICE for row in rows.get(program, [])}
    assert {'the front end refuses it', 'declined', 'no denotation', 'ill-conditioned'} <= reasons, reasons


def test_each_ledger_size_is_one_the_program_is_checked_at():
    """So that the long run, which checks each program at its own sizes, sees every row."""
    for path in (LEDGER, UNCHECKED):
        for program, rows in by_program(path).items():
            try:
                prog = F.marble.check_file(ROOT / program)
            except F.MarbleError:
                assert all(row['sizes'] == '-' for row in rows), (program, rows)
                continue
            points, _ = F.program_sizes(prog, (ROOT / program).read_text())
            for row in rows:
                assert row['sizes'] == '-' or point_of(row['sizes']) in points, (program, row['sizes'], points)


def test_one_row_stands_for_one_finding_so_an_extra_member_or_a_partial_fix_shows():
    row = ('L=2', F.CIRCUIT_DIFFERS, 'diagonalization⟨1 terms⟩')
    other = ('L=2', F.CIRCUIT_DIFFERS, 'diagonalization⟨2 terms⟩')
    assert E.differences([row], [row]) == ([], [])
    assert E.differences([row], [row, other]) == ([other], [])  # another member on the same route
    assert E.differences([row, row], [row]) == ([], [row])      # one of two fixed
    assert E.differences([row], [row, row]) == ([row], [])      # one more of the same
    assert E.differences([row], [('L=2', F.ALPHA_BELOW, 'diagonalization⟨1 terms⟩'), row]) == (
        [('L=2', F.ALPHA_BELOW, 'diagonalization⟨1 terms⟩')], [])           # another kind on the same member


def test_a_finding_of_no_member_is_named_by_its_messages_first_clause():
    finding = F.Finding(F.INTERNAL_ERROR, '', 'x.mb:1:1: error: internal error: a lower bound on σ₁ above α at n = 2: '
                                              '5.667935098 (lo by σ₁)')
    assert finding.about() == 'a lower bound on σ₁ above α at n = 2'
    assert F.Finding(F.CIRCUIT_DIFFERS, 'diagonalization⟨1 terms⟩', 'differs by 2').about() == 'diagonalization⟨1 terms⟩'


def allowance(alpha: float, gates: int = 10) -> float:
    return alpha * (F.ROUNDING_UNITS * F.EPS * (gates + 2) + F.SIMULATOR_ZERO)


def test_the_comparison_finds_a_wrong_entry_a_padding_entry_and_a_tiny_lost_entry_and_accepts_the_matrix():
    """A 2 x 2 matrix on a register of 2 codes in, 4 out (codes 2 and 3 padding): alpha 2."""
    want = np.array([[1.0, 0.5], [0.0, -1.0]], dtype=complex)
    rows, cols = np.array([0, 1]), np.array([0, 1])
    right = [[(0, 0.5)], [(0, 0.25), (1, -0.5)]]
    assert F.circuit_difference(right, 2.0, want, rows, cols, 2, 1, allowance(2.0)) == ''
    wrong = [[(0, 0.5)], [(0, 0.25), (1, 0.5)]]
    assert 'at (1, 1)' in F.circuit_difference(wrong, 2.0, want, rows, cols, 2, 1, allowance(2.0))
    padded = [[(0, 0.5), (3, 1e-3)], [(0, 0.25), (1, -0.5)]]
    assert 'padding 0.002' in F.circuit_difference(padded, 2.0, want, rows, cols, 2, 1, allowance(2.0))
    tiny = np.array([[1.0, 1e-9], [0.0, 1.0]], dtype=complex)  # an entry of 1e-9 lost at alpha 1
    lost = [[(0, 1.0)], [(1, 1.0)]]
    assert 'at (0, 1)' in F.circuit_difference(lost, 1.0, tiny, rows, cols, 2, 1, allowance(1.0))
    assert allowance(1.0) < F.least_entry(tiny) / 2  # so the comparison is made, not left unchecked


def test_an_allowance_that_could_hide_the_least_entry_records_the_circuit_unchecked():
    """At alpha 1e16 an entry 1 is an amplitude of 1e-16, below what the simulator keeps: no comparison can see it
    lost, so the circuit is recorded unchecked beside its comparison (tests/fault_cases/tiny-amplitude.mb)."""
    assert allowance(1e16) >= F.least_entry(np.array([[1e16, 1.0]])) / 2
    assert F.least_entry(np.zeros((2, 2))) == float('inf')


def test_a_number_is_a_decimal_or_unknown_and_anything_else_is_malformed():
    assert F.decimal('4.000000000') == 4.0 and F.decimal('unknown') is None
    assert F.decimal('3.5e+38159703868160015477') == float('inf') and F.decimal('-2.5e-3') == -0.0025
    assert F.decimal('nan') == F.MALFORMED and F.decimal('') == F.MALFORMED and F.decimal(None) == F.MALFORMED


def test_a_matrix_derived_by_hand_is_read_from_its_header_and_compared_with_the_denotation():
    hand = F.hand_matrix('# @matrix 1 -1/2; 0 3\nparam n\n')
    assert hand.tolist() == [[1, -0.5], [0, 3]] and F.hand_matrix('param n\n') is None
    assert F.denotation_difference(hand.copy(), hand) == ''
    assert 'at (1, 1): the front end 2' in F.denotation_difference(np.array([[1, -0.5], [0, 2]]), hand)
    assert 'the front end is 1 x 2, by hand 2 x 2' in F.denotation_difference(np.array([[1, -0.5]]), hand)


def test_a_circuits_mark_names_its_member():
    frontier = [{'headline': 'least α'}, {'headline': 'least α·(T + R)'}, {}]
    assert [F.member_place(m, frontier) for m in ('least α', 'least α·(T + R)', 'frontier 2')] == [0, 1, 2]
    assert F.member_place('both', [{'headline': 'both'}]) == 0


class CountedChecks:
    """A program whose domain counts its checks, and stops a search that does not end (a test's guard, not a limit of
    the search)."""
    GUARD = 10 ** 4

    def __init__(self, prog):
        self.prog, self.parameters, self.checks = prog, prog.parameters, 0

    def given_values(self):
        return self.prog.given_values()

    def domain(self):
        program, real = self, self.prog.domain()

        class Counted:
            minima = real.minima

            def check(self, point):
                program.checks += 1
                assert program.checks <= CountedChecks.GUARD, 'the search for sizes does not end'
                real.check(point)
        return Counted()


def test_the_search_for_sizes_ends_where_no_size_is_on_its_walk():
    """Range (n - m) needs n - m >= 1, which the walk from the minima together never reaches: the search ends, empty,
    with or without a walk asked for (tests/integration_cases/domain_box_not_domain.mb looped forever)."""
    for source in ('param n, m\n[| [i == j] | i, j : Range (n - m) |]\n',
                   (ROOT / 'tests/integration_cases/domain_box_not_domain.mb').read_text()):
        apart = CountedChecks(F.marble.check_source(source))
        assert F.C.points(apart) == [] and 0 < apart.checks <= CountedChecks.GUARD
    within = CountedChecks(F.marble.check_source('param n >= 100\n[| [i == j] | i, j : Range n |]\n'))
    assert F.C.points(within) == [{'n': 100}, {'n': 101}, {'n': 102}] and within.checks == 3


def test_the_sizes_come_from_the_headers_else_the_smallest_three_within_the_walk():
    points, consts = F.headers('# @sizes n=3 m=1; n=4 m=1\n# @consts a=1/2 b=-3\nparam n\n')
    assert points == [{'n': 3, 'm': 1}, {'n': 4, 'm': 1}] and consts == {'a': '1/2', 'b': '-3'}
    prog = F.marble.check_source('param n >= 2\n[| [i == j] | i, j : Qubits n |]\n')
    assert F.C.points(prog) == [{'n': 2}, {'n': 3}, {'n': 4}]
    # Range (n - m) needs n - m >= 1, which the walk from the minima together (n = m) never reaches
    apart = F.marble.check_source('param n, m\n[| [i == j] | i, j : Range (n - m) |]\n')
    assert F.C.points(apart) == []
