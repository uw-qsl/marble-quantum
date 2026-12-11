"""The anchored family's complications (compiler/lib/Construct/Anchored.h), each handled or declined by every consumer:

  sign      a sign inside a factor that depends on earlier qubits: a factor's gate also multiplied by (-1)^(parity of
            the qubits below its position), written in the gate's own comprehension (physicists: a Jordan-Wigner
            string inside a factor);
  spaced    qubit positions that are not consecutive: the qubit of the index values (x, y) at a stride of 2
            (2 * x * L + 2 * y);
  weight    a weight that reads the index: a coefficient that changes with the index values at every size, a
            polynomial ((x + 1) * ..., `weight`), a periodic sign ((-1)^(x + y) * ..., `staggered weight`) or an
            indicator ([x == 0] * ..., `indicator weight`).

A generated family on an L x L torus at L = 2, each term with every combination of the three: the on-site field Z(m)
alone, the hopping (Majorana pairs gamma0(m) gamma1(m') along both axes, both directions) with the field, and the
hopping on two lanes with the interaction Z(m(0)) Z(m(1)) (the stars and the diagonalization both read it; the stars'
network has no values below L = 4, so those members are omitted there). For each:

  sound     every member of the frontier, not only the headlines, checked by tests/frontier_soundness.check_at: alpha
            at least sigma1, the lower bound at most it, every circuit on every column the matrix;
  declined  where every summand has a complication, no member of the stars, and no diagonalization with a value at the
            size (the stars handle none of the three, the diagonalization a weight only where it is one value at the
            size: they read a term as products of X and Y gates with the signs of the qubits below them, on consecutive
            qubits: compiler/lib/Construct/ProductsOfGatesWithEarlierQubitSigns.h; every weight here varies at L = 2);
  kept      where no summand has one (or only the field has the sign), the diagonalization on the frontier: the
            neighbours that are right keep their route;
  efficient every headline efficient (counts polylogarithmic in the matrix's dimension) and no per-value loader in it:
            the family's constructions handle the complication instead of declining it to a fallback; and the
            headline's circuit at L = 4 on a few columns against the entries derived by hand (hand_column).

The sign is on the field only (the hopping's Majorana operators come from the pauli library, a sign of their own); the
weight is on every summand; the stride on every qubit, and only for one lane (two lanes at a stride of 2 are 16 qubits,
past a quick simulation of every column). What fails is listed in tests/ledger/complication_faults.tsv, one row
per finding (the case, the kind, the member), each naming its fault (tests/ledger/faults.tsv), compared as multisets
(tools/expected_failures.py): a fix removes its rows. Every member's circuit is compared, or the member is left
unchecked with why. A circuit beyond its lowering budget and a diagonalization whose weight could not be priced are
recorded in tests/ledger/complication_unchecked.tsv, compared the same way. The default run is one spelling of each case
(40 programs, a minute); MARBLE_LONG=1 adds two more spellings of each (the field's Z(m) as -i gamma0(m) gamma1(m), and
the hopping's four bonds written out instead of read from a table), each checked first to be the same matrix as the
first spelling.

The guarded chains rotate the site or hop, earlier-qubit sign, stride, polynomial and placement across the literal
and parameter comparisons, conditional and Boolean guards. They cover clipped endpoints, fixed and variable bands,
both index orders of four products, and singleton work. Thirteen cases track both headlines at 16, 32 and 64.
MARBLE_LONG=1 crosses gate, sign, stride, polynomial and placement for each spelling, and crosses every symbolic
guard with each threshold expression and placement. The default samples those interactions."""
import itertools
import json
import math
import os
from dataclasses import dataclass

import numpy as np
import pytest

import frontier_soundness as F  # first: MARBLE_NATIVE, via native_override
from marble_quantum._native import compiler, math as M
from marble_quantum.syntax import core_mlir

import expected_failures as E
from work_measure import work

LEDGER = E.LEDGERS / 'complication_faults.tsv'
UNCHECKED = E.LEDGERS / 'complication_unchecked.tsv'
FAULTS = E.LEDGERS / 'faults.tsv'
LONG = os.environ.get('MARBLE_LONG') == '1'
SIZE = {'L': 2}
DIAGONALIZATION, STARS = 'diagonalization⟨', 'stars⟨'
DIAGONALIZATION_DESPITE = 'diagonalization despite a complication'
STARS_DESPITE = 'stars despite a complication'
DIAGONALIZATION_LOST = 'diagonalization lost where no complication is'
FALLS_BACK = 'headline not efficient or a loader'
AT_FOUR = 'headline at L = 4 differs from the entries derived by hand'
KINDS = F.KINDS + (DIAGONALIZATION_DESPITE, STARS_DESPITE, DIAGONALIZATION_LOST, FALLS_BACK, AT_FOUR)
LOADER = 'loader⟨'
# the weights a case may carry (None: none), as the program writes them and as a function of the index values
WEIGHTS = {None: ('', lambda x, y: 1), 'weight': ('(x + 1) * ', lambda x, y: x + 1),
           'staggered weight': ('(-1)^(x + y) * ', lambda x, y: (-1) ** (x + y)),
           'indicator weight': ('[x == 0] * ', lambda x, y: int(x == 0))}

TERMS = ('field', 'hopping', 'two lanes')
ALL_SPELLINGS = ('pauli', 'majorana pair', 'bonds written out')
SPELLINGS = ALL_SPELLINGS if LONG else ALL_SPELLINGS[:1]


def program(term: str, sign: bool, spaced: bool, weight: str | None, spelling: str) -> str:
    """The case's program text: the hopping as the evaluation's Hubbard program writes it (a table of the four
    neighbours' offsets), or with its bonds written out (the long run's third spelling)."""
    lanes = term == 'two lanes'
    qubits = ('2 * ' if lanes or spaced else '') + 'L * L'
    sites = ('s, ' if lanes else '') + '{x}, {y}'
    mode = (f'def m({"s, " if lanes else ""}x, y) = ' + ('s * L * L + ' if lanes else '') +
            ('2 * x * L + 2 * y' if spaced else 'x * L + y') + '\n')
    tables = 'table dx : Range 4 -> Index = (1, -1, 0, 0)\ntable dy : Range 4 -> Index = (0, 0, 1, -1)\n'
    signed = (f'def signed(p) = [| (-1)^(parity(j & ((1 << p) - 1)) + bit(j, p)) * [i == j] | i, j : Qubits ({qubits}) '
              f'|]\n') if sign else ''
    scale = WEIGHTS[weight][0]

    def at(x: str, y: str) -> str:
        return 'm(' + sites.format(x=x, y=y) + ')'

    def one(p: str) -> str:
        if sign:
            return f'signed({p})'
        # Z(p) = -i gamma0(p) gamma1(p): gamma0 gamma1 = X Y = i Z, the signs below p squaring to 1
        return f'(-im) * gamma0({p}) @ gamma1({p})' if spelling == 'majorana pair' else f'Z({p})'

    field_at = ['m(0, x, y)', 'm(1, x, y)'] if lanes else ['m(x, y)']
    field = scale + ('1/4 * ' if lanes else '1/2 * ') + ' @ '.join(f'({one(p)})' for p in field_at)
    binders = ('s : Range 2, ' if lanes else '') + 'x, y : Range L'
    if spelling == 'bonds written out':
        bonds = ' + '.join(f'gamma0({at("x", "y")}) @ gamma1({at(x, y)})' for x, y in (
            ('(x + 1) mod L', 'y'), ('(x - 1) mod L', 'y'), ('x', '(y + 1) mod L'), ('x', '(y - 1) mod L')))
        hopping = f'(sum {binders}. {scale}(-im / 2) * ({bonds}))'
    else:
        hopping = (f'(sum {binders}, d : Range 4. {scale}(-im / 2) * gamma0({at("x", "y")}) @ '
                   f'gamma1({at("(x + dx[d]) mod L", "(y + dy[d]) mod L")}))')
    head = f'param L >= 2\nuse pauli(Qubits ({qubits}))\n{mode}{tables}{signed}'
    if term == 'field':
        return head + f'sum x, y : Range L. {field}\n'
    return head + f'{hopping}\n+ (sum x, y : Range L. {field})\n'


def every_summand_complicated(term: str, sign: bool, spaced: bool, weight: str | None) -> bool:
    """Whether every summand carries a complication (the sign is on the field alone)."""
    return weight is not None or spaced or (sign and term == 'field')


def cases() -> list[tuple]:
    out = []
    for term, spelling in itertools.product(TERMS, SPELLINGS):
        if spelling == 'bonds written out' and term == 'field':
            continue  # a spelling of the hopping
        for sign, spaced, weight in itertools.product((False, True), (False, True), WEIGHTS):
            if spaced and term == 'two lanes':
                continue
            out.append((term, sign, spaced, weight, spelling))
    return out


def case_name(term: str, sign: bool, spaced: bool, weight: str | None, spelling: str) -> str:
    """`field sign+spaced` and so on: the term, its complications (`plain` for none; the weight by its kind), the
    spelling unless the first."""
    parts = [name for name, on in (('sign', sign), ('spaced', spaced), (weight, weight is not None)) if on]
    return f'{term} {"+".join(parts) or "plain"}' + ('' if spelling == SPELLINGS[0] else f' ({spelling})')


def observed(term: str, sign: bool, spaced: bool, weight: str | None, spelling: str) -> list[tuple]:
    """The case's findings, each (the case, the kind, the member or a message's first clause)."""
    name = case_name(term, sign, spaced, weight, spelling)
    prog = F.marble.check_source(program(term, sign, spaced, weight, spelling))
    found = checked(name, prog)
    out = [(name, f.kind, f.about()) for f in found.findings]
    report, _, _, _ = compiler.compile(core_mlir.program(prog), {p: [str(v)] for p, v in SIZE.items()}, {}, False,
                                       False, False)
    frontier = json.loads(report)['frontier']
    members = [m['realization'] for m in frontier]
    if every_summand_complicated(term, sign, spaced, weight):
        # a sign inside a factor and spaced qubit positions are the term's at every size: no diagonalization at all; a
        # weight that varies at the size: no diagonalization with a value there (it applies only where the weight is one
        # value)
        anywhere = spaced or (sign and term == 'field')
        out += [(name, DIAGONALIZATION_DESPITE, m['realization']) for m in frontier
                if DIAGONALIZATION in m['realization'] and (anywhere or m['alpha']['decimal'][0] != 'unknown')]
        out += [(name, STARS_DESPITE, m) for m in members if STARS in m]
    elif not any(DIAGONALIZATION in m for m in members):
        out.append((name, DIAGONALIZATION_LOST, ''))
    if not all(m['efficient'] and LOADER not in m['realization'] for m in frontier if m.get('headline')):
        out.append((name, FALLS_BACK, ''))
    return out


def checked(name: str, prog) -> F.Observed:
    """The case at SIZE (tests/frontier_soundness.check_at), compiled, every member's circuit compared or the member
    left unchecked with why; and what is left unchecked exactly what tests/ledger/complication_unchecked.tsv allows,
    as a multiset (a circuit that stops being compared fails, and so does one compared again: remove its row)."""
    found = F.check_at(prog, SIZE, {})
    assert found.status == 'compiled', (name, found.status, found.message)
    # a member compared may also be ill-conditioned; one not compared has a reason of its own
    uncompared = [u for u in found.unchecked if any(not why.startswith('ill-conditioned') for why in u.why.split('; '))]
    assert found.compared + len(uncompared) == found.members, (name, found.compared, uncompared, found.members)
    allowed = [(row['member'], row['why']) for row in E.read_rows(UNCHECKED) if row['case'] == name]
    message = E.described(*E.differences(allowed, [(u.what, u.why) for u in found.unchecked]), UNCHECKED.name)
    assert not message, f'{name}:\n{message}'
    return found


# ---- the operator by hand: each Pauli word applied to a basis state |j> by its bits, as the program writes it (the
# rightmost factor first); Y|0> = i|1>, Y|1> = -i|0>; gamma0(p) = Z below p . X on p, gamma1(p) the same with Y


def parity_below(j: int, p: int) -> int:
    return bin(j & ((1 << p) - 1)).count('1') % 2


def hand_column(term: str, sign: bool, spaced: bool, weight: str | None, size: int, j: int) -> dict[int, complex]:
    """Column j of the case's matrix at L = size: {row: entry}, from the program's terms by hand, not its denotation."""
    lanes = term == 'two lanes'
    w = WEIGHTS[weight][1]

    def mode(s: int, x: int, y: int) -> int:
        return s * size * size + (2 * x * size + 2 * y if spaced else x * size + y)

    def z_one(p: int, state: int) -> int:  # the field's one-site operator: Z, or Z with the sign below (a diagonal)
        bit = (state >> p) & 1
        return (-1) ** ((parity_below(state, p) + bit) if sign else bit)

    def gamma(p: int, one: bool, amp: complex, state: int) -> tuple[complex, int]:
        amp *= (-1) ** parity_below(state, p)
        if one:
            amp *= 1j if (state >> p) & 1 == 0 else -1j
        return amp, state ^ (1 << p)

    out: dict[int, complex] = {}

    def add(state: int, amp: complex):
        out[state] = out.get(state, 0) + amp

    for x, y in itertools.product(range(size), repeat=2):
        sites = [mode(0, x, y), mode(1, x, y)] if lanes else [mode(0, x, y)]
        amp = complex(w(x, y) * (0.25 if lanes else 0.5))
        for p in reversed(sites):
            amp *= z_one(p, j)
        add(j, amp)
    if term != 'field':
        for s, x, y in itertools.product(range(2 if lanes else 1), range(size), range(size)):
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                amp, state = gamma(mode(s, (x + dx) % size, (y + dy) % size), True, complex(w(x, y) * -0.5j), j)
                amp, state = gamma(mode(s, x, y), False, amp, state)
                add(state, amp)
    return {row: v for row, v in out.items() if abs(v) > 1e-12}


CASES = cases()


@pytest.mark.parametrize('case', CASES, ids=[case_name(*c) for c in CASES])
def test_every_member_is_sound_and_the_diagonalization_and_the_stars_decline_a_complication(case):
    name = case_name(*case)
    listed = [(row['case'], row['kind'], row['about']) for row in E.read_rows(LEDGER) if row['case'] == name]
    message = E.described(*E.differences(listed, observed(*case)), LEDGER.name)
    assert not message, f'{name}:\n{message}'


COLUMNS_AT_FOUR = (0, 1, 0b0110100110010110, 0xA5A5A5A5)  # basis states (the last two cut to the system's width)
SUPPORT_AT_FOUR = 1 << 18  # a column whose state holds more basis states ends with an error (a dense state)


@pytest.mark.parametrize('case', CASES, ids=[case_name(*c) for c in CASES])
def test_the_headline_at_four_is_the_operator_derived_by_hand(case):
    """Each headline's circuit at L = 4 (16 or 32 qubits: no matrix) on COLUMNS_AT_FOUR against hand_column, its
    alpha times the block, for the cases whose every summand is complicated (their headlines are the family's
    constructions made to handle the complication; the plain cases' diagonalization writes dense states at 32 qubits,
    and is checked at L = 2 here and at L = 4 by tests/test_anchored_complications_at_sizes.py). A headline that falls
    back is FALLS_BACK's row and is not lowered here (a per-value loader at L = 4 is past the lowering budget)."""
    name = case_name(*case)
    term, sign, spaced, weight, _ = case
    if not every_summand_complicated(term, sign, spaced, weight) or any(
            row['case'] == name and row['kind'] == FALLS_BACK for row in E.read_rows(LEDGER)):
        return
    prog = F.marble.check_source(program(*case))
    width = (2 if term == 'two lanes' or spaced else 1) * 16
    columns = sorted({c & ((1 << width) - 1) for c in COLUMNS_AT_FOUR})
    report, runs, _ = compiler.simulate_columns(core_mlir.program(prog), {'L': ['4']}, {}, columns,
                                                support=SUPPORT_AT_FOUR)
    report = json.loads(report)
    assert report['circuits'], f'{name}: no headline circuit at L = 4'
    found = []
    for circuit, run in zip(report['circuits'], runs):
        assert not circuit.get('refusal'), (name, circuit.get('refusal'))
        assert not run[3], (name, run[3])
        member = report['frontier'][F.member_place(circuit['headline'], report['frontier'])]
        alpha = float(member['alpha']['decimal'][0])
        for j, column in zip(columns, run[2]):
            got = {int(row): alpha * amplitude for row, amplitude in column}
            want = hand_column(term, sign, spaced, weight, 4, j)
            if any(abs(got.get(r, 0) - want.get(r, 0)) > 1e-8 * max(1.0, alpha) for r in set(got) | set(want)):
                found.append((name, AT_FOUR, member['realization']))
                break
    listed = [(row['case'], row['kind'], row['about']) for row in E.read_rows(LEDGER)
              if row['case'] == name and row['kind'] == AT_FOUR]
    message = E.described(*E.differences(listed, found), LEDGER.name)
    assert not message, f'{name}:\n{message}'


# A priced circuit can exceed the lowering budget. A retained diagonalization can lack a price when its weight is
# undecided.
UNCHECKED_REASONS = ('circuit refused: the lowering budget',
                     'alpha unknown; circuit refused: no values at L = 2 '
                     '(could not establish that the weight has one value over its indices at this size)')


def test_each_unchecked_row_names_a_case_and_a_reason_allowed():
    names = {case_name(*c) for c in cases()} | {f'spelling: {name}' for name in SIGN_SPELLINGS}
    for row in E.read_rows(UNCHECKED):
        assert row['why'].startswith(UNCHECKED_REASONS) and row['member'], row
        assert row['case'] in names or not LONG, row


def test_each_ledger_row_names_a_case_a_kind_and_a_known_fault():
    names = {case_name(*c) for c in cases()}
    faults = {row['fault'] for row in E.read_rows(FAULTS)}
    for row in E.read_rows(LEDGER):
        assert row['kind'] in KINDS and row['fault'] in faults, row
        # a row of a spelling only the long run makes is checked there
        assert row['case'] in names or not LONG, row


def test_every_spelling_of_a_case_is_one_matrix_with_the_entries_derived_by_hand():
    """A spelling changes how a case is written, never its matrix: each spelling's denotation at L = 2 is the first
    spelling's. By hand, at the all-zero basis state every Z is +1, every hop flips two qubits (off the diagonal) and
    the sign below a qubit is +1, so the entry (0, 0) is the field's coefficients summed over the four (x, y):
    4 x 1/2 = 2 on one lane, 4 x 1/4 = 1 on two, times the weight's mean over the four (x + 1: 3/2; (-1)^(x + y): 0;
    [x == 0]: 1/2). The whole matrix at L = 2 is hand_column's on every column."""
    for term, sign, spaced, weight in itertools.product(TERMS, (False, True), (False, True), WEIGHTS):
        if spaced and term == 'two lanes':
            continue
        mean = sum(WEIGHTS[weight][1](x, y) for x in range(2) for y in range(2)) / 4
        want = mean * (1 if term == 'two lanes' else 2)
        first = None
        for spelling in ALL_SPELLINGS:
            if spelling == 'bonds written out' and term == 'field':
                continue
            name = case_name(term, sign, spaced, weight, spelling)
            matrix = F.marble.evaluate_with_doubles(F.marble.check_source(program(term, sign, spaced, weight, spelling)), SIZE,
                                       {}).matrix
            assert abs(matrix[0, 0] - want) < 1e-12, (name, matrix[0, 0], want)
            if first is None:
                first = matrix
                for j in range(matrix.shape[1]):
                    hand = hand_column(term, sign, spaced, weight, 2, j)
                    assert all(abs(matrix[i, j] - hand.get(i, 0)) < 1e-12 for i in range(matrix.shape[0])), (name, j)
            assert abs(matrix - first).max() < 1e-12, f'{name}: another matrix than the first spelling\'s'


def test_the_family_holds_every_combination_and_each_program_is_well_typed():
    """16 combinations of the field and of the hopping (no weight or one of three, with or without the sign and the
    stride), 8 of the two lanes (no stride), each a program the front end accepts at L = 2 (so that no case is lost to
    a typo in its text)."""
    plain = [c for c in cases() if c[4] == SPELLINGS[0]]
    assert len(plain) == 16 + 16 + 8
    for c in plain:
        F.marble.check_source(program(*c))


# The sign below a gate written in the gate's own comprehension, against the same operator written with the pauli
# library, Zbelow(p) @ G(p): one operator in two spellings, so one description, and the same members of the anchored
# family (route, alpha, T, R, qubits, efficient). The field (Z), the field with a weight that depends on the index,
# and the hopping with gamma0 and gamma1 each in one comprehension.
SIGN_IN_ONE = {
    'Z': 'def sZ(p) = [| (-1)^(parity(j & ((1 << p) - 1)) + bit(j, p)) * [i == j] | i, j : Qubits (L * L) |]\n',
    'X': 'def sX(p) = [| (-1)^parity(j & ((1 << p) - 1)) * [i == j xor (1 << p)] | i, j : Qubits (L * L) |]\n',
    'Y': ('def sY(p) = [| im * (-1)^(parity(j & ((1 << p) - 1)) + bit(j, p)) * [i == j xor (1 << p)] | i, j : '
          'Qubits (L * L) |]\n'),
}
SIGN_SPELLINGS = {  # name: (the body, {Z}, {X} and {Y} where its operators go; the operators)
    'field': ('sum x, y : Range L. 1/2 * {Z}(m(x, y))\n', ['Z']),
    'weighted field': ('sum x, y : Range L. (x + 1) * {Z}(m(x, y))\n', ['Z']),
    'hopping': ('sum x, y : Range L, d : Range 4. (-im / 2) * {X}(m(x, y)) @ {Y}(m((x + dx[d]) mod L, (y + dy[d]) '
                'mod L))\n', ['X', 'Y']),
}
SIGN_HEAD = ('param L >= 2\nuse pauli(Qubits (L * L))\ndef m(x, y) = x * L + y\n'
             'table dx : Range 4 -> Index = (1, -1, 0, 0)\ntable dy : Range 4 -> Index = (0, 0, 1, -1)\n')
PAULI_SPELLING = {'Z': 'def sZ(p) = Zbelow(p) @ Z(p)\n', 'X': 'def sX(p) = gamma0(p)\n', 'Y': 'def sY(p) = gamma1(p)\n'}
SPELLED_APART = 'family members differ from the pauli spelling'


def family_members(text: str) -> list[tuple]:
    report, _, _, _ = compiler.compile(core_mlir.program(F.marble.check_source(text)),
                                       {p: [str(v)] for p, v in SIZE.items()}, {}, False, False, False)
    return sorted((m['realization'], m['alpha']['decimal'][0], m['t']['at'][0], m['r']['at'][0],
                   m['qubits']['at'][0], m['efficient']) for m in json.loads(report)['frontier']
                  if any(f in m['realization'] for f in ('anchored⟨', DIAGONALIZATION, STARS)))


@pytest.mark.parametrize('name', SIGN_SPELLINGS)
def test_a_sign_written_in_its_gates_comprehension_is_its_pauli_spelling(name):
    body, gates = SIGN_SPELLINGS[name]
    text = body.format(Z='sZ', X='sX', Y='sY')
    one = family_members(SIGN_HEAD + ''.join(SIGN_IN_ONE[g] for g in gates) + text)
    pauli = family_members(SIGN_HEAD + ''.join(PAULI_SPELLING[g] for g in gates) + text)
    assert pauli, f'{name}: the pauli spelling has no member of the family'
    assert one == pauli, f'{name}: {SPELLED_APART}:\n  one comprehension {one}\n  pauli {pauli}'
    found = checked(f'spelling: {name}',
                    F.marble.check_source(SIGN_HEAD + ''.join(SIGN_IN_ONE[g] for g in gates) + text))
    assert not found.findings, (name, found.findings)


# A chain with one anchor index. The old lattice generator's only indicator, [x == 0],
# contains neither a nonzero comparison threshold nor a polynomial beside the bracket.
CHAIN_BRACKETS = {
    'equal': ('[p == {k}]', lambda p, k: p == k),
    'unequal': ('[p != {k}]', lambda p, k: p != k),
    'below': ('[p < {k}]', lambda p, k: p < k),
    'from': ('[p >= {k}]', lambda p, k: p >= k),
    'at most': ('[p <= {k}]', lambda p, k: p <= k),
    'above': ('[p > {k}]', lambda p, k: p > k),
    'not': ('[not (p == {k})]', lambda p, k: p != k),
    'either': ('[p == {k} or p == {end}]', lambda p, k: p in (k, k + 2)),
    'conditional': ('(if p == {k} then 2 else 0)', lambda p, k: 2 * (p == k)),
    'between': ('[{k} <= p and p < {end}]', lambda p, k: k <= p < k + 2),
}


def chain_program(hopping, sign, spaced, weight):
    qubits = '2 * n - 1' if spaced else 'n'  # the last active qubit is 2 * (n - 1)
    position = '2 * p' if spaced else 'p'
    first, second = ('gamma0', 'gamma1') if sign else ('X', 'Y')
    body = f'{first}(site(p))'
    if hopping:
        body += f' @ {second}(site((p + 1) mod n))'
    return (f'param n >= 2\nuse pauli(Qubits ({qubits}))\ndef site(p) = {position}\n'
            f'sum p : Range n. {weight} * ({body})\n')


def chain_report(source, point):
    prog = F.marble.check_source(source)
    targets = {p: [str(v)] for p, v in point.items()}
    report, _, diagnostic, failed = compiler.compile(core_mlir.program(prog), targets, {}, False, False, False)
    assert not failed, diagnostic
    return json.loads(report)


HEADLINE_ROLES = ('least α', 'least α·(T + R)')


def headlines_by_role(report):
    heads = [m for m in report['frontier'] if m.get('headline')]
    if len(heads) == 1 and heads[0]['headline'] == 'both':
        return dict.fromkeys(HEADLINE_ROLES, heads[0])
    assert sorted(m['headline'] for m in heads) == list(HEADLINE_ROLES), ('headline roles', heads)
    return {m['headline']: m for m in heads}


def chain_headlines(source, size):
    return headlines_by_role(chain_report(source, {'n': size})).values()


def check_chain_circuits(source, size, *, circuit_gates=None, **params):
    budget = M.Budget(circuit_gates=circuit_gates) if circuit_gates is not None else None
    found = F.check_at(F.marble.check_source(source), {'n': size, **params}, {}, budget=budget)
    assert found.status == 'compiled' and found.compared > 0 and not found.findings, found
    # Some alternative loaders exceed the lowering budget even for a short chain.
    assert all('circuit refused' in u.why for u in found.unchecked), found.unchecked


def check_guarded_report(report, alpha, norm_floor, *, guarded_sum_is_zero=False):
    frontier = report['frontier']
    heads = headlines_by_role(report)
    words = [m for m in frontier if 'Pauli words' in m['realization'] and LOADER not in m['realization']
             and 'dense window' not in m['realization']]
    # An identically zero guarded term can disappear during normalization, leaving e.g. just Z(0).
    assert words or guarded_sum_is_zero or alpha == 0, frontier
    assert all(float(m['alpha']['decimal'][0]) == alpha for m in words), (words, alpha)
    counts = {}
    for role, member in heads.items():
        route = member['realization']
        assert member['efficient'] and LOADER not in route, (role, route)
        price = float(member['alpha']['decimal'][0])
        reported = member['lo']['decimal'][0]
        floor = max(norm_floor, float(reported)) if reported != 'unknown' else norm_floor
        assert floor - 1e-8 <= price <= alpha + 1e-8, (role, route, floor, price, alpha)
        counts[role] = route, tuple(int(member[k]['at'][0]) for k in ('t', 'r', 'qubits'))
    return counts


def check_guarded_chain(source, point, alpha, norm_floor, *, guarded_sum_is_zero=False, simulation_gates=None):
    report = chain_report(source, point)
    if point['n'] <= 4:
        check_chain_circuits(source, point['n'], circuit_gates=simulation_gates,
                             **{k: v for k, v in point.items() if k != 'n'})
        matrix = F.marble.evaluate_with_doubles(F.marble.check_source(source), point, {}).matrix
        norm_floor = np.linalg.svd(np.asarray(matrix, dtype=complex), compute_uv=False)[0]
        if 'sum q : Range n. Z(q)' in source:
            for m in report['frontier']:
                if m.get('headline') and m['realization'] == 'anchored⟨dense window⟩':
                    assert float(m['alpha']['decimal'][0]) == pytest.approx(norm_floor)
    return check_guarded_report(report, alpha, norm_floor, guarded_sum_is_zero=guarded_sum_is_zero)


@pytest.mark.parametrize('corruption', ['missing cost headline', 'alpha below unit norm'])
def test_guarded_report_rejects_a_corrupted_headline(corruption):
    # At n = 32, [p == 1] X(p) is the unitary X(1). Its reported lower bound is unknown.
    words = dict(realization='anchored⟨Pauli words⟩', headline='both', efficient=True,
                 alpha={'decimal': ['1.000000000']}, lo={'decimal': ['unknown']},
                 t={'at': ['124']}, r={'at': ['62']}, qubits={'at': ['43']})
    report = {'frontier': [words]}
    check_guarded_report(report, alpha=1, norm_floor=1)
    if corruption == 'missing cost headline':
        words['headline'] = 'least α'
    else:
        words['headline'] = 'least α·(T + R)'
        report['frontier'].append(dict(words, realization='anchored⟨dense window⟩', headline='least α',
                                       t={'at': ['744']}, alpha={'decimal': ['0.5']}))
    with pytest.raises(AssertionError):
        check_guarded_report(report, alpha=1, norm_floor=1)


def check_chain_growth(counts):
    for earlier, later in zip(counts, counts[1:]):
        for role in HEADLINE_ROLES:
            route, before = earlier[role]
            next_route, after = later[role]
            assert route == next_route, (role, route, next_route)
            assert all(b <= 2 ** 2.5 * a for a, b in zip(before, after, strict=True)), (role, route, before, after)


PLACEMENTS = ('alone', 'summand', 'unrestricted')


def placed_chain(source, placement, size):
    if placement == 'summand':
        return F.as_one_summand(source), 1
    if placement == 'unrestricted':
        declarations, body = source.rstrip().rsplit('\n', 1)
        return f'{declarations}\n({body}) + (sum q : Range n. Z(q))\n', size
    return source, 0


SMALL_SIZES = (2, 3, 4)
GROWTH_SIZES = (16, 32, 64)


@dataclass(frozen=True)
class BracketCase:
    bracket: str
    threshold: str
    hopping: bool = False
    sign: bool = False
    spaced: bool = False
    polynomial: bool = False
    placement: str = 'alone'


# Each row gives the spelling and whether to measure its gate counts at the three growth sizes.
FOCUSED_BRACKETS = {
    BracketCase('equal', 'literal'): True,
    BracketCase('unequal', 'literal', hopping=True, sign=True, polynomial=True, placement='summand'): False,
    BracketCase('below', 'literal', sign=True, spaced=True, polynomial=True, placement='summand'): False,
    BracketCase('from', 'literal', placement='unrestricted'): False,
    BracketCase('between', 'literal', hopping=True, spaced=True): False,
    BracketCase('equal', 'k', sign=True): True,
    BracketCase('unequal', 'k - 1', spaced=True, polynomial=True, placement='summand'): True,
    BracketCase('below', 'k - 1', sign=True, spaced=True, polynomial=True, placement='unrestricted'): True,
    BracketCase('from', 'k + 1', hopping=True, placement='summand'): True,
    BracketCase('at most', 'n - 1', hopping=True, sign=True, polynomial=True): True,
    BracketCase('above', 'n div 2', hopping=True, spaced=True): True,
    BracketCase('not', 'k', hopping=True, sign=True, spaced=True, polynomial=True, placement='unrestricted'): True,
    BracketCase('either', 'k', polynomial=True, placement='summand'): False,
    BracketCase('conditional', 'k', placement='unrestricted'): False,
    BracketCase('between', 'k', hopping=True, sign=True, spaced=True, polynomial=True): False,
}


def bracket_cases():
    # Sample k across the edges for each focused spelling and every threshold in the clipping cross.
    check_edges = dict.fromkeys(FOCUSED_BRACKETS, True)
    if LONG:
        for bracket in CHAIN_BRACKETS:
            thresholds = ('k', 'literal') if bracket in (
                'equal', 'unequal', 'below', 'from', 'between') else ('k',)
            for (hop, sign, spaced, poly), placement, threshold in itertools.product(
                    itertools.product((False, True), repeat=4), PLACEMENTS, thresholds):
                check_edges.setdefault(BracketCase(bracket, threshold, hop, sign, spaced, poly, placement), False)
            for threshold, placement in itertools.product(('k', 'k - 1', 'k + 1', 'n - 1', 'n div 2'), PLACEMENTS):
                check_edges[BracketCase(bracket, threshold, polynomial=True, placement=placement)] = True
    for case, edges in check_edges.items():
        features = [name for name in ('hopping', 'sign', 'spaced', 'polynomial') if getattr(case, name)]
        yield pytest.param(case, edges, LONG or FOCUSED_BRACKETS[case],
                           id='-'.join([case.bracket, case.threshold, *features, case.placement]))


@pytest.mark.parametrize('case,check_edges,growth', list(bracket_cases()))
def test_one_index_bracket(case, check_edges, growth):
    form, value = CHAIN_BRACKETS[case.bracket]
    counts = []
    for n in SMALL_SIZES + (GROWTH_SIZES if growth else ()):
        # The literal thresholds sample the first, interior and last sites at the small sizes, and site 1 for growth.
        sample = {2: 0, 3: 1, 4: 3}.get(n, 1)
        parameters = [sample]
        if case.threshold.startswith('n'):
            parameters = [1]
        elif check_edges and 'k' in case.threshold and n in SMALL_SIZES:
            parameters = sorted({0, 1, n - 1, n, n + 1})
        for k in parameters:
            t = {'literal': k, 'k': k, 'k - 1': k - 1, 'k + 1': k + 1,
                 'n - 1': n - 1, 'n div 2': n // 2}[case.threshold]
            literal = case.threshold == 'literal'
            threshold = str(k) if literal else case.threshold
            end = str(k + 2) if literal else f'(({threshold}) + 2)'
            weight = form.format(k=threshold, end=end) + (' * (p + 1)' if case.polynomial else '')
            source = chain_program(case.hopping, case.sign, case.spaced, weight)
            point = {'n': n}
            if not literal:
                source = 'param k\n' + source
                point['k'] = k
            source, extra = placed_chain(source, case.placement, n)
            weights = [(p + 1 if case.polynomial else 1) * value(p, t) for p in range(n)]
            alpha = sum(weights)
            # At growth sizes the X site or XY bond at each p flips a distinct set of bits on |0>.
            # Earlier-qubit signs change only phases. The added Z terms give the diagonal entry.
            floor = math.hypot(extra, *weights)
            if not case.hopping and not case.sign:
                # The all-plus state has expectation equal to the sum of the X coefficients.
                floor = max(floor, alpha)
            # At n = 4 these spaced hopping fallbacks have over 260,000 gates each. Keep the
            # whole-matrix oracle for the circuits this test exercised before the loader meter changed.
            simulation_gates = None
            if n == 4 and case.hopping and case.spaced and case.placement == 'alone' and case.bracket in ('between', 'above'):
                simulation_gates = 1 << 17
            cost = check_guarded_chain(source, point, alpha + extra, floor, guarded_sum_is_zero=alpha == 0,
                                       simulation_gates=simulation_gates)
            if n in GROWTH_SIZES:
                counts.append(cost)
    check_chain_growth(counts)


def test_default_lowering_builds_the_large_chain_fallbacks():
    source = chain_program(True, False, True, '[3 <= p and p < 5]')
    core = core_mlir.program(F.marble.check_source(source))
    text, runs, _ = compiler.simulate_columns(core, {'n': ['4']}, {}, [], frontier='⟨')
    report = json.loads(text)
    assert len(report['circuits']) == len(runs) == 3
    assert all(not circuit.get('refusal') for circuit in report['circuits'])
    assert [circuit['gates'] for circuit in report['circuits']] == [40, 263223, 393270]


@pytest.mark.parametrize('ordered,placement', list(itertools.product((False, True), PLACEMENTS)) if LONG else
                         [(True, 'unrestricted'), (False, 'summand')])
def test_one_index_bracket_requires_a_decided_order(ordered, placement):
    # With b >= 2 the endpoints a and a+b-2 are ordered on the parameter domain.
    # Two independent endpoints a and b can occur in either order, even after a target raises their minima.
    upper = '(a+b-2)' if ordered else 'b'
    declaration = 'param b >= 2' if ordered else 'param b'
    source = (f'param n >= 2\nparam a\n{declaration}\nuse pauli(Qubits n)\n'
              f'sum p : Range n. [a <= p and p < {upper}] * (p+1) * X(p)')
    counts = []
    for n in SMALL_SIZES + (GROWTH_SIZES if ordered else ()):
        placed, extra = placed_chain(source, placement, n)
        endpoints = ((1, n), (1, 2)) if ordered else ((1, n), (n, 1), (1, 1))
        for a, b in endpoints if n <= 4 else ((1, 3),):
            point = {'n': n, 'a': a, 'b': b}
            if ordered:
                alpha = sum(p + 1 for p in range(n) if a <= p < a + b - 2)
                # In the all-plus state the X terms add and the Z terms have zero expectation.
                cost = check_guarded_chain(placed, point, alpha + extra, max(alpha, extra),
                                           guarded_sum_is_zero=alpha == 0)
                if n in GROWTH_SIZES:
                    counts.append(cost)
            else:
                report = chain_report(placed, point)
                assert all(LOADER in m['realization'] for m in headlines_by_role(report).values())
                assert any('not polylog' in w['message'] for w in report['warnings'])
                check_chain_circuits(placed, n, a=a, b=b)
    check_chain_growth(counts)


# The placement in each row is the one used for both index orders in the default run.
BRACKET_PRODUCTS = [
    ('[p == 1] * [q == 0]', 'X(p) @ X(q)', lambda p, q: (p == 1) * (q == 0), 'alone'),
    ('[p < 2] * [q >= 1]', 'X(p) @ X(q)', lambda p, q: (p < 2) * (q >= 1), 'unrestricted'),
    ('[p == 1] * (q + 1)', 'X(p)', lambda p, q: (p == 1) * (q + 1), 'summand'),
    ('[p == k] * (-1)^p * [q >= 1] * (-1)^q', 'X(p) @ X(q)',
     lambda p, q: (p == 1) * (-1)**p * (q >= 1) * (-1)**q, 'alone'),
]


@pytest.mark.parametrize('weight,gate,coefficient,placement', [
    (*product, placement) for *product, default in BRACKET_PRODUCTS for placement in (PLACEMENTS if LONG else (default,))
])
@pytest.mark.parametrize('indices', ('p,q', 'q,p'))
def test_bracket_product_by_index(indices, weight, gate, coefficient, placement):
    source = f'param n >= 2\nparam k\nuse pauli(Qubits n)\nsum {indices} : Range n. {weight} * ({gate})'
    counts = []
    for n in SMALL_SIZES + (GROWTH_SIZES if LONG or indices == 'p,q' else ()):
        placed, extra = placed_chain(source, placement, n)
        alpha = sum(abs(coefficient(p, q)) for p in range(n) for q in range(n))
        # X eigenvalues all +1 (alternating for the signed product) align every surviving term.
        # The Z field has zero expectation there and contributes extra on the all-zero input.
        cost = check_guarded_chain(placed, {'n': n, 'k': 1}, alpha + extra, max(alpha, extra),
                                   guarded_sum_is_zero=alpha == 0)
        if n in GROWTH_SIZES:
            counts.append(cost)
    check_chain_growth(counts)


def test_one_index_bracket_prices_a_single_value_without_polynomial_prefixes():
    samples = []
    for depth in (2, 5, 7):
        weight = 'square(' * depth + 'p' + ')' * depth
        source = chain_program(False, False, False, weight).replace('def site', 'def square(x) = x*x\ndef site')
        steps = []
        for guard in ('', '[p == 1] * '):
            report = chain_report(source.replace(weight, guard + weight), {'n': 3})
            steps.append(work(report))
            if guard:
                assert all(float(m['alpha']['decimal'][0]) == 1 for m in headlines_by_role(report).values())
        samples.append(steps)
    for (plain, single), (later_plain, later_single) in zip(samples, samples[1:]):
        assert later_single - single <= later_plain - plain, samples
    # Increasing the written number of squarings from two to seven cannot require a degree-128 power sum.
    assert samples[-1][1] <= 7 / 2 * samples[0][1], samples


@pytest.mark.parametrize('body,alpha,route', [
    ('sum p : Range n. [p < 0] * X(p)', 0, 'Pauli words'),
    ('sum p : Range n. [p == 0] * X(p)', 1, 'Pauli words'),
    ('sum p,q : Range n. [p == 0] * X(q)', 3, 'Pauli words'),
    ('sum p : Range 1. X(p + 1)', 1, 'map'),
    ('sum p : Range (n - 1). X(p + 1)', 2, 'Pauli words'),
    ('sum p : Range n. [p == 1] * [| [i == (j+p) mod n] | i,j : Range n |]', 1, 'Σ⟨interval⟩'),
])
def test_one_index_bracket_neighbours(body, alpha, route):
    source = 'param n >= 2\nuse pauli(Qubits n)\n' + body
    heads = chain_headlines(source, 3)
    assert any(route in h['realization'] and float(h['alpha']['decimal'][0]) == alpha for h in heads), heads
    check_chain_circuits(source, 3)


@pytest.mark.parametrize('weight,alpha', [
    ('[p != 1] * (-1)^p', 3),
    ('[p >= 1] * w[p mod 2]', 7),
    ('[p == 1000000000000000000000000000000]', 0),
])
def test_one_index_bracket_restricts_other_priced_weights(weight, alpha):
    source = ('param n >= 2\nuse pauli(Qubits n)\ntable w : Range 2 -> Value = (-1, 3)\n'
              f'sum p : Range n. {weight} * X(p)')
    heads = chain_headlines(source, 4)
    assert all(h['efficient'] and LOADER not in h['realization'] for h in heads), heads
    assert min(float(h['alpha']['decimal'][0]) for h in heads) == alpha
    check_chain_circuits(source, 4)


def test_one_index_bracket_beside_an_unrestricted_sum():
    source = (F.ROOT / 'tests/integration_cases/field_on_one_site.mb').read_text()
    source = source.replace('sum p', '(sum p').rstrip() + ') + (sum q : Range n. Z(q))\n'
    heads = chain_headlines(source, 3)
    assert all(h['efficient'] and LOADER not in h['realization'] for h in heads), heads
    assert min(float(h['alpha']['decimal'][0]) for h in heads) == 4
    check_chain_circuits(source, 3)


def test_one_index_bracket_with_another_index_in_the_gate():
    source = ('param n >= 2\nuse pauli(Qubits (2*n))\n'
              'sum p : Range n, q : Range 2. [p == 1] * X(2*p+q)')
    heads = chain_headlines(source, 3)
    assert all(h['efficient'] and LOADER not in h['realization'] for h in heads), heads
    assert min(float(h['alpha']['decimal'][0]) for h in heads) == 2
    check_chain_circuits(source, 2)
