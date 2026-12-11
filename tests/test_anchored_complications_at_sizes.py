"""Whether a weight depends on the index is a property of the term at the sizes compiled, not of its spelling over the
whole domain: a weight whose formula reads an index (compiler/lib/Construct/Anchored.h's Complication::weightReadsIndex)
but is constant over its indices' ranges at a size does not depend on the index there. The diagonalization, which
handles a weight only where it is constant, applies at those sizes and not at the others, where it would drop the
weight.

The class: an on-site field sum x, y : Range L. w(x, y) * Z(x * L + y) on Qubits (L * L), its weight one of the forms
1 - [x == c], [x < c], c + [x == c'] and a product of two indicators, with c inside and outside the range at L = 2, 3,
4, 8 (1 - [x == 2] among them: constant 1 at L = 2 only). Each is requested at each size alone
and at all four together in both orders. By hand the matrix is diagonal, its entry j the sum over the index values
(x, y) of w(x, y) (-1)^bit(j, x L + y), so sigma1 is the sum of |w| over them; at every size of every request:

  diagonalization
            a member of the diagonalization has a value exactly where L is a power of 2 (the diagonalization's own rule)
            and w is constant over the index values at L; there its alpha is sigma1;
  alpha     every member's alpha, where known, at least sigma1;
  circuits  alone at L = 2, every member's circuit on every column against the denotation (frontier_soundness.check_at);
            alone at L = 4, the diagonalization's circuit, where it applies, on a few columns against the entries
            derived by hand.

What fails is listed in tests/ledger/complication_size_faults.tsv (case, request, size, kind, member, fault),
compared as multisets (tools/expected_failures.py): a fix removes its rows. About 50 compiles, lowering off, and the
circuits at L = 2 and 4: a few seconds."""

import pytest

import frontier_soundness as F  # first: MARBLE_NATIVE, via native_override
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
from selection_coverage import selection_report

import expected_failures as E

LEDGER = E.LEDGERS / 'complication_size_faults.tsv'
FAULTS = E.LEDGERS / 'faults.tsv'
DIAGONALIZATION = 'diagonalization⟨'
SIZES = (2, 3, 4, 8)
REQUESTS = {'alone': [[s] for s in SIZES], 'together': [list(SIZES)], 'reversed': [list(reversed(SIZES))]}
COLUMNS_AT_FOUR = (0, 1, 6, 0b1010010110100101, 65535)  # basis states of the 16 qubits at L = 4
RELATIVE = 1e-9

DIAGONALIZATION_LOST = 'diagonalization absent where the weight is constant at the size'
DIAGONALIZATION_WRONG_SIZE = 'diagonalization present where the weight varies at the size'
DIAGONALIZATION_ALPHA = 'diagonalization alpha is not sigma1'
ALPHA_BELOW = 'alpha below sigma1'
CIRCUIT_AT_FOUR = 'diagonalization circuit differs from the entries derived by hand'
KINDS = F.KINDS + (DIAGONALIZATION_LOST, DIAGONALIZATION_WRONG_SIZE, DIAGONALIZATION_ALPHA, ALPHA_BELOW, CIRCUIT_AT_FOUR)

# name: (the weight as the program writes it, the same in Python)
WEIGHTS = {
    '1 - [x == 2]': ('(1 - [x == 2])', lambda x, y: 1 - (x == 2)),
    '1 - [x == 5]': ('(1 - [x == 5])', lambda x, y: 1 - (x == 5)),
    '[x < 3]': ('[x < 3]', lambda x, y: int(x < 3)),
    '[x < 9]': ('[x < 9]', lambda x, y: int(x < 9)),
    '2 + [x == 5]': ('(2 + [x == 5])', lambda x, y: 2 + (x == 5)),
    '-1 + [x == 3]': ('(-1 + [x == 3])', lambda x, y: -1 + (x == 3)),
    '[x < 3] * [y < 9]': ('[x < 3] * [y < 9]', lambda x, y: int(x < 3) * int(y < 9)),
    '[x < 9] * [y < 9]': ('[x < 9] * [y < 9]', lambda x, y: int(x < 9) * int(y < 9)),
}


def program(name: str) -> str:
    return f'param L >= 2\nuse pauli(Qubits (L * L))\nsum x, y : Range L. {WEIGHTS[name][0]} * Z(x * L + y)\n'


def weights_at(name: str, size: int) -> list[int]:
    w = WEIGHTS[name][1]
    return [w(x, y) for x in range(size) for y in range(size)]


def diagonalization_applies(name: str, size: int) -> bool:
    """By hand: L a power of 2 and the weight constant over the index values at L."""
    return size & (size - 1) == 0 and len(set(weights_at(name, size))) == 1


def sigma1(name: str, size: int) -> float:
    return float(sum(abs(v) for v in weights_at(name, size)))


def entry(name: str, size: int, j: int) -> float:
    """The diagonal entry j: the sum over the index values (x, y), at p = x L + y, of w(x, y) (-1)^bit(j, p)."""
    return float(sum(v * (-1) ** ((j >> p) & 1) for p, v in enumerate(weights_at(name, size))))


def observed(name: str, request: str) -> list[tuple]:
    prog = F.marble.check_source(program(name))
    out = []
    for sizes in REQUESTS[request]:
        report, _, _, _ = compiler.compile(core_mlir.program(prog), {'L': [str(s) for s in sizes]}, {}, False, False,
                                           False)
        frontier = selection_report(report)['frontier']
        members = [m for m in frontier if DIAGONALIZATION in m['realization']]
        if all(size & (size - 1) for size in sizes):
            assert not members, (name, sizes)
        for k, size in enumerate(sizes):
            where = (name, request, f'L={size}')
            for m in members:
                if m.get('excludedAtSize') and m['excludedAtSize'][k]:
                    assert not diagonalization_applies(name, size), where
                    assert m['alpha']['at'][k] == 'unknown', where
            diagonalizations = [m for m in members if isinstance(F.decimal(m['alpha']['decimal'][k]), float)]
            if bool(diagonalizations) != diagonalization_applies(name, size):
                out.append(where + (DIAGONALIZATION_LOST if diagonalization_applies(name, size) else DIAGONALIZATION_WRONG_SIZE, ''))
            for m in frontier:
                alpha = F.decimal(m['alpha']['decimal'][k])
                if not isinstance(alpha, float):
                    continue
                if alpha < sigma1(name, size) * (1 - RELATIVE):
                    out.append(where + (ALPHA_BELOW, m['realization']))
                if m in diagonalizations and abs(alpha - sigma1(name, size)) > RELATIVE * sigma1(name, size):
                    out.append(where + (DIAGONALIZATION_ALPHA, m['realization']))
        if request == 'alone' and sizes == [2]:
            found = F.check_at(prog, {'L': 2}, {})
            assert found.status == 'compiled', (name, found.message)
            out += [(name, request, 'L=2', f.kind, f.about()) for f in found.findings]
        if request == 'alone' and sizes == [4] and diagonalization_applies(name, 4):
            out += circuit_at_four(name, prog)
    return out


def circuit_at_four(name: str, prog) -> list[tuple]:
    """The diagonalization's circuit at L = 4 on COLUMNS_AT_FOUR: column j holds alpha times the diagonal entry j at row j."""
    report, runs, _ = compiler.simulate_columns(core_mlir.program(prog), {'L': ['4']}, {}, list(COLUMNS_AT_FOUR),
                                                frontier=DIAGONALIZATION)
    report = selection_report(report)
    out = []
    for circuit, run in zip(report['circuits'], runs):
        member = report['frontier'][F.member_place(circuit['headline'], report['frontier'])]
        if DIAGONALIZATION not in member['realization'] or circuit.get('refusal'):
            continue
        alpha = float(member['alpha']['decimal'][0])
        assert not run[3], (name, run[3])
        for j, column in zip(COLUMNS_AT_FOUR, run[2]):
            got = {int(row): alpha * amplitude for row, amplitude in column}
            want = entry(name, 4, j)
            off = max((abs(v) for row, v in got.items() if row != j), default=0.0)
            if abs(got.get(j, 0.0) - want) > 1e-8 * max(1.0, alpha) or off > 1e-8 * max(1.0, alpha):
                out.append((name, 'alone', 'L=4', CIRCUIT_AT_FOUR, member['realization']))
                break
    return out


CASES = [(name, request) for name in WEIGHTS for request in REQUESTS]


@pytest.mark.parametrize('name, asked', CASES, ids=[f'{n} ({r})' for n, r in CASES])
def test_the_diagonalization_applies_exactly_where_the_weight_is_constant_at_the_size_and_every_result_is_sound(name, asked):
    listed = [(row['case'], row['request'], row['size'], row['kind'], row['about']) for row in E.read_rows(LEDGER)
              if row['case'] == name and row['request'] == asked]
    message = E.described(*E.differences(listed, observed(name, asked)), LEDGER.name)
    assert not message, f'{name} ({asked}):\n{message}'


def test_each_ledger_row_names_a_case_a_kind_and_a_known_fault():
    faults = {row['fault'] for row in E.read_rows(FAULTS)}
    for row in E.read_rows(LEDGER):
        assert row['case'] in WEIGHTS and row['request'] in REQUESTS and row['kind'] in KINDS, row
        assert row['fault'] in faults, row


def test_the_hand_values_of_the_family():
    """The weights' constancy by hand at the sizes (1 - [x == 2]: constant at L = 2 only), and the
    denotation's diagonal at L = 2 against the entries derived by hand."""
    assert [diagonalization_applies('1 - [x == 2]', s) for s in SIZES] == [True, False, False, False]
    assert [diagonalization_applies('[x < 9] * [y < 9]', s) for s in SIZES] == [True, False, True, True]  # L = 3: no power of 2
    for name in WEIGHTS:
        matrix = F.marble.evaluate_with_doubles(F.marble.check_source(program(name)), {'L': 2}, {}).matrix
        assert all(abs(matrix[j, j] - entry(name, 2, j)) < 1e-12 for j in range(16)), name


@pytest.mark.parametrize('weight,value', [
    ('1 + [x >= 2] * (x - 2) * (x - 3)', lambda x: 1 + (x >= 2) * (x - 2) * (x - 3)),
    ('1 + [x == 2] * (x - 2)', lambda x: 1 + (x == 2) * (x - 2)),
    ('1 + [x >= 2] * (x mod 2) * ((x + 1) mod 2)', lambda x: 1 + (x >= 2) * (x % 2) * ((x + 1) % 2)),
])
@pytest.mark.parametrize('sizes', [[4], [2, 4], [4, 2]])
def test_an_unresolved_constant_weight_keeps_the_row(weight, value, sizes):
    source = f'param L >= 2\nuse pauli(Qubits (L * L))\nsum x, y : Range L. ({weight}) * Z(x * L + y)'
    text, *_ = compiler.compile(core_mlir.program(F.marble.check_source(source)),
                                {'L': list(map(str, sizes))}, lower=False)
    report = selection_report(text)
    rows = [r for r in report['frontier'] if DIAGONALIZATION in r['realization']]
    assert rows
    for k, size in enumerate(sizes):
        assert {value(x) for x in range(size)} == {1}
        for row in rows:
            assert not row.get('excludedAtSize', [None] * len(sizes))[k]
            alpha = row['alpha']['decimal'][k]
            if alpha != 'unknown':
                assert float(alpha) == size ** 2
    assert not report.get('sizeHints')
    if sizes == [2, 4]:
        small = F.check_at(F.marble.check_source(source), {'L': 2}, {})
        assert small.status == 'compiled' and not small.findings, small.findings
