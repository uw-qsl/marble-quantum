"""A program as ONE SUMMAND of a sum (tests/frontier_soundness.as_one_summand): a sum puts its parts under opposite
controls, so every leaf of the program also runs with its outer control off, and must then be the identity on
everything it touches, its ancillas included. A leaf that writes a step outside its outer control and undoes it
under it (or the reverse) changes the other summand: the anchored family's weighted, shifted words did (the forward
table shift written under its fixed bits alone, its restoration under the root), and the block of
`(Σ x, d. (x + 1) γ0((x + h[d]) mod L)) + Z(0)` had entry 0.9714 where it must be 1.

Every case below is compiled as one summand beside a second term on the same qubits (Z(0), and in the long run also
3 X(0), of another alpha; the identity, and 3 times it, on a type with no pauli register), at its first sizes, and
every frontier member's circuit compared with the matrix on every column (frontier_soundness.check_at):

  shifted   weighted words on shifted registers (SHIFTED): a table shift whose entries are all of one sign, (0, 1) and
            (0, -1), at the extents 2 and 4 (a power of 2: the table's cheap form) and 3 (the generic one), a constant
            shift, two shifted registers, a weight that changes sign;
  anchored  every weighted and every shifted case of tests/test_anchored_complications.py (the default spellings; the
            long run all three), and every program of the anchored family's route cases (tests/route_cases/
            anchored_dense, anchored_reindexed, anchored_words, diagonalization), at L = 2 and 3 for the class;
  finder    the lookup map's programs (tests/programs/lookup_map), which suspend their outer controls too; their
            findings are recorded, not fixed here.

What fails is listed in tests/ledger/summand_faults.tsv (case, second, size, kind, member, fault), compared as
multisets (tools/expected_failures.py): a fix removes its rows."""
import os

import pytest

import frontier_soundness as F  # first: MARBLE_NATIVE, via native_override
import test_anchored_complications as C

import expected_failures as E

LEDGER = E.LEDGERS / 'summand_faults.tsv'
FAULTS = E.LEDGERS / 'faults.tsv'
LONG = os.environ.get('MARBLE_LONG') == '1'
SECONDS = ('second', 'scaled second') if LONG else ('second',)
ROUTE_DIRS = ('anchored_dense', 'anchored_reindexed', 'anchored_words', 'diagonalization')
FINDER_DIR = 'tests/programs/lookup_map'


TABLE = 'param L >= 2\nuse pauli(Qubits L)\ntable h : Range 2 -> Index = ({})\n'
SUM = 'sum x : Range L, d : Range 2. (x + 1) * gamma0((x + h[d]) mod L)\n'
HEAD = 'param L >= 2\nuse pauli(Qubits L)\n'
SHIFTED = {
    'weighted table (0, 1)': TABLE.format('0, 1') + SUM,
    'weighted table (0, -1)': TABLE.format('0, -1') + SUM,
    'weighted constant shift': HEAD + 'sum x : Range L. (x + 1) * gamma0((x + 1) mod L)\n',
    'weighted two shifted registers': (HEAD + 'sum x : Range L, y : Range 2. (1 + [x == 0] + 2 * [y == 0]) * '
                                       '(gamma1((y + 1) mod 2) @ gamma0((x + 1) mod L))\n'),
    'weighted sign change and shift': HEAD + 'sum x : Range L. (-im / 2) * (3 * [x == 0] - 1) * gamma1((x + 1) mod L)\n',
}


def class_cases() -> list[tuple[str, str, list[dict], dict]]:
    """(name, program text, sizes, consts) of every weighted or shifted (hopping, two lanes) case of the class."""
    out = []
    for case in C.CASES:
        term, _, _, weight, _ = case
        if weight is not None or term != 'field':
            out.append((C.case_name(*case), C.program(*case), [{'L': 2}, {'L': 3}], {}))
    return out


# The corpus programs left out: the front end refuses the program, or the second term (on the pauli register, or on
# its first comprehension's type) is not of the program's type (a register beside a Range in ⊗)
LEFT_OUT: list[str] = []


def corpus_cases(paths: list) -> list[tuple[str, str, list[dict], dict]]:
    out = []
    for path in paths:
        text = path.read_text()
        summed = F.as_one_summand(text)
        try:
            prog = F.marble.check_file(path)
            F.marble.check_source(summed or '')
        except F.MarbleError:
            LEFT_OUT.append(str(path.relative_to(F.ROOT)))
            continue
        sizes, consts = F.program_sizes(prog, text)
        out.append((str(path.relative_to(F.ROOT)), text, sizes[:2], consts))
    return out


CASES = ([(name, text, [{'L': 2}, {'L': 3}, {'L': 4}], {}) for name, text in SHIFTED.items()]
         + class_cases()
         + corpus_cases(sorted(p for d in ROUTE_DIRS for p in (F.ROOT / 'tests/route_cases' / d).glob('*.mb')))
         + corpus_cases(sorted((F.ROOT / FINDER_DIR).glob('*.mb'))))


def observed(name: str, text: str, sizes: list[dict], consts: dict, second: str) -> list[tuple]:
    summed = F.as_one_summand(text, scaled=second == 'scaled second')
    assert summed is not None, f'{name}: no register for a second term'
    prog = F.marble.check_source(summed)
    out = []
    for point in sizes:
        found = F.check_at(prog, point, consts)
        out += [(name, second, F.sizes_text(point), f.kind, f.about()) for f in found.findings]
    return out


@pytest.mark.parametrize('second', SECONDS)
@pytest.mark.parametrize('case', CASES, ids=[c[0] for c in CASES])
def test_a_program_as_one_summand_of_a_sum_is_still_its_matrix(case, second):
    name, text, sizes, consts = case
    listed = [(row['case'], row['second'], row['size'], row['kind'], row['about']) for row in E.read_rows(LEDGER)
              if row['case'] == name and row['second'] == second]
    message = E.described(*E.differences(listed, observed(name, text, sizes, consts, second)), LEDGER.name)
    assert not message, f'{name} ({second}):\n{message}'


def test_each_ledger_row_names_a_case_a_kind_and_a_known_fault():
    names = {c[0] for c in CASES} | {C.case_name(*c) for c in C.cases()}
    faults = {row['fault'] for row in E.read_rows(FAULTS)}
    for row in E.read_rows(LEDGER):
        assert row['kind'] in F.KINDS and row['fault'] in faults and row['second'] in ('second', 'scaled second'), row
        assert row['case'] in names or not LONG, row


def test_the_second_term_is_on_the_programs_register():
    """By hand: the program as one summand is the sum of the two, and a lookup map's gets the identity on
    its comprehension's type (a product of two types)."""
    text = ('param L >= 2\nuse pauli(Qubits L)\ntable h : Range 2 -> Index = (0, 1)\n'
            'sum x : Range L, d : Range 2. (x + 1) * gamma0((x + h[d]) mod L)\n')
    assert F.as_one_summand(text).endswith('(sum x : Range L, d : Range 2. (x + 1) * gamma0((x + h[d]) mod L))\n'
                                           '+ Z(0)\n')
    lookup = (F.ROOT / FINDER_DIR / 'lookup-map.mb').read_text()
    assert F.as_one_summand(lookup).endswith('+ [| [i == j] | i, j : Range n * Range 4 |]\n')
