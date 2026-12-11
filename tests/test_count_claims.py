"""A count the report marks exact is the circuit's count, at every size it reports; a count that is only a bound is
reported as a bound. The report says, per requested size, what its T, R, qubits and gates are of the member's circuit
as built (`countsAre`): "exact" (each equal to the circuit's), "upper bounds" (T + R, the qubits and the gates at least
the circuit's; T or R alone may be below it), or "unknown" where it has no counts at that size. The claim is earned by
the construction's lemma; nothing is exact by default (compiler/lib/Select/CountClaim.h).

Two families of programs:

  by hand     programs whose circuits are derived by hand at every n, so that a size whose circuit is never written
              (past the lowering budget, a register of 2^32 qubits) is checked too, alone and beside other sizes in one
              request. (-1)^(i·i) on the diagonal is (-1)^i, a Z on the lowest qubit: T = R = 0 and n qubits; the phase
              polynomial walks its terms at small n and counts every term an R past a register of 2^32 - 1 qubits.
              phase(3·i·i + i, 24) on the diagonal writes, with i = Σ 2^k·b_k, a phase 2π(3·4^k + 2^k)/24 on each bit
              (an R: 3 does not divide 2^k) and on each pair (k, l) one of 2π·3·2^(k+l+1)/24 = 2π·2^(k+l+1)/8, a CZ for
              the pair (0, 1) and nothing for the others: T = 0, R = n, n qubits. Under a gates budget of 4 its walk
              stops past 4 gates at n = 8 and the lemma counts every term an R instead.
  by circuit  one small program for each construction family and combinator, each member's circuit written (the
              frontier oracle, CompileRequest::frontier) and its counts as built compared with the member's at that
              size: equal where it says exact; T + R, qubits and gates at most where it says upper bounds. Each case
              names the claim its lemma establishes for the members it is about (bit product: 3^i exact, √2^i a bound;
              the per-value and entry loaders, gather, anchored (Pauli words, dense window), diagonalization, exclusive
              shifts and a geometric Σ bounds; the others exact, a coupled node among them), so that neither a bound
              marked exact nor an exact count lost to a bound passes.

Neither family was checked before: the frontier soundness suite (tests/frontier_soundness.py) compares the circuits
with the matrix, never the counts with the claim, and the compiler checks a claim only where it writes a circuit
(Compile/LowerAll.cpp's checkCounted), never at a size past the lowering budget, which is where a lemma turns from
counting its circuit to bounding it."""
import json

import pytest

import corpus_compile as C  # noqa: F401  (first: MARBLE_NATIVE, via native_override)
import marble_quantum as marble
from frontier_soundness import ROOT, count_differences, member_place
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir
from test_anchored_gauge import program as gauge_program

EXACT = 'exact'
BOUND = 'upper bounds'
UNKNOWN = 'unknown'

PHASE_POLYNOMIAL = ROOT / 'tests' / 'fault_cases' / 'phase-polynomial-counts.mb'
PAST_THE_CAP = 'param n >= 1\n[| phase(3*i*i + i, 24) * [i == j] | i, j : Qubits n |]\n'
POLYNOMIAL = 'diagonal⟨phase polynomial⟩'
WALKED = 2 ** 32 - 1  # the widest register the phase polynomial walks (BitProductPhaseArguments.h's Arguments::walked)
STOPPED_WALK_GATES = 4  # a gates budget that stops phase(3·i·i + i, 24)'s walk past n = 3 (n + 1 gates at n)


def claims(member: dict) -> list[str]:
    """The member's claim on its counts at each requested size, in the request's order."""
    return member['countsAre']


def compiled(source: str, targets: dict, budget=None) -> dict:
    core = core_mlir.program(marble.check_source(source))
    text, *_ = compiler.compile(core, {p: [str(v) for v in vs] for p, vs in targets.items()}, {}, False, False, False,
                                budget)
    return json.loads(text)


def counts(member: dict, k: int) -> dict | None:
    """T, R and qubits at the k-th size; None where the report has none there."""
    at = {q: member[q]['at'][k] for q in ('t', 'r', 'qubits')}
    return None if UNKNOWN in at.values() else {q: int(v) for q, v in at.items()}


def sign_of_i_squared(n: int) -> dict:
    return {'t': 0, 'r': 0, 'qubits': n}


def one_r_a_qubit(n: int) -> dict:
    return {'t': 0, 'r': n, 'qubits': n}


# (case, source, the sizes of one request, gates budget, the counts by hand at n, the claim its lemma earns at n)
BY_HAND = [
    *[(f'(-1)^(i*i) at {sizes}', PHASE_POLYNOMIAL.read_text(), sizes, None, sign_of_i_squared,
       lambda n: EXACT if n <= WALKED else BOUND)
      for sizes in [(1,), (2,), (3,), (5,), (8,), (40,), (2 ** 32,), (3, 2 ** 32, 40), (2 ** 32, 3)]],
    *[(f'phase(3*i*i + i, 24) at {sizes}', PAST_THE_CAP, sizes, None, one_r_a_qubit,
       lambda n: EXACT if n <= WALKED else BOUND) for sizes in [(3,), (8,), (3, 8), (8, 2 ** 32)]],
    *[(f'phase(3*i*i + i, 24) at {sizes}, {STOPPED_WALK_GATES} gates', PAST_THE_CAP, sizes, STOPPED_WALK_GATES,
       one_r_a_qubit, lambda n: EXACT if n + 1 <= STOPPED_WALK_GATES else BOUND) for sizes in [(3,), (8,), (3, 8)]],
]


@pytest.mark.parametrize('case, source, sizes, gates, by_hand, earned', BY_HAND, ids=[c[0] for c in BY_HAND])
def test_a_count_marked_exact_is_the_count_by_hand_at_every_size(case, source, sizes, gates, by_hand, earned):
    budget = math.Budget(circuit_gates=gates, phase_count_gates=gates) if gates is not None else None
    report = compiled(source, {'n': sizes}, budget)
    members = [m for m in report['frontier'] if m['realization'] == POLYNOMIAL]
    assert members, [m['realization'] for m in report['frontier']]
    for member in report['frontier']:
        for k, n in enumerate(sizes):
            claim, got, want = claims(member)[k], counts(member, k), by_hand(n)
            assert (claim == UNKNOWN) == (got is None), (member['realization'], n, claim, got)
            if claim == EXACT:
                assert got == want, (member['realization'], n, f'{got} marked exact, {want} by hand')
            elif claim == BOUND:
                assert got['t'] + got['r'] >= want['t'] + want['r'] and got['qubits'] >= want['qubits'], \
                    (member['realization'], n, f'{got} marked upper bounds, {want} by hand')
    # the lemma earns what it earns at each size, whatever else the request holds
    assert [claims(members[0])[k] for k in range(len(sizes))] == [earned(n) for n in sizes], case
    if len(sizes) > 1:
        for k, n in enumerate(sizes):
            alone = next(m for m in compiled(source, {'n': (n,)}, budget)['frontier'] if m['realization'] == POLYNOMIAL)
            assert claims(alone)[0] == claims(members[0])[k], (case, n)


def corpus(name: str) -> str:
    return (ROOT / 'tests' / 'programs' / 'corpus' / name).read_text()


def on_the_diagonal(weight: str) -> str:
    return f'param n >= 1\n[| {weight} * [i == j] | i, j : Qubits n |]\n'


# (case, source, targets, consts, {a member's realization's beginning: the claim its lemma earns at every size}). The
# constructions whose lemmas bound their counts at every size: a member built with one claims upper bounds.
ALWAYS_BOUNDS = ('per-value loader', 'entry loader', 'anchored⟨', 'diagonalization⟨', 'gather⟨', 'exclusive shifts',
                 'Σ⟨geometric⟩')
BY_CIRCUIT = [
    ('bit product, 3^i', on_the_diagonal('(3^(sum k : Range n. bit(i,k)))'), {'n': ['2', '3']}, {},
     {'diagonal⟨bit product⟩': EXACT}),
    ('bit product, sqrt(2)^i', on_the_diagonal('sqrt(2)^i'), {'n': ['2', '3']}, {}, {'diagonal⟨bit product⟩': BOUND}),
    ('table', '[| (1 + i*i) * [i == j] | i, j : Range 4 |]\n', {}, {}, {'diagonal⟨table⟩': EXACT}),
    ('interval', on_the_diagonal('[1 <= i and i < 3]'), {'n': ['2', '3']}, {}, {'diagonal⟨interval⟩': EXACT}),
    ('phase', on_the_diagonal('phase(i, 8)'), {'n': ['2', '3']}, {}, {'diagonal⟨phase⟩': EXACT}),
    ('comparator', on_the_diagonal('((i + 1) / 2^n)'), {'n': ['2', '3']}, {}, {'diagonal⟨comparator⟩': EXACT}),
    ('phase polynomial', PHASE_POLYNOMIAL.read_text(), {'n': ['2', '3']}, {}, {POLYNOMIAL: EXACT}),
    ('per-value loader', on_the_diagonal('sqrt(i + 2)'), {'n': ['2', '3']}, {}, {'per-value loader⟨diagonal⟩': BOUND}),
    ('exclusive shifts', 'param n >= 2\n[| (1/2)*([j mod 2 == 0]*[i == (j+3) mod 2^n] + '
                         '[j mod 2 == 1]*[i == (j-3) mod 2^n]) | i,j:Qubits n |]\n', {'n': ['2']}, {},
     {'1/2 · exclusive shifts': BOUND}),
    # The constant shift ties the direct sum and the sum of tensor products, which writes the same circuit.
    ('direct sum', 'param n >= 2\ndsum a : Range 2. [| (a+1)*[i==j]+[i==(j+1) mod 2^n] | i,j:Qubits n |]\n',
     {'n': ['2']}, {}, {'((diagonal⟨table⟩ ⊗ diagonal⟨identity⟩) + (diagonal⟨identity⟩ ⊗ map': EXACT}),
    ('direct sum with index-dependent shift',
     'param n >= 2\ndsum a : Range 3. [| (a+1)*[i==j]+[i==(j+a+1) mod 2^n] | i,j:Qubits n |]\n',
     {'n': ['2']}, {}, {'⊕ a. (diagonal⟨family⟨table⟩⟩ + map': EXACT}),
    ('geometric sum', 'param n >= 1\nsum k : Range n. (1/2)^k * [| [i == (j + 1) mod 2^n] | i, j : Qubits n |]\n',
     {'n': ['2']}, {}, {'Σ⟨geometric⟩ k. map': BOUND}),
    ('rank one', corpus('L03.mb'), {'n': ['1']}, {}, {'rank one⟨uniform ⊗ uniform⟩': EXACT}),
    ('entry loader', corpus('L04.mb'), {'N': ['2']}, {}, {'((diagonal⟨comparator⟩ @ rank one': EXACT}),
    ('fourier', corpus('L07.mb'), {'N': ['2']}, {}, {'fourier⟨Z_N⟩': EXACT}),
    ('Walsh–Hadamard', corpus('L08.mb'), {'n': ['1']}, {}, {'Walsh–Hadamard⟨H⟩': EXACT}),
    ('map', corpus('L11.mb'), {'n': ['1']}, {}, {'map⟨': EXACT}),
    ('sum of loaders', corpus('L12.mb'), {'n': ['2']}, {}, {}),
    ('sum of products', corpus('L13.mb'), {'N': ['2']}, {'v': '1/2', 'w': '1/3'},
     {'((map⟨+ k⟩ @ diagonal⟨bits⟨table⟩⟩) + (diagonal': EXACT}),
    # the adjoint's high qubits are moved down onto its output: swapped where it is the circuit's last factor, left
    # where they are inside a larger product, so its one price is a bound (the counts are the circuit's own here)
    ('map with fibres', corpus('L14.mb'), {'n': ['1']}, {}, {'(map with fibres⟨x >> k, adjoint⟩ @ map⟨⊕ k⟩)': BOUND}),
    ('gather and classes', corpus('L16.mb'), {'N': ['1']}, {}, {}),
    ('compression and fused sum', corpus('L17.mb'), {}, {},
     {'compression⟨split': EXACT, '(fused sum⟨orthogonal⟩': EXACT}),
    ('anchored and diagonalization', corpus('L18.mb'), {'L': ['2']}, {'t': '1/2', 'u': '1/3'}, {}),
    ('product over bits', corpus('L19.mb'), {'n': ['1']}, {'p': '1/2'}, {'product over bits⟨LCU per bit⟩': EXACT}),
    ('characters', corpus('L21.mb'), {'n': ['1']}, {}, {'characters⟨QFT⟩': EXACT}),
    ('dense', corpus('L22.mb'), {}, {}, {'dense⟨σ₁⟩': EXACT, '(-2 · (rank one⟨table ⊗ uniform⟩': EXACT}),
    ('scaled sum of maps', corpus('L23.mb'), {'N': ['2']}, {}, {'(-1 · (map⟨+ k⟩ + map⟨− k⟩) + 2 · diagonal': EXACT}),
    ('Walsh sum', corpus('L32.mb'), {'n': ['1']}, {}, {'diagonal⟨Walsh sum⟩': EXACT}),
    # a gauge field's hopping (tests/test_anchored_gauge.py): the anchored family's dense window, a bound (equal to its
    # circuit at N = 2 to 4), beside an entry loader whose bound is strict (R 256 counted, 32 written at N = 2)
    ('anchored, dense window', gauge_program(), {'N': ['2', '3']}, {'x': '5/2'}, {'anchored⟨dense window⟩': BOUND}),
    ('coupled', (ROOT / 'tests' / 'programs' / 'coupling' / 'permuted-moments.mb').read_text(), {}, {'omega': '1/2'},
     {'coupled⟨': EXACT}),
]


@pytest.mark.parametrize('case, source, targets, consts, earned', BY_CIRCUIT, ids=[c[0] for c in BY_CIRCUIT])
def test_each_written_circuit_agrees_with_its_members_claim(case, source, targets, consts, earned):
    core = core_mlir.program(marble.check_source(source))
    text, _, _ = compiler.simulate_columns(core, targets, consts, [0], frontier='⟨')
    report = json.loads(text)
    frontier = report['frontier']
    compared = 0
    for circuit in report['circuits']:
        if circuit.get('refusal'):
            continue
        member = frontier[member_place(circuit['headline'], frontier)]
        k = circuit['target']
        assert not count_differences(member, k, circuit, claims(member)[k]), (case, member['realization'], claims(member)[k],
                                                                    count_differences(member, k, circuit, claims(member)[k]))
        compared += 1
    assert compared > 0, case
    for member in frontier:
        known = [c for k, c in enumerate(claims(member)) if counts(member, k) is not None]
        if any(name in member['realization'] for name in ALWAYS_BOUNDS):
            assert set(known) <= {BOUND}, (case, member['realization'], claims(member))
    for beginning, claim in earned.items():
        about = [m for m in frontier if m['realization'].startswith(beginning)]
        assert about, (case, beginning, [m['realization'] for m in frontier])
        for member in about:
            assert set(claims(member)) == {claim}, (case, member['realization'], claims(member))
