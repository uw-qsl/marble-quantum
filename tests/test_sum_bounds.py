"""The sum candidates' bounds lose nothing (Selector::dominatedByBounds, SelectionBound.cpp): an LCU of two priced
parts is left unpriced only where a member of the set being built dominates its lower bounds strictly, so the frontier
with the bounds is the frontier with every candidate priced, members and numbers alike. Each evaluation program at its
first simulated size and consts (eval/expected.json), lowering off, with `bound_sums` on and off, R05's second-order
Carleman matrix and its lattice (lbm_carleman_second_order_d2q9) among them.

Where the two frontiers differ and a run thinned a class (Budget::candidates_per_class), the difference is decided
where neither thins: thinning keeps a grid of the candidates it is given, a lossy budget the report names, and the
bounds give it fewer, so under thinning the run without bounds can lose points the bounded run keeps (D1Q3 at n = 1:
the root's partial sums reach 104 candidates against 64 without the bounds, 68 with them, and the run without loses two
members), which says nothing about the bounds."""
import json

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum._native import math as native_math
from marble_quantum.syntax import core_mlir

ROOT = native_override._ROOT
LEDGER = json.loads((ROOT / 'eval' / 'expected.json').read_text())
# each evaluation program once: its first simulated size and its run's consts
EVAL = sorted({(entry['file'], json.dumps(entry['simulate'][0], sort_keys=True), json.dumps(entry['consts'], sort_keys=True))
               for run in LEDGER['runs'] if 'refused' not in run for entry in run['programs'] if entry.get('simulate')})


PER_CLASS = native_math.Budget().candidates_per_class  # the default class budget
THINNED = 'candidates_per_class'  # the reason of a thinned class's note (selectionNotFinished)


def compiled(source: str, size: dict, consts: dict, bound: bool, per_class: int | None) -> tuple[list, int, bool]:
    """Every frontier member's realization, headline, mark and numbers at the size, in the report's order; the steps;
    whether a class was thinned. α by its value (its decimal digits), not its expression: a sum's terms are written in
    the order their expressions were made, and an unpriced candidate makes fewer (12·|ω| + (3/2 + |1 − ω|)² either way
    round)."""
    core = core_mlir.program(marble.check_source(source))
    budget = None
    if per_class is not None:
        budget = native_math.Budget()
        budget.candidates_per_class = per_class
    report = json.loads(compiler.compile(core, {p: [str(v)] for p, v in size.items()}, consts, False, False, False,
                                         budget=budget, bound_sums=bound)[0])
    members = [(m['realization'], m.get('headline'), m['efficient'], m['alpha']['decimal'], m['t']['at'], m['r']['at'],
                m['qubits']['at'], m['gates']['at']) for m in report['frontier']]
    return members, report['work']['steps'], any(e['reason'] == THINNED for e in report['selectionNotFinished'])


def both(source: str, size: dict, consts: dict) -> tuple[tuple[list, int], tuple[list, int]]:
    """The members and steps with the bounds on, then off, at the default class budget; where they differ and either run
    thinned a class, both again at the budget doubled until they agree or neither thins."""
    per_class = None
    for _ in range(6):
        bounded, less, thinned = compiled(source, size, consts, True, per_class)
        every, more, thinned_too = compiled(source, size, consts, False, per_class)
        if bounded == every or not (thinned or thinned_too):
            return (bounded, less), (every, more)
        per_class = 2 * (per_class or PER_CLASS)
    pytest.fail(f'the frontiers differ and a class is still thinned at candidates_per_class = {per_class // 2}')


def frontier(path: str, size: dict, consts: dict) -> tuple[tuple[list, int], tuple[list, int]]:
    """both() for an evaluation program."""
    return both((ROOT / 'eval' / path).read_text(), size, consts)


# Every program's frontier the same; the Carleman matrix and its lattice, whose fused sums the bound was made for, in
# fewer steps, with the same 14 points.
# Elsewhere the steps may differ by a few either way: the same values are reached with
# their expressions made in another order.
@pytest.mark.parametrize('path, size, consts', EVAL, ids=[f'{p}{s}{c}' for p, s, c in EVAL])
def test_the_bounds_keep_each_evaluation_programs_frontier(path, size, consts):
    (bounded, less), (every, more) = frontier(path, *map(json.loads, (size, consts)))
    assert bounded and bounded == every
    if 'lbm_carleman_second_order_d2q9' in path:
        assert less < more and len(bounded) == 14, (less, more, len(bounded))


LBM5 = ('const ux, uy\ntype Q = Range 5\ntable cx : Q -> Index = (0, 1, 0, -1, 0)\ntable cy : Q -> Index = (0, 0, 1, 0, -1)\n'
        'table w  : Q -> Value = (1/3, 1/6, 1/6, 1/6, 1/6)\n')
# Programs outside the evaluation whose sums join a whole (the blocks, a fused sum's middles, an exclusive sum) to the
# other summands' partial sums, which othersOf bounds against the class's candidates so far: the frontier the same.
OTHERS = {
    'lbm d2q5 equilibrium': (LBM5 + '[| w[a] * (1 + 3 * (cx[a] * ux + cy[a] * uy)) | a : Q, b : Unit |]\n', {},
                             {'ux': '1/5', 'uy': '1/10'}),
    'its weight plus one': (LBM5 + '[| (w[a] + 1) * (1 + 3 * (cx[a] * ux + cy[a] * uy)) | a : Q, b : Unit |]\n', {},
                            {'ux': '1/5', 'uy': '1/10'}),
    'a family of shifted diagonals': ('param b >= 2\nsum d : Range 3. ([| [i == j] * (d + 1) * ([j < 2] + 2 * [j > 0]) '
                                      '| i, j : Qubits b |] @ [| [i == (j + d) mod 2^b] | i, j : Qubits b |])\n',
                                      {'b': 3}, {}),
    'phased shifts': ('param b >= 2\nsum t : Range 3. phase(t, 3) * [| [i == j] * (t + 2) * ([j < 2] + 2 * [j > 0]) | '
                      'i, j : Qubits b |] @ [| [i == (j + t) mod 2^b] | i, j : Qubits b |]\n', {'b': 3}, {}),
    'a birth-death chain of two regimes': ('param b >= 2\nconst lam, mu\n[| lam * [i == j + 1] + mu * [i == j - 1] * '
                                           '([j < 2^(b-1)] + 2 * [j >= 2^(b-1)]) - [i == j] * (lam * [j < 2^b - 1] + '
                                           'mu * [j > 0] * ([j < 2^(b-1)] + 2 * [j >= 2^(b-1)])) | i, j : Qubits b |]\n',
                                           {'b': 100}, {'lam': '1', 'mu': '3/2'}),
    'a mixed weight on a shift': ('param b >= 2\n[| (i + j) * ([j < 2] + 2) * [i == j + 1] | i, j : Qubits b |]\n',
                                  {'b': 3}, {}),
}


@pytest.mark.parametrize('name', sorted(OTHERS))
def test_the_bounds_keep_the_frontier_beyond_the_evaluation(name):
    (bounded, _), (every, _) = both(*OTHERS[name])
    assert bounded and bounded == every


# The D3Q27 Carleman matrix's quarter at n = 100: its root's blocks and fused sums join each whole to the
# other summands' partial sums, 18,385 LCU pairs of which most only lead to completions its blocks candidate dominates;
# bounded against the class's candidates (Selector::othersOf with them), the same 16 points in fewer steps (about 86% of the steps
# with every partial sum made).
# The bound is the tree of the other summands alone, which holds for a whole of α 0 too (lcu drops it).
def test_a_partial_sum_every_completion_of_which_is_dominated_is_not_made():
    source = (ROOT / 'eval' / 'programs' / 'lbm_d3q27_carleman_quarter.mb').read_text()
    (bounded, less), (every, more) = both(source, {'n': 100}, {})
    assert bounded == every and len(bounded) == 16
    assert less < more * 9 // 10, (less, more)


# A whole of α 0 by its form drops out of its completion (lcu): the completion is then the other summands' sum alone,
# one control shallower and a branch qubit fewer. With ω = 1, (ω − 1)·w[a]·(1 + dot(a, b)) is such a whole. Bounded as
# whole + P, the whole costing nothing at depth 1, othersOf charged P one control and one qubit too many and lost
# its points: zz40's ((2·dense⟨σ₁⟩ + 3·diagonal⟨table⟩) + diagonal⟨table⟩) at α 49/9, T 324, R 70, 14 qubits, and
# zz33's ((3·diagonal⟨interval⟩ + ω·diagonal⟨identity⟩) + diagonal⟨table⟩) at α 40/9, T 120, R 38, 21 qubits.
ZERO_WHOLE = json.loads((ROOT / 'tests' / 'programs' / 'sum-bounds' / 'zero-whole.json').read_text())


@pytest.mark.parametrize('name, point', [
    ('zz40', ('((2 · dense⟨σ₁⟩ + 3 · diagonal⟨table⟩) + diagonal⟨table⟩)', '5.444444444', '324', '70', '14')),
    ('zz33', ('((3 · diagonal⟨interval⟩ + @omega · diagonal⟨identity⟩) + diagonal⟨table⟩)', '4.444444444', '120', '38',
              '21')),
])
def test_a_zero_whole_keeps_the_points_its_completions_are(name, point):
    source = ZERO_WHOLE['header'] + ZERO_WHOLE['bodies'][name] + '\n'
    (bounded, _), (every, _) = both(source, {}, ZERO_WHOLE['consts'])
    assert bounded == every
    assert point in [(m[0], m[3][0], m[4][0], m[5][0], m[6][0]) for m in bounded], bounded


# The review's 60 random sums of the collision's pieces with that whole: each frontier the same with the bounds on and
# off.
@pytest.mark.parametrize('name', list(ZERO_WHOLE['bodies']))
def test_the_bounds_keep_the_frontier_of_a_sum_whose_whole_is_zero(name):
    source = ZERO_WHOLE['header'] + ZERO_WHOLE['bodies'][name] + '\n'
    (bounded, _), (every, _) = both(source, {}, ZERO_WHOLE['consts'])
    assert bounded and bounded == every


# Random fused-sum programs outside the evaluation (a collision-like A(a, b) = s·[a == b] + w[a]·(1 + k·Σ_j
# cj[a]·cj[b]) over random tables; their frontiers are the same with the bounds on and off: A ⊗ A by its entries, and A + C of two tables, each
# frontier the same in no more steps.
RANDOM = {
    'A ⊗ A': '''type Q = Range 4
table cp1 : Q -> Index = (2, -1, 0, -2)
table cp2 : Q -> Index = (2, 1, 2, 2)
table wp : Q -> Value = (9/2, 2, 5/4, 1/2)
def A(a, b) = 9/7 * [a == b] + wp[a] * (1 + 9/2 * (cp1[a] * cp1[b] + cp2[a] * cp2[b]))
[| A(x.1, y.1) * A(x.2, y.2) | x, y : Q * Q |]
''',
    'A + C': '''type Q = Range 8
table cp1 : Q -> Index = (2, 1, 0, -1, 0, 1, 1, 2)
table cp2 : Q -> Index = (1, 1, 2, -2, 0, 0, 1, -2)
table cp3 : Q -> Index = (1, 2, 0, 1, -1, 1, 1, -2)
table wp : Q -> Value = (5/4, 6, 4/7, 7/2, 8, 2, 8/5, 1)
def A(a, b) = 2/5 * [a == b] + wp[a] * (1 + 2 * (cp1[a] * cp1[b] + cp2[a] * cp2[b] + cp3[a] * cp3[b]))
table cq1 : Q -> Index = (2, -2, 2, 0, 0, -1, -2, 0)
table wq : Q -> Value = (8/7, 3/5, 1, 3/5, 3, 1/2, 3/2, 1)
def C(a, b) = 7/4 * [a == b] + wq[a] * (3/5 * (cq1[a] * cq1[b]))
[| A(x, y) + C(x, y) | x, y : Q |]
''',
}


@pytest.mark.parametrize('name', sorted(RANDOM))
def test_the_bounds_keep_random_fused_sums_frontiers(name):
    (bounded, less), (every, more) = both(RANDOM[name], {}, {})
    assert bounded and bounded == every
    assert less <= more, (less, more)
