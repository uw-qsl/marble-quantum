"""Seeded numeric variants checked against their matrix, every circuit and the readable reduced programs."""
import collections
import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import expected_failures as E
import frontier_soundness as F
import variant_campaign as C
import variant_soundness as S

LONG = os.environ.get('MARBLE_LONG') == '1'
PLAN = C.plan()
CONSTRUCTIONS = C.construction_universe()


def test_each_construction_and_rule_has_a_witness_for_each_numeric_kind():
    assert len(CONSTRUCTIONS) == len(set(CONSTRUCTIONS))
    subjects = S.subjects() | {S.CONSTRUCTION: CONSTRUCTIONS}
    want = {(scope, name, kind) for scope, names in subjects.items() for name in names for kind in S.V.KINDS}
    found = [w.cell for rows in PLAN.values() for w in rows]
    assert collections.Counter(found) == collections.Counter(want)
    for rows in PLAN.values():
        assert all(not w.isolated or w.scope == S.REDUCTION for w in rows)


@pytest.mark.parametrize('base', sorted(PLAN), ids=str)
def test_generated_variants_have_sound_results_and_cover_their_examples(base):
    results = list(C.planned_results(base, PLAN[base], LONG))
    assert results
    reported = set().union(*(S.constructions(result.observed.report) for result in results))
    assert not (reported - set(CONSTRUCTIONS))
    assert not (errors := C.witness_failures(PLAN[base], results)), '\n'.join(errors)
    assert not (difference := C.fault_differences(base, results, LONG)), difference


def test_a_zero_complement_still_has_sound_numeric_variants():
    base = Path('tests/programs/stress/J/J2.mb')
    points, variants, consts = S.base_family(base)
    results = [S.check_variant(base, variant, point, consts, ())
               for variant in variants if variant.edit == 'result'
               for point in points if LONG or point == points[0]]
    assert {result.variant.kind for result in results} == set(S.V.KINDS)
    assert all(result.observed.status == 'compiled' for result in results)
    assert not (difference := C.fault_differences(base, results, LONG)), difference


# The nine placements of AW08c.mb that witnessed the family loader until full ties were broken by the circuit's
# structural content: at N = 1 the loader and the table diagonal times the rank-one product tie on alpha, T, R, qubits
# and gates, and the second is now published. The loader's witnesses moved to other edits of AW08c.mb and to
# comprehension_rebinds_family.mb; the placements keep their values checked here.
DISPLACED_FAMILY_PLACEMENTS = (('complex', 'literal'), ('complex+rational', 'result'), ('negative', 'all'),
                               ('rational', 'literal'), ('real', 'literal'), ('real+complex', 'result'),
                               ('real+zero', 'result'), ('zero', 'all'), ('zero+rational', 'result'))


@pytest.mark.parametrize('kind, edit', DISPLACED_FAMILY_PLACEMENTS)
def test_placements_that_left_the_family_loader_keep_sound_values(kind, edit):
    base = Path('tests/programs/worked/AW08c.mb')
    points, variants, consts = S.base_family(base)
    [variant] = [v for v in variants if (v.kind, v.edit) == (kind, edit)]
    results = [S.check_variant(base, variant, point, consts) for point in (points if LONG else points[:1])]
    for result in results:
        observed = result.observed
        assert observed.status == 'compiled', observed.message
        assert observed.compared == observed.members and not observed.unchecked, observed.unchecked
    assert not (difference := C.fault_differences(base, results, LONG)), difference


def test_every_generated_fault_row_names_a_fault_and_a_base_in_the_suite():
    known = {row['fault'] for row in E.read_rows(E.LEDGERS / 'faults.tsv')}
    rows = E.read_rows(C.FAULTS)
    assert all(row['fault'] in known and Path(row['base']) in PLAN for row in rows)


def test_numeric_sites_preserve_index_and_register_uses():
    source = """param n >= 3
const a
def fixed = 1
def width = 2
table shift : Range 2 -> Index = (0, 1)
table weight : Range width -> Value = (1.5, 2)
[| a * weight[j mod 2] * (fixed + width + 2) * [i == (j + shift[fixed]) mod n] | i, j : Range n |]
"""
    prog = F.marble.check_source(source)
    values = {'a': Fraction(1, 2)}
    family = S.V.family(source, prog, '<program>', S.SEED)
    assert {v.kind for v in family} == set(S.V.KINDS)
    assert family == S.V.family(source, prog, '<program>', S.SEED)
    assert family != S.V.family(source, prog, '<program>', S.SEED + 1)
    want = F.marble.evaluate_with_doubles(prog, {'n': 3}, values).matrix
    for variant in family:
        changed = F.marble.check_source(variant.source)
        got = F.marble.evaluate_with_doubles(changed, {'n': 3}, values).matrix
        assert got.shape == want.shape
        assert ((got == 0) | (want != 0)).all()
        assert 'def fixed = 1' in variant.source and 'def width = 2' in variant.source
        assert 'table shift : Range 2 -> Index = (0, 1)' in variant.source
    assert any('im' in v.source or 'phase(1, 4)' in v.source for v in family if v.kind == 'complex')
    assert any('1/3' in v.source or '3/7' in v.source for v in family if v.kind == 'rational')


def test_complex_pair_contains_a_conjugation_sensitive_product():
    source = """table u : Range 2 -> Value = (1, 2)
table v : Range 2 -> Value = (1, 3)
[| u[i] | i : Range 2 |] @ ([| v[j] | j : Range 2 |])'
"""
    prog = F.marble.check_source(source)
    pair = next(v for v in S.V.family(source, prog, '<program>', S.SEED) if v.edit == 'pair')
    # Two columns with a nonreal entry at the same index. Reading each expression alone lets the
    # front end evaluate its entries independently of the product and its adjoint.
    declarations = pair.source[:pair.source.index('[|')]
    columns = [F.marble.evaluate_with_doubles(F.marble.check_source(
        f'{declarations}[| {name}[i] | i : Range 2 |]'), {}).matrix[:, 0] for name in ('u', 'v')]
    assert all(np.any(column.imag) and np.any(column.real) for column in columns)
    assert abs(np.dot(*columns) - np.vdot(*columns)) > 0
    assert not S.check_variant(Path('pair.mb'), pair, {}, {}).observed.findings


@pytest.mark.parametrize('source,points', [
    ('param n >= 6\n[| [i==j] | i,j : Range n |]', [{'n': 6}, {'n': 7}, {'n': 8}]),
    ('param n,m\n[| [i==j] | i,j : Range (n-m) |]', [{'n': 1, 'm': 0}, {'n': 2, 'm': 0}, {'n': 2, 'm': 1},
                                                     {'n': 3, 'm': 0}]),
    ('param n >= 1\n[| [i==j] | i,j : Qubits n |]', [{'n': 1}, {'n': 2}, {'n': 3}]),
])
def test_sizes_include_minima_next_two_and_non_power_when_available(source, points):
    assert S.sizes(F.marble.check_source(source)) == points


def test_stars_begin_beyond_the_dense_denotation():
    base = Path('tests/int64_limits/stars-lanes-reduced.mb')
    prog = F.marble.check_file(base)
    least, *_ = S.sizes(prog)
    with pytest.raises(F.MarbleError) as error:
        F.marble.evaluate_with_doubles(prog, least)
    assert error.value.code == 'too-large'
    report, _, diagnostics, failed = F.compiler.compile(F.core_mlir.program(prog), S.targets(least), lower=False)
    assert not failed, diagnostics
    assert 'stars' in S.constructions(json.loads(report))


@pytest.mark.parametrize('field', ('t', 'r', 'qubits', 'gates'))
@pytest.mark.parametrize('difference', (-1, 1))
def test_exact_claim_requires_each_count(field, difference):
    written = {key: 2 for key in ('t', 'r', 'qubits', 'gates')}
    claim = {key: {'at': [str(value)]} for key, value in written.items()}
    assert not F.count_differences(claim, 0, written, 'exact')
    assert F.count_differences(claim, 0, written | {field: written[field] + difference}, 'exact')


def test_upper_claim_bounds_combined_cost_and_each_space_and_gate_count():
    claim = {key: {'at': ['2']} for key in ('t', 'r', 'qubits', 'gates')}
    written = {'t': 3, 'r': 1, 'qubits': 2, 'gates': 2}
    assert not F.count_differences(claim, 0, written, 'upper bounds')
    for field in ('t', 'r', 'qubits', 'gates'):
        assert F.count_differences(claim, 0, written | {field: written[field] + 1}, 'upper bounds')


def test_realization_keys_keep_routes_and_combinators():
    from variant_realizations import keys

    members = [
        {'parts': ['+', 'Σ', '@', '⊗', '·', '⊕', 'blocks', 'coupled', 'diagonal', 'entry loader', 'fused sum', 'anchored'],
         'realization': '(Σ⟨geometric⟩ t. (2 · diagonal⟨comparator⟩ @ entry loader⟨table⟩) + '
                        'Σ t. ⊕ j. #1=(blocks⟨Schur, A = 1.5, shared⟩(piece: '
                        'fused sum⟨orthogonal⟩ serves (0, 0)) ⊗ anchored⟨dense window, reindexed⟩ ⊗ '
                        'coupled⟨3 × 3, A ≥ σ₁⟩(entry loader⟨diagonal⟨low bits⟨table⟩⟩⟩)))'},
        {'parts': ['Σ', 'diagonal', 'fused sum', 'blocks'],
         'realization': 'Σ⟨interval⟩ t. blocks⟨Schur, A = 7.0, low⟩((0, 1): diagonal⟨mod 3⟨table⟩⟩, '
                        '(1, 0): fused sum⟨A ≥ σ₁⟩)'},
    ]
    assert keys(members[0]) == {
        'matrix product', 'Kronecker product', 'sum', 'direct sum', 'scale', 'family sum',
        'family sum⟨geometric⟩', 'blocks⟨Schur, shared⟩', 'coupled', 'diagonal⟨comparator⟩',
        'entry loader⟨table⟩', 'entry loader⟨diagonal⟩', 'fused sum⟨orthogonal⟩', 'anchored⟨dense window, reindexed⟩',
    }
    assert keys(members[1]) == {'family sum⟨interval⟩', 'blocks⟨Schur, low⟩', 'diagonal⟨mod⟩', 'fused sum⟨σ₁⟩'}


def test_complex_fused_sum_reaches_the_conjugation_sensitive_norm():
    base = Path('tests/route_cases/fused_orthogonal/complex-columns.mb')
    points, variants, consts = S.base_family(base)
    variant = next(v for v in variants if (v.kind, v.edit) == ('complex', 'result'))
    result = S.check_variant(base, variant, points[0], consts)
    assert not result.observed.findings
    assert 'fused sum⟨orthogonal⟩' in result.covered[S.CONSTRUCTION]

    program = F.marble.check_source(variant.source, str(base), path=base)
    matrix = F.marble.evaluate_with_doubles(program, points[0], consts).matrix
    # The columns have disjoint support. A common column phase leaves both squared-norm magnitudes unchanged.
    sigma = np.linalg.norm(matrix, ord=2)
    bilinear_max = np.sqrt(np.max(np.abs(np.sum(matrix * matrix, axis=0))))
    assert bilinear_max < sigma


def test_coupling_nonselection_examples_have_nonreal_entries():
    examples = [(base, row) for base, rows in PLAN.items() for row in rows
                if row.scope == S.CONSTRUCTION and row.name == 'coupled' and row.reason]
    for base, row in examples:
        points, variants, consts = S.base_family(base)
        variant = next(v for v in variants if (v.kind, v.edit) == (row.kind, row.edit))
        prog = F.marble.check_source(variant.source, str(base), path=base)
        matrix = F.marble.evaluate_with_doubles(prog, points[0], consts).matrix
        assert np.any(matrix.imag), row
