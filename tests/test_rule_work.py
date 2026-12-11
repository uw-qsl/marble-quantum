"""Count rewrite work and preserve completed frontier results under a work budget."""
import json
import re
from fractions import Fraction
from math import ceil
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir
import growth_targets
from growth_targets import slope
from simulated import applied, report
import work_measure


PARTS = (4, 8, 16, 32, 64)
LINEAR_SLOPE_SLACK = 0.22


def assert_linear_work(sizes, work):
    # Allow modest fixed and integer-meter effects on the upper rungs.
    assert all(value > 0 for value in work), (sizes, work)
    upper = list(zip(sizes, work, strict=True))[len(sizes) // 2:]
    assert slope(upper) <= 1 + LINEAR_SLOPE_SLACK, (sizes, work)


def entry(body, extent='Range N'):
    return f'[| {body} | i, j : {extent} |]'


def only(rule):
    return [name for name in compiler.exploration_rule_names() if name != rule]


def exploration_finished(result):
    return 'explorationStopped' not in result and not result.get('explorationNotFinished')


def indicator_product(parts):
    rows = ' + '.join(f'[i == {j}]' for j in range(parts))
    columns = ' + '.join(f'[j == {j}]' for j in range(parts))
    return 'param N >= 2\n' + entry(f'({rows}) * ({columns})')


def without_formula_text(frontier):
    """A frontier with its formulas' texts left out and their values at the size kept: a formula's terms are written
    in the order the compilation made them, which a stopped attempt changes (MARBLE claims no canonical form)."""
    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k != 'expression'}
        return [strip(v) for v in value] if isinstance(value, list) else value
    return strip(frontier)


def full_result_at(source, target, disabled, steps):
    """Whether the program compiles at `steps` of compilation work with nothing stopped and the frontier it has
    without a budget."""
    try:
        cut = report(source, target, without=disabled, budget=math.Budget(compilation_steps=steps))
    except compiler.CompilerError:
        return False
    return exploration_finished(cut) and not cut['selectionNotFinished'] and \
        cut['frontier'] == report(source, target, without=disabled)['frontier']


def work_bound(result):
    """Decision 120's measure of a compilation: the classes, the labels their frontiers keep, and the pairs the binary
    joins of those frontiers visit (work.joinPairs)."""
    work = result['work']
    return work['classes'] + work['labels'] + work['joinPairs']


def test_scale_split_work_grows_linearly_to_the_full_result():
    """Scale split has no additive bound to stop at (linear work, never a cut): the 16-part product compiles to its full
    frontier at the 8-part product's least such budget grown as the parts grow from the one to the other, or as the
    measure of classes, labels and join pairs does where that grows faster (with the slope slack), a budget derived
    from the programs, not one measured on a build. The measure holds a part that does not grow (the classes every
    product has), so alone it asks for less than linear work; the pairs a sum's joins visit can grow faster than its
    parts, and work that grows with them is tested against the measure."""
    disabled = only('scale split')
    eight = report(indicator_product(8), {'N': 8}, without=disabled)
    sixteen = report(indicator_product(16), {'N': 16}, without=disabled)
    low, high = 1, eight['work']['steps'] + 10
    while low + 1 < high:
        middle = (low + high) // 2
        low, high = (low, middle) if full_result_at(indicator_product(8), {'N': 8}, disabled, middle) else (middle, high)
    growth = max(Fraction(16, 8), Fraction(work_bound(sixteen), work_bound(eight)))
    allowed = ceil(high * growth * 2 ** LINEAR_SLOPE_SLACK)
    assert full_result_at(indicator_product(16), {'N': 16}, disabled, allowed), (high, allowed)
    assert len(sixteen['frontier']) == 4
    assert sixteen['work']['classes'] <= 2 * eight['work']['classes'], (eight['work'], sixteen['work'])  # linear in k


def stopped_by_attempt_steps(cut):
    """Whether the report says that the attempt budget stopped work: exploration, or a selection attempt."""
    return not exploration_finished(cut) or any(entry['reason'] == 'attempt_steps'
                                                for entry in cut['selectionNotFinished'])


def same_frontier(cut, full):
    """Whether two frontiers are equal: as written where no selection attempt was stopped, by value where one was (a
    stopped attempt changes the order a formula's terms are written in: without_formula_text)."""
    if cut['selectionNotFinished']:
        return without_formula_text(cut['frontier']) == without_formula_text(full['frontier'])
    return cut['frontier'] == full['frontier']


def test_scale_split_disjoint_sides_check_only_linear_work():
    """Scale split's attempts, with their check that the sides are disjoint, cost work linear in the parts: the
    16-part product's least attempt budget at which saturation finishes with the whole frontier, grown linearly (with
    the slope slack), finishes the 32- and 64-part products with theirs. Selection's candidates run under the same
    attempt budget and may need more of it than scale split's attempts do, so a budget that lets saturation finish may
    stop a candidate and lose its result: the report then says so, and no result is lost unreported."""
    disabled = only('scale split')
    upper = PARTS[len(PARTS) // 2:]
    first = upper[0]
    source = indicator_product(first)
    target = {'N': first}
    expected = report(source, target, without=disabled)
    assert exploration_finished(expected)
    low, high = 0, min(math.Budget().attempt_steps, expected['work']['steps'])
    while low + 1 < high:
        middle = (low + high) // 2
        cut = report(source, target, without=disabled, budget=math.Budget(attempt_steps=middle))
        whole = exploration_finished(cut) and \
            without_formula_text(cut['frontier']) == without_formula_text(expected['frontier'])
        assert whole or stopped_by_attempt_steps(cut), (middle, cut['frontier'], cut['selectionNotFinished'])
        low, high = (low, middle) if whole else (middle, high)

    for parts in upper[1:]:
        source = indicator_product(parts)
        target = {'N': parts}
        # A cut at this budget proves that the slope from the first upper rung exceeds the bound.
        allowed = ceil(high * (parts / first) ** (1 + LINEAR_SLOPE_SLACK))
        cut = report(source, target, without=disabled, budget=math.Budget(attempt_steps=allowed))
        assert exploration_finished(cut), (first, high, parts, allowed)
        assert same_frontier(cut, report(source, target, without=disabled)), (first, high, parts, allowed)


def test_the_join_term_counts_the_pairs_the_binary_joins_visit():
    """Decision 120's join term (the report's work.joinPairs): an n-ary node joins its children two at a time, so the
    term is the sum of those joins' input products, not the product of all its children's frontiers (2^k and more for a
    sum of k parts of two results each): polynomial in the parts, below that product."""
    disabled = only('scale split')
    points = [(parts, report(indicator_product(parts), {'N': parts}, without=disabled)['work']['joinPairs'])
              for parts in PARTS]
    assert all(pairs > 0 for _, pairs in points), points
    assert all(pairs < 2 ** parts for parts, pairs in points if parts >= 16), points
    assert growth_targets.order(points) <= 2, points


def count_operands(text, operation):
    return sum(len(re.findall(r'%[\w.]+', line.split(' : ', 1)[0].split('=', 1)[1]))
               for line in text.splitlines() if f'= marble.{operation} ' in line)


def distribution(parts, operation):
    decls = ''.join(f'def A{j} = {entry(f"(i + {j + 1}) * [i <= j]", "Range 2")}\n'
                    for j in range(parts))
    names = [f'A{j}' for j in range(parts)]
    return decls + operation.join(names + ['(' + ' + '.join(names) + ')'])


def selector(parts):
    triangular = entry('[i <= j]', 'Range 2')
    factors = [f'({entry(f"(i + {j + 1} + t) * [i <= j]", "Range 2")} @ {triangular})'
               for j in range(parts)]
    return 'dsum t : Range 2. (' + ' kron '.join(factors) + ')'


@pytest.mark.parametrize(('rule', 'source', 'operation'), [
    ('matrix distribution', lambda parts: distribution(parts, ' @ '), 'matmul'),
    ('matrix distribution', lambda parts: distribution(parts, ' kron '), 'kron'),
    ('selector pushing', selector, 'kron'),
])
def test_a_writer_shares_repeated_operands(rule, source, operation):
    operands = []
    for parts in PARTS:
        written, applications = applied(source(parts), rule)
        assert applications == 1
        operands.append(count_operands(written, operation))
    assert_linear_work(PARTS, operands)


def shared_products(depth):
    declarations = '''def U = [| [i <= j] | i, j : Range 2 |]
def L = [| [i > j] | i, j : Range 2 |]
def M = [| [i.1 < j.1] + [i.2 == j.2] | i, j : Range 2 * Range 2 |]
def P0 = M @ (U kron L)
def Q0 = (L kron U) @ M
'''
    return declarations + ''.join(
        f'def P{i} = P{i-1} @ P{i-1}\ndef Q{i} = Q{i-1} @ Q{i-1}\n' for i in range(1, depth + 1)
    ) + f'P{depth} @ Q{depth}'


def test_interchange_leaves_untouched_shared_products_in_place():
    operations, operands = [], []
    for depth in (2, 4, 8, 16, 30):
        core = core_mlir.program(marble.check_source(shared_products(depth)))
        written, applications = compiler.apply_rule(core, 'interchange')
        assert applications == 1
        operations.append(core.count(' = marble.'))
        operands.append(count_operands(written, 'matmul'))
        # Catch exponential output before asking the baseline to write billions of operands.
        if len(operations) == 3:
            assert operands[-1] * operations[-2] <= 2 * operands[-2] * operations[-1], (operations, operands)
    assert_linear_work(operations, operands)


def test_side_cut_shares_one_sided_products():
    steps = []
    for parts in PARTS:
        product = ' * '.join(f'(i + {j + 1})' for j in range(parts))
        source = 'param N >= 2\n' + entry(f'phase(j + {product}, N)')
        guarded = report(source, {'N': 4}, without=compiler.exploration_rule_names())
        enabled = report(source, {'N': 4}, without=only('side cut'))
        assert exploration_finished(enabled)
        assert enabled['trace']['explorationRules']['side cut'] > 0
        steps.append(work_measure.work(enabled) - work_measure.work(guarded))
    assert_linear_work(PARTS, steps)


@pytest.mark.parametrize('size', [0, 1])
def test_carleman_keeps_its_frontier_and_circuits_at_the_same_budget(size):
    source = Path(__file__).resolve().parents[1] / 'eval/programs/lbm_d3q27_carleman.mb'
    core = core_mlir.program(marble.check_file(source))
    budget = math.Budget(compilation_steps=300_000)

    def compile_with(disabled):
        text, files, _, failed = compiler.compile(core, {'n': [str(size)]}, {'tau': '1'}, lower=True,
                                                  without_rules=disabled, budget=budget)
        out = json.loads(text)
        assert not failed
        assert exploration_finished(out)
        assert (out['trace']['explorationRules']['early split'] > 0) == ('early split' not in disabled)
        assert len(out['frontier']) == 2
        assert files
        return out['frontier'], out['circuits'], files

    control = compile_with(['early split'])
    assert compile_with([]) == control


def test_a_selector_combines_the_entries_of_grouped_identity_factors():
    source = Path(__file__).resolve().parent / 'programs/normalize/V37.mb'
    core = core_mlir.program(marble.check_file(source))
    normalized = compiler.normalize(core, {})
    assert 'marble.dsum' not in normalized
    assert 'marble.matmul' in normalized
