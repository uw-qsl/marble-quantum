"""Exploration takes the redexes of the side cut, the bitwise
brackets, scale extraction, the diagonal factors, the scale split, the Kronecker split and image extraction at every
comprehension, independent of the waits in reduction. Each
expected matrix here is the program's meaning, written out by hand; every circuit the frontier holds for a product is
simulated against it."""
import json

import numpy as np
import pytest

import marble_quantum as marble
from boundary import needs_opt, opt, same_denotation
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir, core_mlir_read
from simulated import EXPLORATION_SIDES, side_nodes, applied, circuits_match, costs, diagonal, report

# ---- no node reads its own class


@pytest.mark.parametrize('source', [
    'param N >= 2\n[| [i == j] | i, j : Range N |]\n',
    'param N >= 2\n[| i * [i == j] | i, j : Range N |]\n',
    'param N >= 2\n[| j * [i == j] | i, j : Range N |]\n',
    'param N >= 2\n[| [i < 2] * [i == j] | i, j : Range N |]\n',
])
def test_a_diagonal_of_one_part_has_no_side_or_unfinished_attempt(source):
    """Scale extraction on it would be D = D @ I, a node reading its own class, which selection would report as a cycle."""
    out = report(source, {'N': 5})
    assert side_nodes(out) == 0
    assert not out['selectionNotFinished']
    assert applied(source, 'diagonal factors')[1] == 0
    assert applied(source, 'scale extraction')[1] == 0


@pytest.mark.parametrize('source', [
    'param N >= 2\n[| i * i * [i == j] | i, j : Range N |]\n',
    'param N >= 2\n[| (i + 1) * (1/2)^i * (i + 3) * [i == j] | i, j : Range N |]\n',
    'param N >= 2\n[| (i + 1) * j * [i == j] | i, j : Range N |]\n',
    'param N >= 2\n[| (i + 1) * [i < 3] * [i == j] | i, j : Range N |]\n',
])
def test_a_product_weight_has_no_unfinished_attempt(source):
    assert not report(source, {'N': 5})['selectionNotFinished']


@pytest.mark.parametrize(('rows', 'columns', 'splits'), [
    ('Qubits 3', 'Range 8', True),
    ('Range (4 + 4)', 'Qubits 3', True),
    ('Range 8', 'Range 8', True),
    ('Range 7', 'Range 7', False),
    ('Range 8', 'Range 4', False),
    ('Range 4 * Range 2', 'Range 8', False),
    ('Range 1', 'Range 1', False),
])
def test_bitwise_brackets_read_extent_by_value(rows, columns, splits):
    source = f'[| [(i & (i xor j)) == 0] | i : {rows}, j : {columns} |]'
    if ' * ' in rows:
        source = source.replace('(i & (i xor j))', '(i.1 & (i.1 xor j))')
    rewritten, count = applied(source, 'bitwise brackets')
    assert bool(count) == splits
    if splits:
        assert same_denotation(marble.check_source(source), core_mlir_read.read(rewritten, '<bitwise brackets>'),
                               source)


@pytest.mark.parametrize(('other', 'families'), [
    ('[(i xor j) == 0]', 2),
    ('[(i & (i xor j)) == 0]', 2),
    ('[(i xor j) == 1]', 1),
])
def test_bitwise_brackets_factor_all_zero_comparisons_in_one_application(other, families):
    source = f'param n >= 2\n[| [(i & j) == 0] * {other} * (i + 1) | i, j : Qubits n |]'
    rewritten, count = applied(source, 'bitwise brackets')
    assert count == 1 and rewritten.count('prod ') == families
    assert same_denotation(marble.check_source(source), core_mlir_read.read(rewritten, '<bitwise brackets>'), source)


# ---- the diagonal factors


def test_a_literal_power_is_that_many_factors():
    source = 'param N >= 2\n[| i^3 * [i == j] | i, j : Range N |]\n'
    _, count = applied(source, 'diagonal factors')
    assert count == 1
    head = report(source, {'N': 2 ** 100})['frontier'][0]
    assert head['efficient'] and head['realization'].count('diagonal⟨') == 3, head['realization']
    circuits_match(source, {'N': 5}, diagonal([0, 1, 8, 27, 64]))


def test_a_power_splits_by_halves():
    """So a power is log k classes: 16 copies of a factor, each side taking one, ran past any budget of time."""
    source = 'param N >= 2\n[| [i == j] * (i + 1)^16 | i, j : Range N |]\n'
    text, count = applied(source, 'diagonal factors')
    assert count == 1 and text.count('marble.matmul') == 1 and text.count('^ 8') == 2, text
    out = report(source, {'N': 4})
    assert out['work']['classes'] <= 14 and 'explorationStopped' not in out, out['work']
    assert not out.get('explorationNotFinished')
    head = out['frontier'][0]
    one = report(source.replace('^16', ''), {'N': 4})['frontier'][0]
    assert head['parts'] == ['@', 'diagonal'] and '#' in head['realization']
    assert costs(head)[:2] == (16 * costs(one)[0], 0)
    assert head['alpha']['at'] == [str(4**16)]
    four = 'param N >= 2\n[| [i == j] * (i + 1)^4 | i, j : Range N |]\n'
    circuits_match(four, {'N': 4}, diagonal([(i + 1) ** 4 for i in range(4)]))


@pytest.mark.parametrize('k', [10 ** 12, 10 ** 30])
def test_the_halves_of_a_power_stay_symbolic_even_with_a_sum_as_base(k):
    source = f'param N >= 2\n[| [i == j] * (i + 1)^{k} | i, j : Range N |]\n'
    text, count = applied(source, 'diagonal factors')
    assert count == 1 and text.count('marble.matmul') == 1 and text.count(f'^ {k // 2}') == 2, text


def test_a_power_two_splits_once_and_its_factors_do_not_split_again():
    text, count = applied('param N >= 2\n[| i^2 * [i == j] | i, j : Range N |]\n', 'diagonal factors')
    assert count == 1 and text.count('marble.matmul') == 1, text
    assert applied('param N >= 2\n[| i * [i == j] | i, j : Range N |]\n', 'diagonal factors')[1] == 0


@pytest.mark.parametrize('weights', ('(i + 1) * i^2', 'i^2 * (i + 1)', 'i * i * (i + 1)'))
def test_a_power_split_replaces_the_factor_it_matched(weights):
    source = f'param N >= 2\n[| {weights} * [i < N - 1] * [i == j] | i, j : Range N |]\n'
    text, count = applied(source, 'diagonal factors')
    assert count == 1 and text.count('marble.matmul') == 1, text
    original = marble.check_source(source)
    rewritten = core_mlir_read.read(text, '<diagonal factors>')
    same_denotation(original, rewritten, 'diagonal factors', wider=True)


def test_the_brackets_are_one_part():
    """Two predicate diagonals in a chain are kept as one part: alone they are no cheaper, and in context dearer."""
    source = 'param N >= 2\n[| [i < 3] * [i > 0] * [i == j] | i, j : Range N |]\n'
    assert applied(source, 'diagonal factors')[1] == 0
    text, count = applied('param N >= 2\n[| [i < 3] * (i + 1) * [i > 0] * [i == j] | i, j : Range N |]\n',
                          'diagonal factors')
    assert count == 1 and text.count('marble.matmul') == 1, text
    # the brackets together on one side of the product, the weight on the other
    side = next(line for line in text.splitlines() if '< 3' in line)
    assert '> 0' in side or '0 <' in side, text
    circuits_match('param N >= 2\n[| [i < 3] * (i + 1) * [i > 0] * [i == j] | i, j : Range N |]\n', {'N': 5},
                   diagonal([0, 2, 3, 0, 0]))


def test_a_factor_of_no_axis_stays_with_the_first():
    """A family's index alone is a scalar of each member, no diagonal of the register. Σ_a (a + 1)·i·(i + 2) on N = 4:
    3·i·(i + 2)."""
    source = 'param N >= 2\nsum a : Range 2. [| (a + 1) * i * (i + 2) * [i == j] | i, j : Range N |]\n'
    assert side_nodes(report(source, {'N': 4})) > 0
    circuits_match(source, {'N': 4}, diagonal([0, 9, 24, 45]))


@pytest.mark.parametrize('source,want', [
    ('i * i', [0, 1, 4, 9, 16]),
    ('(i + 1) * (1/2)^i', [1, 1, 3 / 4, 1 / 2, 5 / 16]),
    ('(-1)^i * (i + 2)', [2, -3, 4, -5, 6]),
    ('(i + 1) * (j + 1)', [1, 4, 9, 16, 25]),
    ('(2 + [i < 2]) * (i + 1)', [3, 6, 6, 8, 10]),
])
def test_a_product_diagonal_has_its_matrix(source, want):
    circuits_match(f'param N >= 2\n[| {source} * [i == j] | i, j : Range N |]\n', {'N': 5}, diagonal(want))


# ---- the scale split


def test_the_scale_split_is_a_rule_alone():
    source = 'param b >= 1\n[| [i == j] * ([j < 3] + 2 * [j > 0]) | i, j : Qubits b |]\n'
    text, count = applied(source, 'scale split')
    assert count == 1 and 'marble.add' in text, text
    assert applied('param b >= 1\n[| [i == j] * [j > 0] | i, j : Qubits b |]\n', 'scale split')[1] == 0


def test_a_split_summand_is_split_again():
    """Past one level: diag(a + (b + c)), each indicator its own diagonal, at the same matrix."""
    source = 'param b >= 1\n[| [i == j] * ([j < 3] + 2 * ([j > 0] + [j < 2])) | i, j : Qubits b |]\n'
    circuits_match(source, {'b': 2}, diagonal([3, 5, 3, 2]), frontier=' + ')


# ---- the Kronecker split's and index-map extraction's guards: each ends


def test_a_permutation_out_of_order_is_not_split():
    """Split, it is its own Π again, without end."""
    source = 'param N >= 2\n[| [i.1 == j.2] * [i.2 == j.1] | i, j : Range N * Range N |]\n'
    assert applied(source, 'Kronecker split')[1] == 0
    out = report(source, {'N': 4})
    assert side_nodes(out) == 0 and not out['selectionNotFinished']
    assert 'explorationStopped' not in out and not out.get('explorationNotFinished')
    want = np.zeros((16, 16), dtype=complex)
    for a in range(4):
        for b in range(4):
            want[4 * a + b, 4 * b + a] = 1
    circuits_match(source, {'N': 4}, want)


@pytest.mark.parametrize(('matrix', 'applies'), [
    ('[| [i == j.2] | i : Range N, j : Range 2 * Range N |]', False),
    ('[| [i == j.1] | i : Range N, j : Range N * Range 2 |]', True),
    ('[| [i < j.2] | i : Range N, j : Range 2 * Range N |]', True),
    ('[| [i.1 <= i.3] * [i == j] | i, j : Range N * Range N * Range N |]', False),
    ('[| [j.1 <= j.3] * [i == j] | i, j : Range N * Range N * Range N |]', False),
    ('[| [i.1 <= i.2] * [i == j] | i, j : Range N * Range N * Range N |]', True),
])
def test_named_kronecker_split_keeps_out_of_order_maps_and_diagonals(matrix, applies):
    _, count = applied('param N >= 2\n' + matrix, 'Kronecker split')
    assert bool(count) == applies


def test_an_index_part_is_not_extracted_from_a_map_or_a_diagonal():
    """Its pins' bare x.k would become parts: (x, E(x)) a fan-out and a middle with a free k, exponential in α."""
    for source in ('param N >= 2\n[| (i * i + 1) * [i == j] | i, j : Range N |]\n',
                   'param N >= 2\n[| [i * i == j] | i : Range N, j : Range (N * N) |]\n',
                   'param N >= 2\n[| [i == j * j] | i : Range (N * N), j : Range N |]\n'):
        assert applied(source, 'index-map extraction')[1] == 0, source


@pytest.mark.parametrize('body', ['[bit(i, 0) == j]', '[i div 2 < j]', '[i * i < j + 1]', '[parity(i) == bit(j, 0)]'])
def test_a_part_that_does_not_invert_has_no_image_side(body):
    """S would have fibres: α multiplied, and it won nowhere. Normalization takes it where it is the strategy's."""
    assert applied(f'param n >= 1\n[| {body} | i, j : Qubits n |]\n', 'image extraction')[1] == 0


@pytest.mark.parametrize('body', ['1 + [i == (j + 1) mod 2^n]', '(i + 1) * [i == (j xor 1)] + [i == (j xor 1)]',
                                  '[(i + 3) mod 2^n < j + 1]'])
def test_a_part_that_inverts_has_an_image_side(body):
    assert applied(f'param n >= 1\n[| {body} | i, j : Qubits n |]\n', 'image extraction')[1] == 1


@pytest.mark.parametrize('n', [2, 4, 8, 16])
def test_image_extraction_on_the_written_hop_and_its_complement(n):
    """Opening the bit guard shares classes with the subtraction form and retains the loader."""
    from pathlib import Path
    source = (Path(__file__).resolve().parent / 'programs' / 'corpus' / 'L12.mb').read_text()
    assert applied(source, 'image extraction')[1] == 0
    written = report(source, {'n': n}, without=['bracket complement'])
    opened = report(source, {'n': n})
    arithmetic = source.replace('[bit(j, p) != bit(j, p + 1)]', '(1 - [bit(j, p) == bit(j, p + 1)])')
    assert arithmetic != source
    explicit = report(arithmetic, {'n': n})
    assert opened['trace']['explorationRules']['bracket complement'] > 0
    assert opened['work']['classes'] <= explicit['work']['classes']
    member, = written['frontier']
    assert member['realization'] == 'Σ p. entry loader⟨per-value loader⟩'
    assert member['alpha']['at'] == [str((n - 1) * 2**n)]
    assert opened['frontier'] == written['frontier']
    assert opened['work']['steps'] <= 3 * written['work']['steps']


def test_the_register_of_a_cut_is_the_comprehensions_own_names():
    """No fresh name: alike pieces are one term. Σ_k (i + k)·(k + j) is A @ A."""
    text, count = applied('param N >= 1\n[| sum k : Range N. (i + k) * (k + j) | i, j : Range N |]\n',
                          'inner-sum product')
    assert count == 1
    assert text.count('marble.comp') == 1 and 'marble.matmul %0, %0' in text, text


@pytest.mark.parametrize('body', ['i * i', 'i * i + 1', '(i + 1) * (i + 2)'])
def test_a_swapping_register_keeps_its_matrix(body):
    """The rest reads the row's name for the new register, and the map the column's: [A(i) < j + 1] is
    ⟦[A(i) = j]⟧ @ ⟦[i < j + 1]⟧, the i of the second a value of A."""
    source = f'param N >= 2\n[| [({body}) < j + 1] | i, j : Range N |]\n'
    values = {'i * i': lambda i: i * i, 'i * i + 1': lambda i: i * i + 1, '(i + 1) * (i + 2)': lambda i: (i + 1) * (i + 2)}
    want = np.array([[values[body](i) < j + 1 for j in range(4)] for i in range(4)], dtype=complex)
    text, count = applied(source, 'index-map extraction')
    assert count == 1, text
    circuits_match(source, {'N': 4}, want)


# ---- what the sides buy


SHIFT = 'def b(i, j) = [i == (j + 1) mod N]\n'


def shift(n):
    want = np.zeros((n, n), dtype=complex)
    for j in range(n):
        want[(j + 1) % n, j] = 1
    return want


def test_a_sum_with_a_shift_reads_the_shift_out():
    """Index-map extraction before entry sum: J + S is (J + I) @ S, at fewer T and qubits than the sum of the two."""
    source = f'param N >= 2\n{SHIFT}[| 1 + b(i, j) | i, j : Range N |]\n'
    with_side = min(costs(m) for m in report(source, {'N': 2 ** 100})['frontier'] if m['efficient'])
    without = min(costs(m) for m in report(source, {'N': 2 ** 100}, without=EXPLORATION_SIDES)['frontier'] if m['efficient'])
    assert with_side[0] < without[0] and with_side[2] < without[2], (with_side, without)
    circuits_match(source, {'N': 5}, np.ones((5, 5), dtype=complex) + shift(5))


def test_two_selected_shifts_read_the_shift_out():
    source = f'param N >= 2\n{SHIFT}[| sum r : Range 2. [r == 0] * b(i, j) + [r == 1] * b(i, j) | i, j : Range N |]\n'
    circuits_match(source, {'N': 5}, 2 * shift(5))


def test_a_sum_at_two_readings_keeps_both_costs():
    """The scale split makes the nested sum of u·(1 + 3·(a + b)): fused of two rank-one summands it costs T 36, R 4,
    of three T 38, R 12; both are the frontier's to weigh."""
    source = ('const ux, uy\ntype Q = Range 5\ntable cx : Q -> Index = (0, 1, 0, -1, 0)\n'
              'table cy : Q -> Index = (0, 0, 1, 0, -1)\ntable w  : Q -> Value = (1/3, 1/6, 1/6, 1/6, 1/6)\n'
              '[| w[a] * (1 + 3 * (cx[a] * ux + cy[a] * uy)) | a : Q, b : Unit |]\n')
    consts = {'ux': '1/5', 'uy': '1/10'}
    fused = [m for m in report(source, {}, consts)['frontier'] if m['realization'].startswith('fused sum')]
    assert [costs(m) for m in fused] == [(36, 4, 5)], fused


def test_the_middle_of_an_assembly_is_found_beside_an_at_node():
    """A class with a ⊗ that gained an @ by scale extraction is still the middle L @ (Φ ⊗ k) @ R."""
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / 'eval' / 'programs' / 'fem_q4_poisson_periodic_inclusion.mb'
    # The moduli 3 and −1 (the file's are 3 and 1): of opposite signs the phases' α is the least; of one sign the field
    # is also a sum of brackets at the same α, which is the head.
    text = path.read_text()
    assert text.count('then 3 else 1)') == 1
    core = core_mlir.program(marble.check_source(text.replace('then 3 else 1)', 'then 3 else -1)'), str(path)))
    text, *_ = compiler.compile(core, {'n': ['3']}, {}, False, False, False)
    head = json.loads(text)['frontier'][0]
    assert 'phases⟨' in head['realization'] and head['efficient'], head['realization']


# ---- the guard


def test_past_the_exploration_node_limit_it_stops_and_says_so():
    """Budget::exploration_nodes bounds what an exploration rule makes; the program still compiles, and its matrix is its matrix."""
    source = 'param N >= 2\n[| (i * i + 1) * (j + 1) * (i + j) | i, j : Range N |]\n'
    free = report(source, {'N': 4})
    assert side_nodes(free) > 1 and 'explorationStopped' not in free
    assert not free.get('explorationNotFinished')
    stopped = report(source, {'N': 4}, budget=math.Budget(exploration_nodes=1))
    assert stopped['explorationStopped'] == {'limit': 'exploration_nodes'}
    assert side_nodes(stopped) < side_nodes(free)


def test_comprehension_rules_left_out_add_no_nodes():
    source = 'param N >= 2\n[| (i * i + 1) * (j + 1) * (i + j) | i, j : Range N |]\n'
    assert side_nodes(report(source, {'N': 4}, without=EXPLORATION_SIDES)) == 0


@pytest.mark.parametrize('source,value', [
    ('(i + 1) * (j + 2) * (i + j)', lambda i, j: (i + 1) * (j + 2) * (i + j)),
    ('(i * i + 1) * (i + j)', lambda i, j: (i * i + 1) * (i + j)),
    ('(i + 1) * [i <= j]', lambda i, j: (i + 1) * (i <= j)),
    ('[i * i <= j] + [j * j <= i]', lambda i, j: (i * i <= j) + (j * j <= i)),
    ('(i + 1) * (1 + [j < 2])', lambda i, j: (i + 1) * (1 + (j < 2))),
])
def test_a_side_of_a_waiting_rule_has_the_matrix(source, value):
    """Each is a comprehension whose rules wait in normalization: every product the frontier keeps is simulated."""
    want = np.array([[value(i, j) for j in range(4)] for i in range(4)], dtype=complex)
    circuits_match(f'param N >= 2\n[| {source} | i, j : Range N |]\n', {'N': 4}, want)


# ---- a period read off: phase(e mod m, m) in math::formula, (−1)^(e mod M) in math::components


@pytest.mark.parametrize('m', [1, 2, 3, 4])
def test_a_phase_of_its_own_modulus(m):
    source = 'param M >= 1\n[| [i == j] * phase((i + 2) mod M, M) | i, j : Range M |]\n'
    got = marble.evaluate_with_doubles(marble.check_source(source), {'M': m}, {}).matrix
    assert np.allclose(got, np.diag([np.exp(2j * np.pi * (i + 2) / m) for i in range(m)]))


def test_a_phase_of_modulus_zero_is_one():
    source = 'param M >= 1\n[| [i == j] * phase(i mod (M - 1), M - 1) | i, j : Range M |]\n'
    assert np.allclose(marble.evaluate_with_doubles(marble.check_source(source), {'M': 1}, {}).matrix, [[1]])


def test_a_phase_of_a_fraction_has_no_mod_to_read():
    """x mod m takes an Index: a Value is refused where it is written, so the rewrite never meets one."""
    with pytest.raises(marble.diagnostics.MarbleError, match='left operand of `mod`'):
        marble.check_source('param N >= 1\n[| [i == j] * phase((i / 2) mod 2, 2) | i, j : Range N |]\n')


def test_its_own_modulus_is_read_as_the_phase():
    source = 'param N >= 5\n[| [i == j] * phase(i mod 3, 3) | i, j : Range N |]\n'
    assert report(source, {'N': 8})['frontier'][0]['realization'] == 'diagonal⟨phase⟩'
    want = diagonal([np.exp(2j * np.pi * (i % 3) / 3) for i in range(8)])
    circuits_match(source, {'N': 8}, want, frontier='')


def test_another_modulus_is_kept():
    source = 'param N >= 1\n[| [i == j] * phase(i mod 2, 4) | i, j : Range N |]\n'
    got = marble.evaluate_with_doubles(marble.check_source(source), {'N': 4}, {}).matrix
    assert np.allclose(got, np.diag([1, 1j, 1, 1j]))


@pytest.mark.parametrize('modulus,even', [('2^n', True), ('4', True), ('3', False), ('2^n + 1', False)])
def test_a_sign_of_a_value_reduced_by_an_even_number(modulus, even):
    """Split only where M is proved even; (−1)^(x mod M) by hand either way."""
    source = f'param n >= 1\n[| [a == b] * (-1)^((a.1 + a.2) mod ({modulus})) | a, b : Qubits n * Qubits n |]\n'
    text, count = applied(source, 'exponential split')
    assert (count > 0) == even, text
    prog = marble.check_source(source)
    n = 2
    m = {'2^n': 4, '4': 4, '3': 3, '2^n + 1': 5}[modulus]
    want = np.diag([(-1) ** ((x + y) % m) for x in range(4) for y in range(4)])
    assert np.allclose(marble.evaluate_with_doubles(prog, {'n': n}, {}).matrix, want)


@needs_opt
@pytest.mark.parametrize('source', [
    'param n >= 1\n[| [a == b] * phase((a.1 + a.2) mod 2^n, 2^n) | a, b : Qubits n * Qubits n |]\n',
    'param n >= 1\n[| [a == b] * (-1)^((a.1 + a.2) mod 2^n) | a, b : Qubits n * Qubits n |]\n',
])
@pytest.mark.parametrize('passes', [['--marble-normalize=fork-check=true'], ['--marble-normalize=random-seed=1'],
                                    ['--marble-normalize=random-seed=2']])
def test_the_new_normal_forms_are_confluent(source, passes):
    prog = marble.check_source(source)
    out = opt([('p', core_mlir.program(prog))], '--marble-unfold', *passes)[0]
    assert same_denotation(prog, core_mlir_read.read(out, 'p'), 'p', wider=True) >= 2
