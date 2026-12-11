"""One matrix, several spellings, one cost: the eval's Schwinger ring must reach one α however its program is written. Each spelling here is compiled at a size and its least-α
circuit simulated, every column against the denotation, and the spellings of one matrix must reach the same α:

- a digit raised or lowered at a fixed position, [i = j - d·B + ((d + c) mod b)·B] with d = (j div B) mod b: a
  permutation, α = 1 (it must not fall to the per-value loader, α = 4^N, at any digit);
- the flips of a hop written as (1 << r) + (1 << s) as well as (1 << r) xor (1 << s): the same number when r ≠ s (the
  sum must not fall back where the exclusive-or does not), and never read so when r = s (then the sum carries);
- a neighbour (r + 1) mod N read where r < N - 1, where it is r + 1 (it must not fall back);
- the ring of links, each spelling of its closing link.

Run against a build of the extension with MARBLE_NATIVE=<build>/bindings/_native*.so (conftest)."""
import json
from fractions import Fraction

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum import limits
from marble_quantum._native import compiler
from marble_quantum.semantics import denotation_matrix
from marble_quantum.syntax import core_mlir

RAISE = '''def link(e, r) = (e div {b}^r) mod {b}
def raise(e, r) = e - link(e, r) * {b}^r + ((link(e, r) + {c}) mod {b}) * {b}^r
'''


@pytest.fixture(autouse=True)
def denser(monkeypatch):
    """The denotation of a 2^9-row matrix: its guard raised for these tests only."""
    monkeypatch.setattr(limits, 'MAX_DIM', 2 ** 9)
    monkeypatch.setattr(denotation_matrix, 'MAX_DIM', 2 ** 9)


def headline(text: str, sizes: dict, consts: dict) -> dict:
    """The least-α member of the report at `sizes`: its α and whether it is efficient."""
    core = core_mlir.program(marble.check_source(text))
    report = json.loads(compiler.compile(core, {k: [str(v)] for k, v in sizes.items()}, consts, False, False, False)[0])
    least = min(report['frontier'], key=lambda m: float(m['alpha']['decimal'][0]))
    return {'alpha': float(least['alpha']['decimal'][0]), 'efficient': least['efficient']}


def simulated(text: str, sizes: dict, consts: dict) -> None:
    """The headline circuit, every column, against the denotation: α times its block is the matrix."""
    checked = marble.check_source(text)
    want = np.asarray(marble.evaluate_with_doubles(checked, sizes, {k: Fraction(v) for k, v in consts.items()}).matrix,
                      dtype=complex)
    core = core_mlir.program(checked)
    report, runs, _ = compiler.simulate_columns(core, {k: [str(v)] for k, v in sizes.items()}, consts,
                                               list(range(want.shape[1])))[:3]
    rows, cols, nonzeros, error, _ = runs[0]
    assert not error, error
    alpha = float(json.loads(report)['frontier'][0]['alpha']['decimal'][0])
    got = np.zeros(want.shape, dtype=complex)
    for col, nz in enumerate(nonzeros):
        for r, a in nz:
            got[r, col] = alpha * a
    assert np.abs(got - want).max() < 1e-8


def digit(b: int, c: int, at: str) -> str:
    return f'param N >= 3\n{RAISE.format(b=b, c=c)}[| [i == raise(j, {at})] | i, j : Range ({b}^N) |]\n'


@pytest.mark.parametrize('b', [2, 4, 8])
@pytest.mark.parametrize('c', [1, -1])
@pytest.mark.parametrize('at', ['0', '1', 'N - 1', 'N - 2'])
def test_a_digit_moved_at_a_fixed_position_is_a_permutation(b, c, at):
    text = digit(b, c % b, at)
    head = headline(text, {'N': 5}, {})
    assert head == {'alpha': 1.0, 'efficient': True}
    simulated(text, {'N': 3}, {})


def hop(mask: str, second: str, over: str = 'Range (N - 1)') -> str:
    return f'''param N >= 3
const x
{RAISE.format(b=4, c=1)}def lower(e, r) = e - link(e, r) * 4^r + ((link(e, r) + 3) mod 4) * 4^r
[| sum r : {over}.
     x * [i.1 == j.1 xor ({mask})]
       * ([bit(j.1, r) == 0 and bit(j.1, {second}) == 1] * [i.2 == raise(j.2, r)]
          + [bit(j.1, r) == 1 and bit(j.1, {second}) == 0] * [i.2 == lower(j.2, r)])
   | i, j : Qubits N * Range (4^N) |]
'''


OPEN = [('3 << r', 'r + 1'), ('(1 << r) xor (1 << (r + 1))', 'r + 1'), ('(1 << r) + (1 << (r + 1))', 'r + 1'),
        ('(1 << (r + 1)) + (1 << r)', 'r + 1'), ('3 << r', '(r + 1) mod N'),
        ('(1 << r) + (1 << (r + 1))', '(r + 1) mod N')]


@pytest.mark.parametrize('mask, second', OPEN)
def test_each_spelling_of_the_open_chain_costs_one_link_per_hop(mask, second):
    text = hop(mask, second)
    assert headline(text, {'N': 5}, {'x': '1'}) == {'alpha': 4.0, 'efficient': True}
    simulated(text, {'N': 3}, {'x': '5/2'})


RING = [('(1 << r) xor (1 << ((r + 1) mod N))', '(r + 1) mod N'),
        ('(1 << r) + (1 << ((r + 1) mod N))', '(r + 1) mod N')]


@pytest.mark.parametrize('mask, second', RING)
def test_each_spelling_of_the_ring_costs_one_link_per_hop(mask, second):
    text = hop(mask, second, 'Range N')
    assert headline(text, {'N': 5}, {'x': '1'}) == {'alpha': 5.0, 'efficient': True}
    simulated(text, {'N': 3}, {'x': '5/2'})


def test_a_sum_of_one_bit_twice_is_no_flip_of_it():
    """(1 << r) + (1 << r) is 1 << (r + 1): two flips of bit r would cancel, a carry does not; read as the sum it is."""
    text = '''param N >= 3
[| sum r : Range (N - 1). [i == j xor ((1 << r) + (1 << r))] | i, j : Qubits N |]
'''
    simulated(text, {'N': 3}, {})


def test_the_closing_link_written_apart_is_one_link():
    """The ring as the open chain plus its closing link, the top digit raised: no fallback, one more link."""
    text = hop('3 << r', 'r + 1') + '''+ [| x * [i.1 == j.1 xor (1 + (1 << (N - 1)))]
       * ([bit(j.1, N - 1) == 0 and bit(j.1, 0) == 1] * [i.2 == raise(j.2, N - 1)]
          + [bit(j.1, N - 1) == 1 and bit(j.1, 0) == 0] * [i.2 == lower(j.2, N - 1)])
   | i, j : Qubits N * Range (4^N) |]
'''
    head = headline(text, {'N': 5}, {'x': '1'})
    assert head['efficient'] and head['alpha'] <= 6.0, head
    simulated(text, {'N': 3}, {'x': '5/2'})


# Each pair denotes the same matrix. A lower-alpha loader can coexist with the efficient
# realization, so compare the efficient members and simulate the entire frontier.
BRACKET_COMPLEMENTS = [
    ('i != j', 'i == j', '{}'),
    ('i - j != 0', 'i - j == 0', '{}'),
    ('i != j', 'i == j', '{} * (i + j)'),
    ('i != j', 'i == j', '{} * (2 * i + 3)'),
    ('not (i - j < -1 or i - j > 1)', 'i - j < -1 or i - j > 1', '{}'),
    ('not (i < j)', 'i < j', '{}'),
    ('not (i <= j)', 'i <= j', '{}'),
    ('not (i == j and i < 3)', 'i == j and i < 3', '{}'),
    ('not (not (i == j))', 'not (i == j)', '{}'),
]
REGISTERS = [('N', 'Range N', 5, 1024), ('n', 'Qubits n', 3, 10)]


def bracket_program(body, param, register):
    return marble.check_source(f'param {param} >= 1\n[| {body} | i, j : {register} |]')


def bracket_report(program, point, without=()):
    text, _, diagnostics, failed = compiler.compile(core_mlir.program(program), point, lower=False, without_rules=without)
    assert not failed, diagnostics
    return json.loads(text)


def check_every_member(program, point, matrix=None):
    from frontier_soundness import check_at
    seen = check_at(program, point, {}, matrix)
    assert seen.status == 'compiled' and not seen.findings and not seen.unchecked, seen
    assert seen.compared == seen.members > 0


@pytest.mark.parametrize('param,register,small,large', REGISTERS)
@pytest.mark.parametrize('negative,condition,context', BRACKET_COMPLEMENTS)
def test_bracket_complement_spellings(negative, condition, context, param, register, small, large):
    written, complement = [bracket_program(context.format(b), param, register)
                           for b in (f'[{negative}]', f'(1 - [{condition}])')]
    point = {param: small}
    matrix = np.asarray(marble.evaluate_with_doubles(complement, point, {}).matrix)
    for program in (written, complement):
        check_every_member(program, point, matrix)
    for size in (small, large):
        target = {param: [str(size)]}
        frontier = bracket_report(written, target)['frontier']
        efficient = [m for m in frontier if m['efficient'] and m['headline']]
        if negative == 'i != j' and context == '{}':
            extent = size if param == 'N' else 2 ** size
            assert any(float(m['alpha']['decimal'][0]) == extent for m in frontier)
        reference = [m for m in bracket_report(complement, target)['frontier'] if m['efficient'] and m['headline']]
        assert reference and efficient, (size, negative)
        assert min(float(m['alpha']['decimal'][0]) for m in efficient) <= min(
            float(m['alpha']['decimal'][0]) for m in reference)
        if size == large:
            assert any(m['realization'] == r['realization'] for m in efficient for r in reference)


@pytest.mark.parametrize('param,register,small,large', REGISTERS)
@pytest.mark.parametrize('body', ['[i - j != 0] * ((i + j) / (i - j))', '[i != j] / (i - j)'])
def test_bracket_complement_preserves_divisor_guard(body, param, register, small, large):
    program = bracket_program(body, param, register)
    check_every_member(program, {param: small})
    for size in (small, large):
        report = bracket_report(program, {param: [str(size)]})
        obligation, = report['obligations']['obligations']
        assert obligation['code'] == 'zero' and obligation['state'] == 'proved'
        assert any(m['realization'] == 'entry loader⟨per-value loader⟩' for m in report['frontier'])
        # A new candidate can displace an old one only if it covers all four frontier coordinates.
        def coordinates(member):
            return (float(member['alpha']['decimal'][0]), *(int(member[k]['at'][0]) for k in ('t', 'r', 'qubits')))

        assert report['trace']['explorationRules']['bracket complement'] > 0
        original = bracket_report(program, {param: [str(size)]}, without=['bracket complement'])
        for prior in original['frontier']:
            assert any(all(a <= b for a, b in zip(coordinates(m), coordinates(prior), strict=True))
                       and (m['efficient'] or not prior['efficient']) for m in report['frontier'])


@pytest.mark.parametrize('body,matrix', [
    ('[i == j]', np.eye(5)),
    ('if not (i == j) then 2 else 3', 2 + np.eye(5)),
    ('[not (i == i)]', np.zeros((5, 5))),
    ('sum k : {x : Range N | x != i}. [k == j]', 1 - np.eye(5)),
])
def test_bracket_complement_contexts(body, matrix):
    program = bracket_program(body, 'N', 'Range N')
    check_every_member(program, {'N': 5}, matrix)
    fired = bracket_report(program, {'N': ['5']})['trace']['explorationRules'].get('bracket complement', 0)
    if body.startswith('[i == j]'):
        assert fired == 0
    if body.startswith('if '):  # the sum 2·[not i == j] + 3·[i == j] of its branches: the complement is a factor
        assert fired > 0


# Bracket complement splits rest·[c] into rest − rest·[not c] where a bracket other than an equality is a factor of a
# comprehension, as written or as normalized (the sum below collapses to [i != j]; the third program's sum splits into
# comprehensions of one bracket each). A bracket that is no factor (a table's argument, an exponent, a factor
# under a binder that does not collapse) has no split: its complement 1 - [c] is the same bracket, one formula. A
# conditional with no branch 0 is the sum of its branches under its condition, so a bracket that is its branch is a
# factor of a summand, as in the bracket spelling [i < 2] * 3 + [i >= 2] * [i != j].
@pytest.mark.parametrize('body,entry,adds_alternative', [
    ('sum k : Range N. [k != i] * [k == j]', lambda i, j: int(i != j), True),
    ('w[[i != j]]', lambda i, j: 3 + 2 * (i != j), False),
    ('(-1)^[i != j]', lambda i, j: 1 if i == j else -1, False),
    ('if i < 2 then 3 else [i != j]', lambda i, j: 3 if i < 2 else int(i != j), True),
    ('prod k : Range 2. (1 + [k != i])', lambda i, j: 2 if i < 2 else 4, False),
    ('[not (i > j)]', lambda i, j: int(i <= j), True),
    ('[not (i >= j)]', lambda i, j: int(i < j), True),
    ('[i != j] / (2 + [i != j])', lambda i, j: (i != j) / 3, True),
    ('[i != j and j < 2]', lambda i, j: int(i != j and j < 2), True),
    ('[i != j] + 2 * [i != 1] + 4 * [j != 2]', lambda i, j: (i != j) + 2 * (i != 1) + 4 * (j != 2), True),
    ('[i == j] * (i + 1)', lambda i, j: (i + 1) * (i == j), False),
])
def test_bracket_complement_scalar_positions(body, entry, adds_alternative):
    declarations = 'table w : Range 2 -> Value = (3, 5)\n' if body.startswith('w[') else ''
    program = marble.check_source(f'param N >= 2\n{declarations}[| {body} | i, j : Range N |]')
    matrix = [[entry(i, j) for j in range(4)] for i in range(4)]
    check_every_member(program, {'N': 4}, np.array(matrix))
    adds_nodes = bracket_report(program, {'N': ['4']})['trace']['explorationRules']['bracket complement'] > 0
    assert adds_nodes == adds_alternative


def test_bracket_complement_of_a_tuple():
    program = bracket_program('[i != j]', 'N', 'Range N * Range 2')
    check_every_member(program, {'N': 4}, 1 - np.eye(8))
    assert bracket_report(program, {'N': ['4']})['trace']['explorationRules']['bracket complement'] > 0


def test_bracket_complement_in_a_reused_library_definition(tmp_path):
    (tmp_path / 'offdiagonal.mb').write_text('library offdiagonal(R)\ndef off = [| [i != j] | i, j : R |]\n')
    program = marble.check_source('param N >= 2\nuse offdiagonal(Range N)\noff @ off', lib_dirs=[tmp_path])
    check_every_member(program, {'N': 4}, 2 + np.eye(4))
    assert bracket_report(program, {'N': ['4']})['trace']['explorationRules']['bracket complement'] > 0
