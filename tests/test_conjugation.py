"""A diagonal testing a shifted index compiles as S† @ T @ S (compiler/lib/Normalize/Images.cpp): the targets at their
hand-written forms' costs, and every read of the row the rule must not capture. Since Build::cut names the register by
the row itself, T's row means E(x), so a read of x.d outside E would be silently wrong: each case here read one, in each
of the ways a rule could get through, and each expected matrix is the program's meaning written out by hand."""
import functools
import itertools
import cmath

import numpy as np
import pytest

import marble_quantum as marble
from boundary import needs_opt, opt, same_denotation
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir, core_mlir_read
from simulated import applied, circuits_match, number, report, stored_dense

# ---- a diagonal testing a shifted index: S† @ T @ S, each target at its hand-written form's cost, every matrix by hand


HEAD = 'param n >= 1\ntype D = Range 3\ntype W = Qubits n * D\ntable c : D -> Index = (1, -1, 0)\n'
TRACK = (1, -1, 0)


def shifted(a, n):
    return (a[0] - TRACK[a[1]]) % 2 ** n


E = '(a.1 - c[a.2]) mod 2^n'
# name: body, entry on the diagonal at (a, n), T at n = 100 (the hand-written form's cost), R, or None
TARGETS = {
    'below half': (f'[a == b and {E} < 2^(n - 1)]', lambda a, n: shifted(a, n) < 2 ** (n - 1), 836),
    'equal to a constant': (f'[a == b and {E} == 1]', lambda a, n: shifted(a, n) == 1, 1624),
    'an interval': (f'[a == b and 1 <= {E} and {E} < 2^(n - 1)]', lambda a, n: 1 <= shifted(a, n) < 2 ** (n - 1), 1232),
    'an or': (f'[a == b and ({E} < 1 or {E} >= 2^(n - 1))]',
              lambda a, n: shifted(a, n) < 1 or shifted(a, n) >= 2 ** (n - 1), 1632),
    'a phase': (f'[a == b] * phase({E}, 2^n)', lambda a, n: np.exp(2j * np.pi * shifted(a, n) / 2 ** n), 1),
    'a sign': (f'[a == b] * (-1)^({E})', lambda a, n: (-1) ** shifted(a, n), 4),
    'a bit': (f'[a == b] * bit({E}, 0)', lambda a, n: shifted(a, n) & 1, 836),
    'the column read': ('[a == b and (b.1 - c[b.2]) mod 2^n < 2^(n - 1)]',
                        lambda a, n: shifted(a, n) < 2 ** (n - 1), 836),
    'a shift by a register': ('[a == b and (a.1 - a.2) mod 2^n < 2^(n - 1)]',
                              lambda a, n: (a[0] - a[1]) % 2 ** n < 2 ** (n - 1), 804),
    'a modulus above the extent': ('[a == b and (a.1 - c[a.2]) mod 2^(n + 1) < 2]',
                                   lambda a, n: (a[0] - TRACK[a[1]]) % 2 ** (n + 1) < 2, 1240),
    'the track read outside too': (f'[a == b and {E} < 2^(n - 1) and a.1 >= 1]',
                                   lambda a, n: shifted(a, n) < 2 ** (n - 1) and a[0] >= 1, 1236),
    'two images on one track': (f'[a == b and {E} < 2^(n - 1) and (a.1 + 1) mod 2^n < 3]',
                                lambda a, n: shifted(a, n) < 2 ** (n - 1) and (a[0] + 1) % 2 ** n < 3, 2020),
    'two images on two tracks': (f'[a == b and {E} < 2^(n - 1) and (a.2 + 1) mod 3 == 0]',
                                 lambda a, n: shifted(a, n) < 2 ** (n - 1) and (a[1] + 1) % 3 == 0, 836),
    'no modulus': ('[a == b and a.1 - c[a.2] < 2^(n - 1)]', lambda a, n: a[0] - TRACK[a[1]] < 2 ** (n - 1), 2432),
    'a bound from a table': ('[a == b and a.1 < 2^(n - 1) + c[a.2]]',
                             lambda a, n: a[0] < 2 ** (n - 1) + TRACK[a[1]], 2432),
    'two registers compared': ('[a == b and a.2 < a.1]', lambda a, n: a[1] < a[0], 2788),
    'xor': ('[a == b and a.1 xor a.2 < 2^(n - 1)]', lambda a, n: (a[0] ^ a[1]) < 2 ** (n - 1), 12),
}


@functools.cache
def conjugation_report(name):
    """The report of TARGETS[name] at n = 100 (each test below reads it)."""
    return report(f'{HEAD}[| {TARGETS[name][0]} | a, b : W |]\n', {'n': 100})


@pytest.mark.parametrize('name', TARGETS)
def test_a_diagonal_on_a_shifted_index_is_a_conjugation(name):
    body, entry, t = TARGETS[name]
    source = f'{HEAD}[| {body} | a, b : W |]\n'
    head = next(m for m in conjugation_report(name)['frontier'] if m['efficient'])
    assert head['alpha']['decimal'][0] == '1.000000000' and number(head['t']) <= t, (head['realization'], head['t'])
    for n in (1, 2):
        extents = [2 ** n, 3]
        want = stored_dense(lambda a, b: (a == b) * complex(entry(a, n)), extents)
        circuits_match(source, {'n': n}, want, frontier=' @ ')


# Selection reports no unfinished attempt that cannot change a result. Two causes keep these cases from it, each
# a strict expected failure so that the fix shows here:
# - the bracket complement's I − [P]·I reads as three blocks of one operand class with two members, and blocks tries
#   one mix of them: every mix tried gives the same frontier, but no proof drops the note yet;
# - the assembly reader takes a class with a ⊗ node whole and does not report its other product.
BLOCK_MEMBERS = {'an or', 'a modulus above the extent', 'the track read outside too', 'two images on one track',
                 'no modulus', 'a bound from a table', 'two registers compared'}
ASSEMBLY_FACTORS_UNREPORTED = {'two images on two tracks'}


def notes_case(name):
    if name in BLOCK_MEMBERS:
        return pytest.param(name, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
            "blocks reports ('block members', 'member restriction') for a restriction that changes no result: "
            'FIX-C-REDS/FINDING-block-members.md')))
    if name in ASSEMBLY_FACTORS_UNREPORTED:
        return pytest.param(name, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
            "the expected ('assembly factors', 'member restriction') is missing: an untried product in a class with a "
            '⊗ node is not reported: FIX-C-REDS/FINDING-assembly-factors.md')))
    return name


@pytest.mark.parametrize('name', [notes_case(name) for name in TARGETS])
def test_a_conjugation_reports_exactly_its_untried_alternatives(name):
    # Assembly reads the first product factorization; these classes have another product left untried.
    unfinished = name in {'a phase', 'two images on two tracks', 'no modulus', 'a bound from a table',
                          'two registers compared'}
    attempts = ['assembly factors'] if unfinished else []
    if name == 'a phase':
        # The side cut exposes more factorizations of the phase on the shifted index.
        attempts.append('assembly maps')
    assert [(e['attempt'], e['reason']) for e in conjugation_report(name)['selectionNotFinished']] == [
        (attempt, 'member restriction') for attempt in attempts]


@pytest.mark.parametrize('text,entry,t', [
    ('[a == b and (a - 1) mod 2^n < 2^(n - 1)]', lambda a, n: (a[0] - 1) % 2 ** n < 2 ** (n - 1), 784),
])
def test_a_constant_shift_on_one_register(text, entry, t):
    source = f'param n >= 1\n[| {text} | a, b : Qubits n |]\n'
    head = next(m for m in report(source, {'n': 100})['frontier'] if m['efficient'])
    assert number(head['t']) <= t
    want = stored_dense(lambda a, b: (a == b) * complex(entry(a, 2)), [4])
    circuits_match(source, {'n': 2}, want)


def test_a_modulus_of_a_parameter():
    source = ('param N >= 2\ntype D = Range 3\ntype W = Range N * D\ntable c : D -> Index = (1, -1, 0)\n'
              '[| [a == b and (a.1 - c[a.2]) mod N < 2] | a, b : W |]\n')
    head = next(m for m in report(source, {'N': 2 ** 100 + 1})['frontier'] if m['efficient'])
    assert number(head['t']) <= 4472
    want = stored_dense(lambda a, b: (a == b) * complex((a[0] - TRACK[a[1]]) % 5 < 2), [5, 3])
    circuits_match(source, {'N': 5}, want)


@pytest.mark.parametrize('composed,entry', [
    ('T @ T', lambda a, b, d: (a == b) * d(a)),
    ('T kron [| [i == j] | i, j : Range 2 |]', None),
    ('T + [| [a == b] | a, b : W |]', lambda a, b, d: (a == b) * (d(a) + 1)),
])
def test_it_is_found_inside_products_and_sums(composed, entry):
    source = f'{HEAD}def T = [| [a == b and {E} < 2^(n - 1)] | a, b : W |]\n{composed}\n'
    head = next(m for m in report(source, {'n': 100})['frontier'] if m['efficient'])
    assert 'map⟨+ c[z] mod M' in head['realization'], head['realization']
    if entry is not None:
        d = lambda a: complex(shifted(a, 2) < 2)
        circuits_match(source, {'n': 2}, stored_dense(lambda a, b: entry(a, b, d), [4, 3]))


def test_a_part_read_with_its_axis_in_one_bracket_keeps_its_matrix():
    """[E(a) < a.1]: E and a.1 in one bracket, no conjugation by E alone; a fallback, with the matrix."""
    source = f'{HEAD}[| [a == b and {E} < a.1] | a, b : W |]\n'
    want = stored_dense(lambda a, b: (a == b) * complex(shifted(a, 2) < a[0]), [4, 3])
    circuits_match(source, {'n': 2}, want, frontier='')


@pytest.mark.parametrize('body,reason', [
    ('[a == b and (a.1 - c[a.2]) mod 2^(n - 1) < 2]', 'a modulus below the extent: S is not one-to-one'),
    ('[a == b and (3 * a.1 + c[a.2]) mod 2^n < 2^(n - 1)]', 'no inverse step for a factor 3'),
    ('[a == b and (c[a.2] - a.1) mod 2^n < 2^(n - 1)]', 'the map reads no (R − y) mod M (MapSteps.cpp)'),
    ('[a == b and (a.1 - c[b.2]) mod 2^n < 2^(n - 1)]', 'the weight reads both sides: no diagonal weight'),
])
def test_what_stays_a_fallback_has_its_matrix(body, reason):
    """Recorded fallbacks: not efficient at 2^100, each exact at a small size."""
    source = f'{HEAD}[| {body} | a, b : W |]\n'
    assert not report(source, {'n': 100})['frontier'][0]['efficient'], reason
    n = 2
    expected = {
        '(a.1 - c[a.2]) mod 2^(n - 1) < 2': lambda a: (a[0] - TRACK[a[1]]) % 2 ** (n - 1) < 2,
        '(3 * a.1 + c[a.2]) mod 2^n < 2^(n - 1)': lambda a: (3 * a[0] + TRACK[a[1]]) % 2 ** n < 2 ** (n - 1),
        '(c[a.2] - a.1) mod 2^n < 2^(n - 1)': lambda a: (TRACK[a[1]] - a[0]) % 2 ** n < 2 ** (n - 1),
        '(a.1 - c[b.2]) mod 2^n < 2^(n - 1)': lambda a: (a[0] - TRACK[a[1]]) % 2 ** n < 2 ** (n - 1),
    }
    key = body[len('[a == b and '):-1]
    circuits_match(source, {'n': n}, stored_dense(lambda a, b: (a == b) * complex(expected[key](a)), [2 ** n, 3]),
                   frontier='')




@needs_opt
@pytest.mark.parametrize('name', ['below half', 'a bit', 'no modulus', 'two registers compared', 'two images on two tracks'])
@pytest.mark.parametrize('passes', [['--marble-normalize=fork-check=true'], ['--marble-normalize=random-seed=1'],
                                    ['--marble-normalize=random-seed=2']])
def test_the_pieces_of_a_conjugation_are_confluent(name, passes):
    """S†, T and S as the rule writes them, normalized by the fork check and two random orders, keep the matrix."""
    prog = marble.check_source(f'{HEAD}[| {TARGETS[name][0]} | a, b : W |]\n')
    written, count = compiler.apply_rule(core_mlir.program(prog), 'image extraction')
    assert count == 1, written
    out = opt([('p', written)], *passes)[0]
    assert same_denotation(prog, core_mlir_read.read(out, 'p'), 'p', wider=True) >= 2


# ---- a read of the row outside the part: each by hand, the rule alone and every circuit


SIDES = ('side cut', 'bitwise brackets', 'scale extraction', 'diagonal factors', 'scale split', 'Kronecker split',
         'image extraction')


def phase(e, m):
    return cmath.exp(2j * cmath.pi * e / m)


def agrees(source, sizes, extents, entry):
    """Every side alone, as exploration takes it, is the matrix `entry`; so is each circuit, with α at least σ₁."""
    prog = marble.check_source(source)
    text = core_mlir.program(prog)
    for size in sizes:
        values = {name: value for name, value in size.items()}
        rows = list(itertools.product(*[range(e) for e in extents(size)]))
        want = np.diag([complex(entry(a, size)) for a in rows])
        assert np.allclose(marble.evaluate_with_doubles(prog, values, {}).matrix, want), ('the hand matrix', size)
        for side in SIDES:
            for which in itertools.count():
                written, count = compiler.apply_rule(text, side, occurrence=which)
                if count == 0:
                    break
                got = marble.evaluate_with_doubles(core_mlir_read.read(written, 'p'), values, {}).matrix
                assert np.allclose(got, want), (side, which, size)
        stored = stored_dense(lambda a, b: (a == b) * complex(entry(a, size)), extents(size))
        parsed, _ = circuits_match(source, size, stored, frontier='⟨')
        sigma = np.linalg.norm(want, 2)
        for result in parsed['frontier']:
            assert float(result['alpha']['decimal'][0]) >= sigma * (1 - 1e-7) - 1e-7, result['realization']


def track(n):
    return [2 ** n, 3]


def track_sizes(*_):
    return [{'n': 1}, {'n': 2}]


BODIES = {
    # 2·a.1 + 1 is bare with no inverse: no taken axis saw it
    'a bare part beside E': (f'[a == b and {E} < 2^(n - 1)] * (2 * a.1 + 1)',
                             lambda a, n: (shifted(a, n) < 2 ** (n - 1)) * (2 * a[0] + 1), [0, 0, 1, 3, 3, 0]),
    # a.1 − a.2 inverts at a.1, and reads a.2, which (a.2 + 1) mod 3 inverts at
    'a part inverting at another axis, reading this one': (
        '[a == b] * (1 - [(a.2 + 1) mod 3 == 0] * [a.1 - a.2 < 1])',
        lambda a, n: 1 - ((a[1] + 1) % 3 == 0) * (a[0] - a[1] < 1), [1, 1, 0, 1, 1, 0]),
    'the same part twice, once in a comparison': ('[a == b] * (a.1 xor 1) * [a.1 - a.2 < a.1 xor 1]',
                                                  lambda a, n: (a[0] ^ 1) * (a[0] - a[1] < (a[0] ^ 1)),
                                                  [1, 1, 1, 0, 0, 0]),
    'two images in a sum': (f'[a == b] * ([(a.2 + 1) mod 3 == 0] + 2 * [{E} < 2^(n - 1)])',
                            lambda a, n: ((a[1] + 1) % 3 == 0) + 2 * (shifted(a, n) < 2 ** (n - 1)),
                            [0, 0, 3, 2, 2, 1]),
    # the body spells E otherwise than its part reads: the off-diagonal 1, at row code 0 and column code 4
    'a respelled part': ('[a == b] * [c[a.2] > (a.1 + a.2 - a.2 + 1) mod 2^n]',
                         lambda a, n: TRACK[a[1]] > (a[0] + 1) % 2 ** n, [0, 0, 0, 1, 0, 0]),
    'two images, E second': (f'[a == b and (a.2 + 1) mod 3 == 0 and {E} < 2^(n - 1)]',
                             lambda a, n: ((a[1] + 1) % 3 == 0) and shifted(a, n) < 2 ** (n - 1), [0, 0, 1, 0, 0, 0]),
    'a second image reading the first axis through a bit': (
        f'[a == b and {E} < 2^(n - 1) and (a.2 + bit(a.1, 0)) mod 3 == 0]',
        lambda a, n: (shifted(a, n) < 2 ** (n - 1)) * ((a[1] + (a[0] & 1)) % 3 == 0), [0, 0, 0, 0, 0, 0]),
    'a value of E times a bare part': (f'[a == b] * (({E}) + 1) * (2 * a.1 + 1)',
                                       lambda a, n: (shifted(a, n) + 1) * (2 * a[0] + 1), [2, 2, 1, 3, 3, 6]),
}


@pytest.mark.parametrize('name', BODIES)
def test_a_read_of_the_row_outside_the_part(name):
    body, entry, at_one = BODIES[name]
    rows = list(itertools.product(range(2), range(3)))
    assert [int(entry(a, 1)) for a in rows] == at_one, 'the lambda is not the hand list'
    agrees(f'{HEAD}[| {body} | a, b : W |]\n', track_sizes(), lambda s: track(s['n']), lambda a, s: entry(a, s['n']))


ONE = {
    # at a = 1: (−1)^(1 xor 3) · phase(3, 3) = (−1)^2 · 1 = 1, and not phase(2·(a xor 3) + 1, 3) as a wrong block gives
    'a sign and a phase of two parts': (
        'param N >= 1\n', '[a == b] * (-1)^(a xor 3) * phase(2 * a + 1, 3)', 'Range N', 'N', [1, 2, 3, 4],
        lambda a, N: (-1) ** (a ^ 3) * phase(2 * a + 1, 3)),
    'q1': ('param n >= 1\n', '[a == b] * [(a + 1) mod 2^n < 2^(n - 1)] * (2 * a + 1)', 'Qubits n', 'n', [1, 2],
           lambda a, n: ((a + 1) % 2 ** n < 2 ** (n - 1)) * (2 * a + 1)),
    'q2': ('param n >= 1\n', '[a == b] * (-1)^(a xor 2) * (2 * a + 1)', 'Range (2^n + 1)', 'n', [1, 2],
           lambda a, n: (-1) ** (a ^ 2) * (2 * a + 1)),
    'q3': ('param N >= 2\n', '[a == b] * phase((a + 1) mod N, N) * (2 * a + 1)', 'Range N', 'N', [2, 3, 4],
           lambda a, N: phase((a + 1) % N, N) * (2 * a + 1)),
    'q4': ('param n >= 1\n', '[a == b] * ((a + 1) mod 2^n) * (3 * a)', 'Qubits n', 'n', [1, 2],
           lambda a, n: ((a + 1) % 2 ** n) * 3 * a),
    # σ₁ = 5√5, at a = 2 (a wrong T gives α 3√5, below it)
    'a complex constant beside two parts': ('', '[a == b] * (2 + im) * [((a + 1) mod 3) mod 3 != 2] * (2 * a + 1)',
                                            'Range 3', None, [None],
                                            lambda a, _: (2 + 1j) * ((a + 1) % 3 != 2) * (2 * a + 1)),
}


@pytest.mark.parametrize('name', ONE)
def test_a_read_of_one_register_outside_the_part(name):
    head, body, shape, param, values, entry = ONE[name]
    source = f'{head}[| {body} | a, b : {shape} |]\n'
    extent = {'Range N': lambda v: v, 'Qubits n': lambda v: 2 ** v, 'Range (2^n + 1)': lambda v: 2 ** v + 1,
              'Range 3': lambda v: 3}[shape]
    sizes = [{param: v} if param else {} for v in values]
    agrees(source, sizes, lambda s: [extent(s.get(param))], lambda a, s: entry(a[0], s.get(param)))


def test_a_factor_of_the_column_is_read_on_the_row():
    source = 'param N >= 1\n[| [a == b] * (b xor 3) * phase(2 * b + 1, 4) | a, b : Range N |]\n'
    agrees(source, [{'N': 2}, {'N': 3}], lambda s: [s['N']], lambda a, s: (a[0] ^ 3) * phase(2 * a[0] + 1, 4))


# ---- every order of the factors, in both spellings: the part found wherever it stands


FACTORS = {
    'E and a bare part': ([f'[{E} < 2^(n - 1)]', '(2 * a.1 + 1)'],
                          lambda a, n: (shifted(a, n) < 2 ** (n - 1)) * (2 * a[0] + 1)),
    'two images': ([f'[{E} < 2^(n - 1)]', '[(a.2 + 1) mod 3 == 0]'],
                   lambda a, n: (shifted(a, n) < 2 ** (n - 1)) * ((a[1] + 1) % 3 == 0)),
    'three brackets, a stray read': ([f'[{E} < 2^(n - 1)]', '[(a.2 + 1) mod 3 == 0]', '[a.1 - a.2 < 1]'],
                                     lambda a, n: (shifted(a, n) < 2 ** (n - 1)) * ((a[1] + 1) % 3 == 0) * (a[0] - a[1] < 1)),
    'a sign, a bracket and a value': (['(-1)^(a.1 xor 1)', f'[{E} < 2^(n - 1)]', '(a.1 + a.2)'],
                                      lambda a, n: (-1) ** (a[0] ^ 1) * (shifted(a, n) < 2 ** (n - 1)) * (a[0] + a[1])),
}


def spellings(factors):
    """[a == b] before, among and after the factors, and the brackets under one `and`."""
    yield ' * '.join(['[a == b]', *factors])
    yield ' * '.join([factors[0], '[a == b]', *factors[1:]])
    yield ' * '.join([*factors, '[a == b]'])
    brackets = [f[1:-1] for f in factors if f.startswith('[')]
    others = [f for f in factors if not f.startswith('[')]
    if brackets:
        yield ' * '.join([f"[{' and '.join(['a == b', *brackets])}]", *others])
        yield ' * '.join([f"[{' and '.join([*brackets, 'a == b'])}]", *others])


@pytest.mark.parametrize('name', FACTORS)
def test_every_order_of_the_factors(name):
    factors, entry = FACTORS[name]
    want = stored_dense(lambda a, b: (a == b) * complex(entry(a, 1)), track(1))
    for order in itertools.permutations(factors):
        for body in spellings(list(order)):
            source = f'{HEAD}[| {body} | a, b : W |]\n'
            circuits_match(source, {'n': 1}, want, frontier='⟨')
            written, count = compiler.apply_rule(core_mlir.program(marble.check_source(source)), 'image extraction')
            if count:
                got = marble.evaluate_with_doubles(core_mlir_read.read(written, 'p'), {'n': 1}, {}).matrix
                rows = list(itertools.product(range(2), range(3)))
                assert np.allclose(got, np.diag([complex(entry(a, 1)) for a in rows])), body


# ---- one matrix, one cost: a spelling is not a route


@pytest.mark.parametrize('spellings', [
    ['[c[a.2] > (a.1 + a.2 - a.2 + 1) mod 2^n]', '[c[a.2] > (a.1 + 1) mod 2^n]', '[(a.1 + 1) mod 2^n < c[a.2]]',
     '[((a.1 + 1) mod 2^n) - c[a.2] < 0]'],
    [f'[{E} < 2^(n - 1)]', '[(a.1 + a.2 - a.2 - c[a.2]) mod 2^n < 2^(n - 1)]', f'[2^(n - 1) > {E}]'],
    ['[a.1 - c[a.2] < 2^(n - 1)]', '[a.1 + a.2 - a.2 - c[a.2] < 2^(n - 1)]'],
    [f'[{E} < 2^(n - 1)] * ((a.2 + 1) mod 3)', '[(a.1 + a.2 - a.2 - c[a.2]) mod 2^n < 2^(n - 1)] * ((a.2 + 1) mod 3)'],
])
def test_a_spelling_is_not_a_route(spellings):
    heads = []
    for spelled in spellings:
        head = next(m for m in report(f'{HEAD}[| [a == b] * {spelled} | a, b : W |]\n', {'n': 100})['frontier']
                    if m['efficient'])
        heads.append((head['realization'], number(head['t']), head['alpha']['decimal'][0]))
    assert len(set(heads)) == 1, heads


def test_a_part_inverting_at_a_later_axis_is_taken_there():
    """(a.1 − a.2) reads a.1 outside itself, in a.1 xor 1, and inverts at a.2 too, which nothing else reads."""
    source = f'{HEAD}[| [a == b and a.1 - a.2 < 1] * (a.1 xor 1) | a, b : W |]\n'
    assert report(source, {'n': 100})['frontier'][0]['efficient']
    assert applied(source, 'image extraction')[1] == 1
    rows = lambda a, n: (a[0] - a[1] < 1) * (a[0] ^ 1)
    circuits_match(source, {'n': 2}, stored_dense(lambda a, b: (a == b) * complex(rows(a, 2)), track(2)), frontier='⟨')
