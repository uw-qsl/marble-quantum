"""Lookup maps share their active operations and scratch lifetimes between counts and circuits.

The family generator writes direction tables and degenerate lookup destinations. Its shifts are exercised
on every product of extents 1, 2, 3, with controls, zero residues and different index widths.
Every written frontier member is simulated on every register column, padding included, by the safety net.

A lookup's destination of no bits is inactive (y <- y + offsets[z] mod 2^n at n = 0 writes nothing), so the plan
holds the indicator positive(n) of its width. On a request from n >= 1 the domain decides it, and the printed costs
read 1 there: every check below asserts that no formula of a member with a lookup, on a request whose least size of p
is at least 1, reads positive(p), and the family from n = 0 that the formulas keep it there, where the zero-width
lookup is simulated.
A generator that wrote only destinations of at least one bit from n >= 1, with no test that reads a printed formula,
would leave the indicator printed at every size of the evaluation's LBM rows unseen; the evaluation's
requests are compared with the recorded values below.
"""
import hashlib
import itertools
import json
import re
from fractions import Fraction

import pytest

import frontier_soundness as F
import marble_quantum as marble
from marble_quantum.syntax import core_mlir
from simulated import number

from compare_builds_formula import NotEvaluated, value as formula_value
from generators.families import neighbor_program


@pytest.fixture
def reports(monkeypatch):
    """Keep the safety net's reports to compare pre-pass counts without compiling a second time."""
    captured = []
    simulate_columns = F.compiler.simulate_columns

    def capture(*args, **kwargs):
        result = simulate_columns(*args, **kwargs)
        captured.append(json.loads(result[0]))
        return result

    monkeypatch.setattr(F.compiler, 'simulate_columns', capture)
    return captured


# A frontier member's formulas (its certificate's lo and hi, a list by size, aside).
EXPRESSION_FIELDS = ('alpha', 'alphaCost', 't', 'r', 'qubits', 'gates')


def indicator_of(parameter):
    """positive(p), the indicator that p is at least 1, as a formula prints it."""
    return re.compile(rf'\bpositive\({re.escape(parameter)}\)')


def reads_a_lookup(member):
    """A member with a lookup map (map⟨+ offsets[z] mod M⟩), whose formulas read the lookup plan's indicators."""
    return '[z]' in member['realization']


def decided_indicators_printed(report, sizes, chosen=reads_a_lookup):
    """The (member, field) pairs of the `chosen` members whose formula reads positive(p) of a parameter p that the
    request starts at 1 or more: the domain decides that indicator to be 1, so a formula reading it says less than the
    compilation knows. Other constructions build their own indicators with positive(), which folds no domain (the
    circulant symbol's positive(n), among others), so by default only the members with a lookup are asked."""
    decided = [indicator_of(p) for p, size in sizes.items() if int(size) >= 1]
    return [(member['realization'], field) for member in report['frontier'] if chosen(member)
            for field in EXPRESSION_FIELDS if any(i.search(member[field]['expression']) for i in decided)]


def check(source, sizes, reports):
    observed = F.check_at(marble.check_source(source), sizes, {})
    assert not observed.findings, observed.findings
    assert not observed.unchecked, observed.unchecked
    assert observed.members == observed.compared > 0, observed
    report = reports[-1]
    assert not decided_indicators_printed(report, sizes), decided_indicators_printed(report, sizes)
    for circuit in report['circuits']:
        member = report['frontier'][F.member_place(circuit['headline'], report['frontier'])]
        assert not circuit.get('refusal'), circuit
        if member['countsAre'][circuit['target']] == 'exact':
            for quantity in ('t', 'r', 'qubits', 'gates'):
                assert circuit[quantity] == number(member[quantity]), (member['realization'], quantity)
        else:
            assert circuit['qubits'] <= number(member['qubits'])
            assert circuit['t'] + circuit['r'] <= number(member['t']) + number(member['r'])
    return report


def shift_cases():
    for dimensions in (1, 2, 3):
        parameters = ('Lx', 'Ly', 'Lz')[:dimensions]
        for boundary, distance, form in itertools.product(
                ('periodic', 'open'), (1, 2, 3), ('plus', 'minus', 'expanded', 'lookup', 'gather')):
            source = neighbor_program(parameters, boundary, distance, form)
            for extents in itertools.product((1, 2, 3), repeat=dimensions):
                name = f'{dimensions}-{boundary}-{distance}-{form}-' + 'x'.join(map(str, extents))
                yield pytest.param(source, dict(zip(parameters, extents)), id=name)


@pytest.mark.parametrize('source,sizes', list(shift_cases()))
def test_neighbors_at_degenerate_and_adjacent_extents(source, sizes, reports):
    check(source, sizes, reports)


def lookup_source(length, distance, form, modulus, destination=None, least=1):
    """y <- y + offsets[z] mod `modulus` in `form`, the destination y of type `destination` (Range (modulus) unless
    given: Qubits n for modulus 2^n keeps an axis of no qubits at n = 0, where Range (2^0) is no axis), n from
    `least`."""
    destination = destination or f'Range ({modulus})'
    values = ([distance, -distance] + [0] * length)[:length]
    table = f'table offsets : Range {length} -> Index = (' + ', '.join(map(str, values)) + ')\n'
    if form == 'kept':
        body = f'[| [i.2 == j.2] * [i.1 == (j.1 + offsets[j.2]) mod {modulus}] | i,j : {destination} * Range {length} |]'
    else:
        shift = f'[| [i == (j + offsets[direction]) mod {modulus}] | i,j : {destination} |]'
        identity = f'[| [i == j] | i,j : {destination} |]'
        body = f'(sum direction : Range {length}. {shift})'
        if form in ('sum', 'nested'):
            body = f'{length} * {identity} - {body}'
        if form == 'nested':
            body = f'{identity} + (sum branch : Range 2. (branch + 1) * ({length} * {identity} - (sum direction : Range {length}. {shift})))'
    return f'param n >= {least}\n' + table + body + '\n'


@pytest.mark.parametrize('length', (1, 2, 3, 4, 6, 8))
@pytest.mark.parametrize('distance', (0, 1, 2))
@pytest.mark.parametrize('form', ('kept', 'family', 'sum', 'nested'))
@pytest.mark.parametrize('modulus', ('n', '2^n'))
@pytest.mark.parametrize('extent', (1, 2, 3))
def test_lookup_activity_index_width_and_outer_controls(length, distance, form, modulus, extent, reports):
    check(lookup_source(length, distance, form, modulus), {'n': extent}, reports)


# The destination's indicator at n = 0, where a destination of n bits has none: every lookup member keeps it
# (check() simulates the member there, its lookup inactive, and compares its counts); from n = 1 check() asserts that
# no formula reads it.
@pytest.mark.parametrize('length', (2, 3, 4))
@pytest.mark.parametrize('distance', (1, 2))
@pytest.mark.parametrize('form', ('kept', 'family', 'sum', 'nested'))
@pytest.mark.parametrize('extent', (0, 1, 2))
def test_a_destination_of_n_bits_keeps_its_indicator_only_where_n_may_be_0(length, distance, form, extent, reports):
    source = lookup_source(length, distance, form, '2^n', destination='Qubits n', least=0)
    report = check(source, {'n': extent}, reports)
    lookups = [member for member in report['frontier'] if 'offsets[z]' in member['realization']]
    if extent == 0 and distance == 1:  # a lookup of n bits (distance 2 is a per-value loader at n = 0)
        assert lookups, [member['realization'] for member in report['frontier']]
    for member in lookups if extent == 0 else []:
        assert any(indicator_of('n').search(member[field]['expression']) for field in EXPRESSION_FIELDS), (
            member['realization'], member['t']['expression'])


@pytest.mark.parametrize('path', sorted((F.ROOT / 'tests/programs/lookup_map').glob('*.mb')), ids=lambda p: p.stem)
def test_lookup_regressions_in_the_corpus(path, reports):
    source = path.read_text()
    sizes, _ = F.program_sizes(marble.check_source(source), source)
    for point in sizes:
        check(source, point, reports)


@pytest.mark.parametrize('x,y', list(itertools.product((1, 2, 3), repeat=2)))
def test_torus_laplacian_keeps_the_efficient_lookup_route(x, y, reports):
    source = (F.ROOT / 'tests/programs/stress/K/K3.mb').read_text()
    report = check(source, {'Lx': x, 'Ly': y}, reports)
    member = report['frontier'][0]
    assert 'map⟨' in member['realization'] and 'loader' not in member['realization']
    assert member['efficient'] and float(member['alpha']['decimal'][0]) == 8
    if x == y:
        assert tuple(number(member[q]) for q in ('t', 'r', 'qubits')) == {
            1: (8, 0, 3), 2: (48, 0, 8), 3: (448, 0, 24)}[x]


# The evaluation's LBM Carleman requests whose costs read a lookup (tests/programs/lookup_map/lbm-requests-at-main.json),
# compiled with and without lowering. Every member's price and certificate have the recorded values at the size.
# The lowered reports give the counts of the files they write. From a positive size none of its formulas reads an indicator of the size (the lookup plan
# changes them only by its activity indicator) and no decided indicator is printed; from n = 0 the
# indicator stays. How a formula is written is not held: its value is.
EVALUATION = json.loads((F.ROOT / 'tests/programs/lookup_map/lbm-requests-at-main.json').read_text())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def evaluation_report(request):
    text = core_mlir.program(marble.check_file(F.ROOT / request['program']))
    sizes = {p: [v] for p, v in request['sizes'].items()}
    lowered, files, diagnostics, failed = F.compiler.compile(text, sizes, request['consts'])
    assert not failed, diagnostics
    report = json.loads(lowered)
    prices, _, diagnostics, failed = F.compiler.compile(text, sizes, request['consts'], lower=False)
    assert not failed, diagnostics
    pricing = json.loads(prices)
    members = [m['realization'] for m in report['frontier']]
    assert members == [m['realization'] for m in pricing['frontier']]
    assert [digest(m) for m in members] == [m['realization'] for m in request['members']], members
    for circuit in report['circuits']:
        if circuit['refusal']:
            continue
        assert circuit['file'] in dict(files) and circuit['writtenInstead'] is None
        member = report['frontier'][F.member_place(circuit['headline'], report['frontier'])]
        for quantity in COUNTS:
            assert circuit['afterPasses'][quantity] == number(member[quantity]), (member['realization'], quantity)
    return pricing


FORMULAS = ('alpha', 'alphaCost', 'hi', 'lo', 'r', 't')
COUNTS = ('t', 'r', 'gates', 'qubits')  # whole numbers, compared as printed


def squarefree(n):
    """n = k^2 * m, m squarefree: (k, m), for the small radicands the printed values hold."""
    k, m, d = 1, 1, 2
    while d * d <= n:
        while n % (d * d) == 0:
            n //= d * d
            k *= d
        if n % d == 0:
            n //= d
            m *= d
        d += 1
    return k, m * n


def times(a, b):
    out = {}
    for (x, p), (y, q) in itertools.product(a.items(), b.items()):
        k, m = squarefree(x * y)
        out[m] = out.get(m, Fraction(0)) + p * q * k
    return out


def plus(a, b, sign=1):
    out = dict(a)
    for m, q in b.items():
        out[m] = out.get(m, Fraction(0)) + sign * q
    return out


def apply(operator, values):
    """One operation of a printed value on the stack of operands: a value is {squarefree m: q}, the sum of q·sqrt(m)."""
    if operator == 'neg':
        values.append({m: -q for m, q in values.pop().items()})
        return
    if operator == 'sqrt':
        radicand = {m: q for m, q in values.pop().items() if q}
        q = radicand.get(1, Fraction(0))
        if set(radicand) - {1} or q < 0:
            raise NotEvaluated('a root of a value that is no rational at least 0')
        k, m = squarefree(q.numerator * q.denominator)  # sqrt(p/r) = sqrt(p·r) / r
        values.append({m: Fraction(k, q.denominator)})
        return
    b, a = values.pop(), values.pop()
    if operator in '+-':
        values.append(plus(a, b, 1 if operator == '+' else -1))
    elif operator == '*':
        values.append(times(a, b))
    else:
        divisor = {m: q for m, q in b.items() if q}
        if set(divisor) != {1}:
            raise NotEvaluated('a quotient by a value that is no rational, or by 0')
        values.append({m: q / divisor[1] for m, q in a.items()})


PRECEDENCE = {'+': 1, '-': 1, '*': 2, '/': 2, 'neg': 3}


def root_value(text):
    """A printed value of integers, + - * /, parentheses and sqrt of a rational, as {squarefree m: q}, the exact sum of
    q·sqrt(m): read with two stacks (operators and operands), not by recursion, so its depth costs no stack."""
    values, operators = [], []
    previous = None  # the last token: an operand, ')', or None / an operator (where a '-' is a negation)
    for token in re.findall(r'\d+|sqrt|[()+\-*/]|\S', text.replace(' ', '')):
        if token.isdigit():
            values.append({1: Fraction(int(token))})
        elif token in ('sqrt', '('):
            operators.append(token)
        elif token == ')':
            while operators and operators[-1] != '(':
                apply(operators.pop(), values)
            if not operators:
                raise NotEvaluated(f'unbalanced parentheses: {text}')
            operators.pop()
            if operators and operators[-1] == 'sqrt':
                apply(operators.pop(), values)
        elif token in PRECEDENCE:
            operator = 'neg' if token == '-' and previous in (None, '(', *PRECEDENCE) else token
            while (operator != 'neg' and operators and operators[-1] in PRECEDENCE
                   and PRECEDENCE[operators[-1]] >= PRECEDENCE[operator]):
                apply(operators.pop(), values)
            operators.append(operator)
            token = operator
        else:
            raise NotEvaluated(f'{token!r} in {text}')
        previous = token if not token.isdigit() else 'operand'
    while operators:
        operator = operators.pop()
        if operator not in PRECEDENCE:
            raise NotEvaluated(f'unbalanced parentheses: {text}')
        apply(operator, values)
    if len(values) != 1:
        raise NotEvaluated(text)
    return {m: q for m, q in values[0].items() if q}


def same_value(actual, expected):
    """Two values at a size, as printed: equal texts, or equal exact values, where both are rational or both a sum of
    rational multiples of square roots (in whatever order its terms print)."""
    if actual == expected:
        return True
    try:
        return formula_value(actual, {}) == formula_value(expected, {})
    except NotEvaluated:
        pass
    try:
        return root_value(actual) == root_value(expected)
    except (NotEvaluated, IndexError):
        return False


@pytest.mark.parametrize('actual,expected,equal', [
    ('22 + 45/2 * sqrt(30) + 15/2 * sqrt(6)', '15/2 * sqrt(6) + 22 + 45/2 * sqrt(30)', True),  # its terms reordered
    ('(22 + 45/2 * sqrt(30)) * 740378', '16288316 + 16658505 * sqrt(30)', True),
    ('sqrt(12) + sqrt(3)', '3 * sqrt(3)', True),
    ('sqrt(30) * sqrt(10) - 10 * sqrt(3)', '0', True),
    ('-(1 - sqrt(2)) / 4', '-1/4 + 1/4 * sqrt(2)', True),
    ('sqrt(9/4)', '3/2', True),
    ('22 + 45/2 * sqrt(30)', '22 + 45/2 * sqrt(31)', False),
    ('22 + 45/2 * sqrt(30)', '22 + 45/4 * sqrt(120) + 1', False),
])
def test_a_value_with_roots_is_compared_by_its_value(actual, expected, equal):
    assert same_value(actual, expected) == equal
    assert same_value(expected, actual) == equal


def values_differing(member, want):
    differing = {}
    for field, expected in want['values'].items():
        actual = member[field]['at'][0]
        same = actual == expected if field in COUNTS else same_value(actual, expected)
        if not same:
            differing[field] = actual, expected
    return differing


def request_name(request):
    return ' '.join([request['program'].rsplit('/', 1)[1]] + [f'{k}={v}' for k, v in request['consts'].items()] +
                    [f'{k}={v}' for k, v in request['sizes'].items()])


@pytest.mark.parametrize('request_', EVALUATION['fromAPositiveSize'], ids=request_name)
def test_evaluation_requests_from_a_positive_size_read_no_indicator_at_mains_values(request_):
    report = evaluation_report(request_)
    differing = []
    for member, want in zip(report['frontier'], request_['members']):
        assert set(want['values']) == {*FORMULAS, *COUNTS}, sorted(want['values'])
        for field in FORMULAS:
            text = member[field]['expression']
            text = text[0] if isinstance(text, list) and len(text) == 1 else text
            if indicator_of('n').search(text):
                differing.append((member['realization'][:60], field, 'reads an indicator'))
        if values_differing(member, want):
            differing.append((member['realization'][:60], values_differing(member, want)))
    assert not differing, differing
    assert not decided_indicators_printed(report, request_['sizes'], chosen=lambda member: True)


@pytest.mark.parametrize('request_', EVALUATION['fromZero'], ids=request_name)
def test_evaluation_requests_from_0_keep_the_indicator_at_mains_values(request_):
    report = evaluation_report(request_)
    for member, want in zip(report['frontier'], request_['members']):
        assert not values_differing(member, want), (member['realization'], values_differing(member, want))
        assert any(indicator_of('n').search(member[field]['expression']) for field in EXPRESSION_FIELDS)
    for circuit in report['circuits']:  # its 146 qubits are past any simulation: the written counts within the bounds
        member = report['frontier'][F.member_place(circuit['headline'], report['frontier'])]
        assert not circuit.get('refusal'), circuit
        assert circuit['qubits'] <= number(member['qubits'])
        assert circuit['t'] + circuit['r'] <= number(member['t']) + number(member['r'])
