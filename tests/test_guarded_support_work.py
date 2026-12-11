"""Equivalent guards share decomposition and pricing work."""
import numpy as np
import pytest

from simulated import circuits_match, costs, report


def guards(left, right):
    return (f'[not ({left} == {right})]', f'(1 - [{left} == {right}])', f'[{left} != {right}]')


def frontier(result):
    return sorted((tuple(member['alpha']['decimal']), costs(member), member['efficient'])
                  for member in result['frontier'])


def guarded_poles(power, shift):
    right = f'j + ({shift})' if shift else 'j'
    gap = f'i - ({right})'
    return [f'param N\n[| {guard} / ({gap})^{power} | i,j : Range N |]' for guard in guards('i', right)]


@pytest.mark.parametrize('power', [1, 2, 3])
@pytest.mark.parametrize('shift', [-1, 0, 1])
def test_guarded_pole_frontier(power, shift):
    extent = 8
    matrix = np.array([[0 if i == j + shift else 1 / (i - j - shift) ** power for j in range(extent)]
                       for i in range(extent)])
    results = []
    for source in guarded_poles(power, shift):
        result, checked = circuits_match(source, {'N': extent}, matrix, frontier='⟨')
        assert any('Σ ' in realization for realization in checked)
        results.append(frontier(result))
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize('power', [1, 2, 3])
@pytest.mark.parametrize('extent', [8, 2**32])
@pytest.mark.parametrize('shift', [-1, 0, 1])
def test_guarded_pole_decompositions_are_shared(power, extent, shift):
    negated, complement, compared = guarded_poles(power, shift)
    sizes = {'N': extent}
    plain = report(compared, sizes, without=['bracket complement'])
    opened = report(negated, sizes)
    offset_nodes = plain['trace']['explorationRules']['offsets']
    assert offset_nodes > 0
    assert opened['trace']['explorationRules']['bracket complement'] > 0
    arithmetic = report(complement, sizes)
    for result in (opened, arithmetic):
        assert result['trace']['explorationRules']['offsets'] == offset_nodes
        assert 2 * result['work']['steps'] <= 3 * plain['work']['steps']
        assert frontier(result) == frontier(plain)


def bit_hops(sign):
    weight = '(-1)^parity(j & ((1 << p) - 1)) * ' if sign else ''
    return [f'param n\nsum p : Range (n - 1). [| {weight}[i == j xor (3 << p)] * {guard} | i,j : Qubits n |]'
            for guard in guards('bit(j, p)', 'bit(j, p + 1)')]


@pytest.mark.parametrize('bits', [2, 3])
@pytest.mark.parametrize('sign', [False, True])
def test_bit_predicate_frontier(bits, sign):
    extent = 2**bits
    matrix = np.zeros((extent, extent))
    for j in range(extent):
        for p in range(bits - 1):
            if (j >> p ^ j >> (p + 1)) & 1:
                phase = (-1) ** (j & ((1 << p) - 1)).bit_count() if sign else 1
                matrix[j ^ (3 << p), j] += phase
    results = [circuits_match(source, {'n': bits}, matrix, frontier='⟨')[0] for source in bit_hops(sign)]
    assert frontier(results[0]) == frontier(results[1]) == frontier(results[2])


@pytest.mark.parametrize('bits', [2, 8, 16])
@pytest.mark.parametrize('sign', [False, True])
def test_bit_predicate_decompositions_are_shared(bits, sign):
    negated, complement, compared = bit_hops(sign)
    sizes = {'n': bits}
    plain = report(compared, sizes, without=['bracket complement'])
    opened = report(negated, sizes)
    written = report(complement, sizes)
    assert opened['trace']['explorationRules']['bracket complement'] > 0
    # The arithmetic spelling also offers the subtraction of two matrices.
    # Count sharing against that full graph, where those distinct sides are present.
    assert plain['work']['classes'] < written['work']['classes']
    assert opened['work']['classes'] <= written['work']['classes']
    assert opened['work']['steps'] <= 3 * written['work']['steps'] / 2
    assert frontier(opened) == frontier(written) == frontier(plain)


def test_pure_complement_keeps_its_efficient_member():
    extent = 8
    matrix = np.ones((extent, extent)) - np.eye(extent)
    efficient_members = []
    for guard in guards('i', 'j'):
        source = f'param N >= 2\n[| {guard} | i,j : Range N |]'
        result, checked = circuits_match(source, {'N': extent}, matrix, frontier='⟨')
        efficient_members.append({member['realization'] for member in result['frontier']
                                  if member['efficient'] and member['realization'] in checked})
    assert set.intersection(*efficient_members)


@pytest.mark.parametrize('factor', ['2 - [i == j]', '1 - [i == j + 1]', '1 - [i != j]'])
def test_a_complement_only_guards_where_it_is_zero(factor):
    source = f'param N >= 2\n[| ({factor}) / (i - j) | i,j : Range N |]'
    result = report(source, {'N': 4})
    obligation, = result['obligations']['obligations']
    assert obligation['code'] == 'zero' and obligation['state'] == 'witnessed'
    assert not result['frontier']


def test_arithmetic_guard_shares_the_convention_path_in_the_oracle():
    import marble_quantum as marble
    from marble_quantum.analysis.warnings import find_warnings

    for source in guarded_poles(2, 1):
        program = marble.check_source(source)
        assert not marble.evaluate_with_doubles(program, {'N': 4}, {}).hits
        assert not [warning for warning in find_warnings(program) if warning.code == 'zero']


@pytest.mark.parametrize('extent', [3, 5, 8])
def test_a_parameter_guard_keeps_its_exact_value(extent):
    source = f'''param N
[| if i < j then (1 - [N == {extent}]) * (2 * i * j + 1) else (i - 1) * (j + 2) | i,j : Range N |]'''
    result = report(source, {'N': extent})
    largest_unmasked_entry = (extent - 2) * (extent + 1)
    assert min(float(member['alpha']['decimal'][0]) for member in result['frontier']) <= extent * largest_unmasked_entry
