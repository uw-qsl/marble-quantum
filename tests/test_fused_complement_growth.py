"""Review witness for additive guard reading inside tensor sides."""

import integration
import marble_quantum as marble
import numpy as np
import pytest
import qasm_sparse
from growth_targets import slope
from simulated import report
from work_measure import work

def source(guards, transpose=False):
    """D @ J or its transpose. Each diagonal component discards one of three states."""
    shape = ' * '.join(['Range 3'] * len(guards))
    factors = [f'[| [i==j] * [{guard}] | i,j : Range 3 |]' for guard in guards]
    d = '(' + ' kron '.join(factors) + ')'
    ones = f'[| 1 | i,j : {shape} |]'
    return f'{ones} @ {d}' if transpose else f'{d} @ {ones}'

def hand_matrix(k, transpose):
    # Lexicographic tuples become big-endian two-bit registers. j=1 is out of
    # support and the padding code 3 has zero rows and columns. All other
    # entries in an allowed row (or column after transpose) are one.
    from itertools import product
    tuples = list(product(range(3), repeat=k))
    native = [[int(all(c != 1 for c in (y if transpose else x))) for y in tuples] for x in tuples]
    codes = [sum(c << (2 * (k-h-1)) for h,c in enumerate(t)) for t in tuples]
    padded = np.zeros((4**k, 4**k))
    padded[np.ix_(codes, codes)] = native
    return native, padded

SPELLINGS = ('j!=1','j<1 or j>1')
@pytest.mark.parametrize("guard", SPELLINGS)
@pytest.mark.parametrize("transpose", (False, True))
def test_the_tensor_masks_have_the_hand_derived_block_and_prices(guard, transpose):
    k=2
    text = source([guard]*k, transpose)
    program = marble.check_source(text)
    native, padded = hand_matrix(k,transpose)
    matrix = marble.evaluate(program,{}).matrix
    for i,row in enumerate(native):
        for j,item in enumerate(row):
            real,imag = matrix[i,j].parts()
            assert (real.rational(), imag.rational()) == (item,0)
    result, files = integration.compile_point(program,{}, {})
    priced = report(text, {})['frontier']
    assert result['circuits']
    sigma = 6  # sqrt(2^2 * 3^2)
    for c in result['circuits']:
        point = next(p for p in result['frontier'] if p.get('headline') == c['headline'])
        assert c['refusal'] is None, c
        alpha, slack = integration.alpha_exact(result, c)
        assert float(point['lo']['decimal'][0]) <= sigma + 1e-8
        assert alpha >= sigma - 1e-8
        price, = (p for p in priced if p['realization'] == point['realization'])
        for key in ('t', 'r', 'qubits', 'gates'):
            assert int(price[key]['at'][0]) == c[key], (c, key, price)
            assert int(point[key]['at'][0]) == c['afterPasses'][key], (c, key, point)
        integration.check_counts(c, files[c['file']], files[c['unitaryFile']])
        np.testing.assert_allclose(alpha*qasm_sparse.block(files[c['unitaryFile']]), padded,
                                   atol=1e-8+slack*alpha,rtol=1e-8)

def runs(guard, transpose=False):
    series = []
    for k in (6,8,10,12,14,16):
        r = report(source([guard]*k, transpose), {}, without=('bracket complement',))
        if guard == 'j!=1':
            # There are 2^k identical nonzero rows (or columns), each with
            # 3^k unit entries. Check that pricing retains their exact norm.
            alpha = str(6 ** (k // 2))
            assert any(point['alpha']['at'] == [alpha] for point in r['frontier'])
        series.append((k, work(r)))
        print(k, guard, transpose, r['work']['steps'], r['work']['formulaSize'],
              tuple(p['alpha']['at'][0] for p in r['frontier']),
              [(cut['attempt'],cut['reason'],cut['advice']) for cut in r['selectionNotFinished']
               if cut['attempt'].startswith('fused')], flush=True)
    return series

@pytest.mark.parametrize("transpose", (False, True))
def test_the_tensor_side_work_is_linear_in_the_number_of_factors(transpose):
    for guard in SPELLINGS[::-1]:
        series = runs(guard, transpose)
        assert slope(series[-3:]) <= 1.1, (guard, transpose, series, slope(series[-3:]))
