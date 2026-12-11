"""Check the same positioned-bit construction family with literal and parameterized widths."""
from fractions import Fraction

import integration
import marble_quantum as marble
import numpy as np
import pytest
import qasm_sparse
from simulated import report

def subject(width, positions=(0,2), reverse=False, shifts=0, minimum=None):
    # Equal at the first position, opposite at the second (if present).
    clauses = [f'[bit(i,{p}) {"==" if k==0 else "!="} bit(j,{p})]' for k,p in enumerate(positions)]
    if reverse:
        clauses = clauses[::-1]
    base = '[| a * '+' * '.join(clauses)+f' | i,j : Qubits {width} |]'
    terms = [base] + [f'[| [i==j xor {k}]/2 | i,j : Qubits {width} |]' for k in range(1,2**shifts)]
    return (f'param n >= {minimum}\n' if minimum is not None else '') + 'const a\n' + ' + '.join(terms)

def report_at(width, positions, reverse, symbolic):
    sizes = {'n':width} if symbolic else {}
    src = subject('n' if symbolic else width, positions, reverse, minimum=max(positions)+1 if symbolic else None)
    r = report(src,sizes,{'a':'-3'}, without=('bracket complement',))
    p = r['frontier'][0]
    print('width',width,'positions',positions,'reverse',reverse,'symbolic',symbolic,'work',r['work']['steps'],
          'passes',r['work']['passes'],'alpha',p['alpha']['at'][0],'T/R/qubits/gates',
          tuple(p[k]['at'][0] for k in ('t','r','qubits','gates')),p['realization'],flush=True)
    return r

@pytest.mark.parametrize("positions", ((0,), (0,2), (1,4)))
@pytest.mark.parametrize("reverse", (False,True))
def test_a_domain_proves_every_position_inside_the_register(positions,reverse):
    # At each fixed bit, the 2x2 factor is I (equal) or X (opposite), each with norm 1.
    # Each free bit is J_2, with norm 2. Multiply these norms and the scalar |a|=3.
    gaps=[]
    for width in (max(positions)+1, max(positions)+2, 8, 16, 32, 64, 100):
        target=3*(1<<(width-len(positions)))
        literal=report_at(width,positions,reverse,False)
        symbolic=report_at(width,positions,reverse,True)
        assert any(Fraction(p['alpha']['at'][0])==target for p in literal['frontier']), (width, target)
        if not any(Fraction(p['alpha']['at'][0])==target for p in symbolic['frontier']):
            gaps.append((width,target,symbolic['frontier'][0]['alpha']['at'][0]))
    assert not gaps,(positions,reverse,gaps)

@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("shifts", range(4))
def test_written_positioned_bit_assemblies(reverse,shifts):
    # Adding 2^shifts-1 different XOR maps beside the mask gives the explicit entrywise result.
    src=subject(3,reverse=reverse,shifts=shifts)
    program=marble.check_source(src)
    r,files=integration.compile_point(program,{},{'a':'-3'})
    want=np.array([[-3*((i^j)&5==4)
                    +Fraction(sum(i==j^k for k in range(1,2**shifts)),2)
                    for j in range(8)] for i in range(8)],dtype=float)
    priced = report(src, {}, {'a': '-3'})['frontier']
    assert r['circuits']
    for c in r['circuits']:
        assert not c['refusal'],c
        p=next(p for p in r['frontier'] if p.get('headline')==c['headline'])
        alpha,slack=integration.alpha_exact(r,c)
        integration.check_counts(c,files[c['file']],files[c['unitaryFile']])
        price, = (point for point in priced if point['realization'] == p['realization'])
        for key in ('t', 'r', 'qubits', 'gates'):
            assert int(price[key]['at'][0]) == c[key], (c, key, price)
            assert int(p[key]['at'][0]) == c['afterPasses'][key], (c, key, p)
        np.testing.assert_allclose(alpha*qasm_sparse.block(files[c['unitaryFile']]),want,atol=1e-8+slack*alpha)
        print('sum',shifts,reverse,alpha,p['realization'],flush=True)
