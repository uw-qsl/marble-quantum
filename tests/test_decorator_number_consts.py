"""A Number input of a @marble.program reaches the compiler as a const, read as data: the circuit compiled with a
value encodes the program's matrix at that value (its exact denotation, `prog.matrix`), entry by entry, for every
number function, for a value that mentions a size and for one that mentions another input."""
import importlib.util
import sys
from fractions import Fraction

import numpy as np
import pytest

import marble_quantum as marble
import qasm_sim

SOURCE = '''import marble_quantum as marble
from fractions import Fraction


@marble.program
def p(n: marble.Size, a: marble.Number, c: marble.Number):
    return [[(i == j) * c + (i == j + 1) * c * c + (i == j + 2) * a for j in range(2 ** n)] for i in range(2 ** n)]
'''
VALUES = [
    ('3', 3), ('-2', -2), ('1/3', Fraction(1, 3)), ('sqrt(2)/3', marble.sqrt(2) / 3), ('exp(1)', marble.exp(1)),
    ('log(2)', marble.log(2)), ('conjugate(1+2i)', marble.conjugate(1 + 2 * marble.i)), ('pi', marble.pi),
    ('root_of_unity(1,8)', marble.root_of_unity(1, 8)), ('1/10+2i', Fraction(1, 10) + 2 * marble.i),
    ('sqrt(n+1)/(n+1)', lambda n: marble.sqrt(n + 1) / (n + 1)), ('2a+pi', lambda a: 2 * a + marble.pi),
]


def number(x) -> complex:
    """An exact entry as a complex number, through its exact real and imaginary parts."""
    if not isinstance(x, marble.Exact):
        return complex(Fraction(x))
    re, im = x.parts()
    return complex(float(Fraction(re.display(17))), float(Fraction(im.display(17))))


@pytest.fixture(scope='module')
def program(tmp_path_factory):
    path = tmp_path_factory.mktemp('consts') / 'number_consts.py'
    path.write_text(SOURCE)
    spec = importlib.util.spec_from_file_location('number_consts', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.p


@pytest.mark.parametrize('value', [v for _, v in VALUES], ids=[k for k, _ in VALUES])
def test_the_circuit_with_a_number_input_encodes_the_program_s_matrix(program, value):
    for n in (1, 2):
        result = program.compile(n=n, a=Fraction(1, 3), c=value)
        want = np.array([[number(e) for e in row] for row in program.matrix(n=n, a=Fraction(1, 3), c=value)])
        got = number(result.alpha) * qasm_sim.block(result.circuit().qasm())
        assert np.allclose(got[:want.shape[0], :want.shape[1]], want, atol=1e-9), (n, got, want)
