"""A count that reads an operation of the sizes is read by the operation. The growth classes read a size's bits and
magnitude only through its parameters and powers, so a count reading a quotient, a remainder, a bitwise operation, a
shift or a lookup must be certified too, and its construction efficient whenever its gates are polylog: the adder
[x == (y + a) mod N] at N = 10⁶ + 3 is one example, and the shift y << (n div 2) moves n div 2 qubits. Every operation
is read by its arguments' (ExactExprs::size_bound), and a modular step's k mod M is priced as the remainder, below M,
so an offset whose own bits grow (2^b, a << b) is efficient too."""
import json
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ADDER = (Path(__file__).resolve().parent / 'programs' / 'targeted' / 'M1.mb').read_text()  # by a parameter a
SEVEN = 'param N >= 2\n[| [x == (y + 7) mod N] | x, y : Range N |]'
AT_A = {'N': [15, 1000003], 'a': [7]}
AT_A_B = {'N': [15, 1000003], 'a': [7], 'b': [12]}
TABLE = 'table t : Range 3 -> Index = (1, 5, 9)'


def by(k: str) -> str:
    """The adder by the offset k, of the parameters a and b, on Range N."""
    return f'param N >= 2\nparam a\nparam b\n[| [x == (y + {k}) mod N] | x, y : Range N |]'


# each: the program, its targets, and a word of its headline's realization; α = 1
CASES = {
    'a parameter offset': (ADDER, AT_A, 'mod M'),
    'an offset past the modulus': (ADDER, {'N': [15, 1000003], 'a': [10 ** 9 + 7]}, 'mod M'),
    'a power of 2 modulus': ('param n >= 1\nparam a\n[| [x == (y + a) mod 2^n] | x, y : Qubits n |]',
                             {'n': [4, 20], 'a': [7]}, 'mod M'),
    'a subtracted offset': ('param N >= 2\nparam a\n[| [x == (y - a) mod N] | x, y : Range N |]', AT_A, 'mod M'),
    'the mirror': ('param N >= 2\nparam a\n[| [y == (x + a) mod N] | x, y : Range N |]', AT_A, 'mod M'),
    'a literal past the first target': (SEVEN, {'N': [3, 1000003]}, 'mod M'),
    'a literal below every target': (SEVEN, {'N': [15, 1000003]}, 'mod M'),
    'one component of a pair': ('param N >= 2\nparam a\n'
                                '[| [x.1 == (y.1 + a) mod N] * [x.2 == y.2] | x, y : Range N * Range 3 |]',
                                AT_A, 'mod M'),
    'an xor offset': (by('(a xor b)'), AT_A_B, 'mod M'),
    'an and offset': (by('(a & b)'), AT_A_B, 'mod M'),
    'a quotient offset': (by('(a div 3)'), AT_A_B, 'mod M'),
    'a right-shifted offset': (by('(a >> b)'), AT_A_B, 'mod M'),
    'a left-shifted offset': (by('(a << b)'), AT_A_B, 'mod M'),
    'a power offset': (by('2 ^ b'), AT_A_B, 'mod M'),
    'a power of a parameter': (by('a ^ b'), AT_A_B, 'mod M'),
    'a product offset': (by('a * b'), AT_A_B, 'mod M'),
    'a lookup offset': (f'param N >= 2\nparam a\n{TABLE}\n[| [x == (y + t[a mod 3]) mod N] | x, y : Range N |]',
                        {'N': [3, 1000003], 'a': [7]}, 'mod M'),
    'a shift by a quotient': ('param n >= 2\n[| [x == y << (n div 2)] | x : Qubits (2 * n), y : Qubits n |]',
                              {'n': [4, 20]}, '2^k'),
    'a shift by a lookup': (f'param n >= 1\nparam a\n{TABLE}\n'
                            '[| [x == y << t[a mod 3]] | x : Qubits (n + 9), y : Qubits n |]',
                            {'n': [4, 20], 'a': [7]}, '2^k'),
}


def head(text: str, sizes: dict) -> dict:
    """The least-α headline at the targets, without lowering."""
    core = core_mlir.program(marble.check_source(text))
    report, *_ = compiler.compile(core, {p: [str(v) for v in s] for p, s in sizes.items()}, {}, False, False, False)
    return next(r for r in json.loads(report)['frontier'] if r['headline'] in ('least α', 'both'))


@pytest.mark.parametrize('name', CASES)
def test_a_count_reading_an_operation_is_certified_efficient(name):
    text, sizes, word = CASES[name]
    result = head(text, sizes)
    assert word in result['realization'], result['realization']
    assert result['efficient'], result['realization']
    assert result['blockers'] == []
    assert set(result['alpha']['decimal']) == {'1.000000000'}


def test_the_targets_change_no_count():
    """7 mod N is reduced where 3 is a target and not where 15 is: at 10⁶ + 3 one realization either way, efficient, with
    the same T, R, qubits and gates."""
    low, high = head(SEVEN, {'N': [3, 1000003]}), head(SEVEN, {'N': [15, 1000003]})
    assert low['realization'] == high['realization']
    assert low['efficient'] and high['efficient']
    for field in ('t', 'r', 'qubits', 'gates'):
        assert low[field]['at'][-1] == high[field]['at'][-1], field
