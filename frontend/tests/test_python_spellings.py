"""One test per spelling of `@marble.program`, both ways: the Python translates to the MARBLE program, and the MARBLE
program printed as Python (marble.python.printer) translates back to it. Programs are compared in the round trip's
canonical form (marble.python.python_form)."""
import pytest

from marble_quantum.python.printer_programs import program_text
from python_programs import load, marble_program, program_of, translated

# (name, signature, Python body, MARBLE program)
SPELLINGS = [
    ('column', 'n: marble.Size', 'return [i for i in range(n)]', 'param n\n[| i | i : Range n |]'),
    ('column of one-entry rows', 'n: marble.Size', 'return [[i] for i in range(n)]', 'param n\n[| i | i : Range n |]'),
    ('row vector', 'n: marble.Size', 'return [[j for j in range(n)]]', 'param n\n[| j | u : Unit, j : Range n |]'),
    ('matrix', 'n: marble.Size', 'return [[i + 2 * j for j in range(n)] for i in range(n)]',
     'param n\n[| i + 2 * j | i : Range n, j : Range n |]'),
    ('matrix arithmetic', 'n: marble.Size',
     'A = marble.Matrix([[1 for j in range(n)] for i in range(n)])\nreturn A + A - 2 * A @ A',
     'param n\ndef A = [| 1 | i, j : Range n |]\nA + A - 2 * A @ A'),
    ('qubits', 'n: marble.Size', 'return [[(i == j) * 1 for j in range(2 ** n)] for i in range(2 ** n)]',
     'param n\n[| [i == j] * 1 | i, j : Qubits n |]'),
    ('a condition as an entry', 'n: marble.Size', 'return [[i == j for j in range(n)] for i in range(n)]',
     'param n\n[| [i == j] | i, j : Range n |]'),
    ('sum', 'n: marble.Size', 'return [sum(k * i for k in range(n)) for i in range(n)]',
     'param n\n[| sum k : Range n. k * i | i : Range n |]'),
    ('product', 'n: marble.Size', 'return [math.prod(k + i for k in range(n)) for i in range(2)]',
     'param n\n[| prod k : Range n. k + i | i : Range 2 |]'),
    ('sum with a start', 'n: marble.Size', 'return [sum((k for k in range(n)), 5) for i in range(1)]',
     'param n\n[| 5 + (sum k : Range n. k) | i : Range 1 |]'),
    ('sum over several clauses', 'n: marble.Size', 'return [sum(a * b for a in range(n) for b in range(2)) for i in '
     'range(1)]', 'param n\n[| sum a : Range n, b : Range 2. a * b | i : Range 1 |]'),
    ('direct sum', '', 'return marble.block_diag(marble.Matrix([[a + i + j for j in range(2)] for i in range(2)]) for a '
     'in range(3))', 'dsum a : Range 3. [| a + i + j | i, j : Range 2 |]'),
    ('pairs', '', 'return [p[0] * 10 + p[1] for p in itertools.product(range(2), range(3))]',
     '[| p.1 * 10 + p.2 | p : Range 2 * Range 3 |]'),
    ('a named list of tuples', 'n: marble.Size', 'W = [(s, d) for s in range(n) for d in range(3)]\n'
     'return [a[0] + a[1] for a in W]', 'param n\ntype W = Range n * Range 3\n[| a.1 + a.2 | a : W |]'),
    ('nested tuples', 'n: marble.Size', 'W = [(s, d) for s in range(n) for d in range(3)]\n'
     'return [[a[1] + b[0][1] for b in itertools.product(W, W)] for a in W]',
     'param n\ntype W = Range n * Range 3\n[| a.2 + b.1.2 | a : W, b : W * W |]'),
    ('a named range', '', 'Q = range(9)\nreturn [q for q in Q]', 'type Q = Range 9\n[| q | q : Q |]'),
    ('an Integer table', '', 'w = [4, -1, 0]\nreturn [w[i] for i in range(3)]',
     'table w : Range 3 -> Index = (4, -1, 0)\n[| w[i] | i : Range 3 |]'),
    ('a Number table', '', 'w = [1/6, 1/6, 2/3]\nreturn [w[i] for i in range(3)]',
     'table w : Range 3 -> Value = (1/6, 1/6, 2/3)\n[| w[i] | i : Range 3 |]'),
    ('a Number table of integers', '', 'w = [Fraction(1), Fraction(2)]\nreturn [w[i] for i in range(2)]',
     'table w : Range 2 -> Value = (1, 2)\n[| w[i] | i : Range 2 |]'),
    ('a table over pairs', '', 'A = [[1, 0], [0, -1]]\nreturn [[A[i][j] for j in range(2)] for i in range(2)]',
     'table A : Range 2 * Range 2 -> Index = (1, 0, 0, -1)\n[| A[i, j] | i, j : Range 2 |]'),
    ('literals read from the source', '', 'return [0.1 + 1e-3 + 2j + 1j + 2 ** 100 + 0.5j for i in range(1)]',
     '[| 0.1 + 1e-3 + 2 * im + im + 2^100 + 0.5 * im | i : Range 1 |]'),
    ('integer operators', '', 'return [(i // 2) + (i % 3) + (i ^ 1) + (i & 2) + (i >> 1) + (i << 1) - i ** 2 for i in '
     'range(4)]', '[| (i div 2) + (i mod 3) + (i xor 1) + (i & 2) + (i >> 1) + (i << 1) - i^2 | i : Range 4 |]'),
    ('a bit', '', 'return [(i >> 1) & 1 for i in range(4)]', '[| bit(i, 1) | i : Range 4 |]'),
    ('parity', '', 'return [i.bit_count() % 2 + ((i + 1).bit_count() & 1) for i in range(4)]',
     '[| parity(i) + parity(i + 1) | i : Range 4 |]'),
    ('number functions', '', 'return [marble.sqrt(i) + marble.exp(i) + marble.log(i + 1) + marble.conjugate(1j) + '
     'marble.root_of_unity(i, 8) + marble.pi + marble.i for i in range(2)]',
     '[| sqrt(i) + exp(i) + log(i + 1) + conj(im) + phase(i, 8) + pi + im | i : Range 2 |]'),
    ('matrix functions', '', 'A = marble.Matrix([[i + 2 * j for j in range(2)] for i in range(2)])\n'
     'return marble.kron(marble.kron(A, marble.transpose(A)), marble.conjugate_transpose(A)) + '
     'marble.kron(A, marble.conjugate(A))',
     "def A = [| i + 2 * j | i, j : Range 2 |]\nA kron transpose(A) kron A' + A kron conj(A)"),
    ('a conditional', '', 'return [1 if i == 0 else 2 if i == 1 else 3 for i in range(3)]',
     '[| if i == 0 then 1 else if i == 1 then 2 else 3 | i : Range 3 |]'),
    ('conditions', '', 'return [(i > 0 and not i == 2 or i != 3) * 1 for i in range(4)]',
     '[| [i > 0 and not i == 2 or i != 3] * 1 | i : Range 4 |]'),
    ('comparisons of tuples', '', 'return [[(a == b) * 1 for b in itertools.product(range(2), range(2))] for a in '
     'itertools.product(range(2), range(2))]', '[| [a == b] * 1 | a, b : Range 2 * Range 2 |]'),
    ('negation', '', 'return [-i - -1 for i in range(2)]', '[| -i - -1 | i : Range 2 |]'),
    ('a helper', 'n: marble.Size', 'def f(k):\n    return k * k\nreturn [f(i) for i in range(n)]',
     'param n\ndef f(k) = k * k\n[| f(i) | i : Range n |]'),
    ('a lambda', 'n: marble.Size', 'f = lambda k: 2 * k\nreturn [f(i) for i in range(n)]',
     'param n\ndef f(k) = 2 * k\n[| f(i) | i : Range n |]'),
    ('a helper that returns a condition', '', 'def same(a, b):\n    return a == b\n'
     'return [[same(i, j) * 2 for j in range(2)] for i in range(2)]',
     'def same(a, b) = [a == b]\n[| same(i, j) * 2 | i, j : Range 2 |]'),
    ('a local value', 'n: marble.Size', 'x = n + 1\nreturn [x for i in range(n)]',
     'param n\ndef x = n + 1\n[| x | i : Range n |]'),
    ('a local size', 'n: marble.Size', 'M = 2 * n\nreturn [1 for i in range(M)]',
     'param n\ndef M = 2 * n\n[| 1 | i : Range M |]'),
    ('a Number input', 'n: marble.Size, t: marble.Number', 'return [t * i for i in range(n)]',
     'param n\nconst t\n[| t * i | i : Range n |]'),
    ('a required size', 'n: marble.Size', 'marble.require(n >= 2)\nreturn [i for i in range(n)]',
     'param n >= 2\n[| i | i : Range n |]'),
]


@pytest.mark.parametrize('name, signature, body, mb', SPELLINGS, ids=[s[0] for s in SPELLINGS])
def test_the_python_spelling_translates_to_the_marble_program(tmp_path, name, signature, body, mb):
    assert translated(program_of(tmp_path, body, signature)) == marble_program(mb)


@pytest.mark.parametrize('name, signature, body, mb', SPELLINGS, ids=[s[0] for s in SPELLINGS])
def test_the_marble_program_printed_as_python_translates_back(tmp_path, name, signature, body, mb):
    program = marble_program(mb)
    module = load(tmp_path, program_text(program, 'p'))
    assert translated(module.p) == program


def test_the_printer_writes_python_s_spelling():
    text = program_text(marble_program('param n\nconst t\n[| [i == j] * t * bit(j, 1) | i, j : Qubits n |] '
                                       "+ (sum k : Range n. k) * [| 1 | i, j : Qubits n |]'"))
    assert 'def program(n: marble.Size, t: marble.Number):' in text
    assert 'marble.Matrix([[(i == j) * t * ((j >> 1) & 1) for j in range(2 ** n)] for i in range(2 ** n)])' in text
    assert 'sum(k for k in range(n)) * marble.conjugate_transpose(marble.Matrix(' in text
