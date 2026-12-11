"""MARBLE's numbers: every operation with its mathematical value, conventions
only where mathematics gives none (x/0 = 0, log 0 = 0, x div 0 = 0, x mod 0 = x, phase(e, 0) = 1, a lookup outside its
table is 0). Negative exponents are fractions: 2^(-k) is 1/2^k, so h = 2^(-n) gives 1/h^2 = 4^n (not 1/0).

Three implementations are held to each other: the program's value written by hand in closed form here; the
independent oracle (numbers_oracle.py, the expanded surface program by the stated semantics); and MARBLE, its front end's
denotation and its compiled circuits."""
import cmath
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from marble_quantum.limits import MAX_DIM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tests'))
import corpus_compile as CC  # noqa: E402
import numbers_oracle as O  # noqa: E402
from numbers_circuits import circuit  # noqa: E402


def diag(f):
    return lambda i, j: f(i) if i == j else 0


def by_hand(want, rows, cols=None):
    cols = rows if cols is None else cols
    return np.array([[complex(want(i, j)) for j in range(cols)] for i in range(rows)])


# (name, program, parameters, consts, the value by hand at those, its rows): programs people write, each reaching a
# negative exponent, a fraction in a floor or a comparison, a real power, or a convention's neighbourhood
PROGRAMS = [
    ('2^(-i)', 'param N\n[| [i == j] * 2^(-i) | i, j : Range N |]', {'N': 4}, {}, diag(lambda i: 2.0 ** -i), 4),
    ('h = 2^(-n), 1/h^2', 'param n\ndef h = 2^(-n)\n[| [i == j] * (1 / h^2) | i, j : Qubits n |]', {'n': 2}, {},
     diag(lambda i: 16.0), 4),
    ('Laplacian by h', 'param n\ndef h = 2^(-n)\n'
     '[| (1 / h^2) * ([j == (i + 1) mod 2^n] - 2 * [i == j] + [j == (i - 1) mod 2^n]) | i, j : Qubits n |]',
     {'n': 2}, {}, lambda i, j: 16.0 * ((j == (i + 1) % 4) - 2 * (i == j) + (j == (i - 1) % 4)), 4),
    ('i^(1-j)', 'param N\n[| i^(1 - j) | i, j : Range N |]', {'N': 4}, {},
     lambda i, j: 0.0 if i == 0 and j > 1 else float(i) ** (1 - j), 4),
    ('(i+1)^(-1)', 'param N\n[| [i == j] * (i + 1)^(-1) | i, j : Range N |]', {'N': 4}, {},
     diag(lambda i: 1 / (i + 1)), 4),
    ('(-2)^(-i)', 'param N\n[| [i == j] * (-2)^(-i) | i, j : Range N |]', {'N': 4}, {}, diag(lambda i: (-2.0) ** -i), 4),
    ('2^(n-1) at n = 0', 'param n\n[| [i == j] * 2^(n - 1) | i, j : Qubits n |]', {'n': 0}, {}, diag(lambda i: 0.5), 1),
    ('a table to -1', 'param N\ntable w : Range 4 -> Index = (1, 2, 4, 8)\n'
     '[| [i == j] * w[i mod 4]^(-1) | i, j : Range N |]', {'N': 4}, {}, diag(lambda i: 1 / [1, 2, 4, 8][i]), 4),
    ('sum of 2^(-k)', 'param N\n[| [i == j] * (sum k : Range N. [k <= i] * 2^(-k)) | i, j : Range N |]', {'N': 4}, {},
     diag(lambda i: sum(2.0 ** -k for k in range(i + 1))), 4),
    ('Toeplitz 2^(i-j)', 'param N\n[| 2^(i - j) | i, j : Range N |]', {'N': 4}, {}, lambda i, j: 2.0 ** (i - j), 4),
    ('decay 2^-|i-j|', 'param N\n[| 2^(-(i - j)) * [i >= j] + 2^(-(j - i)) * [i < j] | i, j : Range N |]', {'N': 4},
     {}, lambda i, j: 2.0 ** -abs(i - j), 4),
    ('a const to -i', 'param N\nconst r\n[| [i == j] * r^(-i) | i, j : Range N |]', {'N': 4}, {'r': Fraction(3)},
     diag(lambda i: 3.0 ** -i), 4),
    ('0.5^(i-1)', 'param N\n[| [i == j] * 0.5^(i - 1) | i, j : Range N |]', {'N': 4}, {}, diag(lambda i: 0.5 ** (i - 1)),
     4),
    ('i^0, 0^0 = 1', 'param N\n[| [i == j] * i^0 | i, j : Range N |]', {'N': 4}, {}, diag(lambda i: 1), 4),
    ('x^(1/2)', 'param N\n[| [i == j] * i^(1/2) | i, j : Range N |]', {'N': 4}, {}, diag(math.sqrt), 4),
    ('x^0.5', 'param N\n[| [i == j] * i^0.5 | i, j : Range N |]', {'N': 4}, {}, diag(math.sqrt), 4),
    ('x^alpha', 'param N\nconst alpha\n[| [i == j] * (i + 1)^alpha | i, j : Range N |]', {'N': 4},
     {'alpha': Fraction(3, 2)}, diag(lambda i: (i + 1) ** 1.5), 4),
    ('0^t = 0', 'param N\n[| [i == j] * i^(1/3) | i, j : Range N |]', {'N': 4}, {}, diag(lambda i: i ** (1 / 3)), 4),
    ('(-8)^(1/3), principal', 'param N\n[| [i == j] * (-8)^(1/3) | i, j : Range N |]', {'N': 1}, {},
     diag(lambda i: cmath.exp(cmath.log(-8) / 3)), 1),
    ('a power in a comparison', 'param n >= 1\n[| [i < 2^(n - 1)] * [i == j] | i, j : Qubits n |]', {'n': 2}, {},
     diag(lambda i: 1.0 if i < 2 else 0.0), 4),
    ('1/0 = 0', 'param N\n[| [i == j] * (1 / i) | i, j : Range N |]', {'N': 4}, {}, diag(lambda i: 0 if i == 0 else 1 / i),
     4),
    ('sqrt(i - 1)', 'param N\n[| [i == j] * sqrt(i - 1) | i, j : Range N |]', {'N': 4}, {},
     diag(lambda i: cmath.sqrt(i - 1)), 4),
    ('(i - 1) div 2, the floor', 'param N\n[| [i == j] * ((i - 1) div 2) | i, j : Range N |]', {'N': 4}, {},
     diag(lambda i: (i - 1) // 2), 4),
    ('i / 2', 'param N\n[| [i == j] * i / 2 | i, j : Range N |]', {'N': 4}, {}, diag(lambda i: i / 2), 4),
]
IDS = [p[0] for p in PROGRAMS]


@pytest.mark.parametrize('name, text, params, consts, want, rows', PROGRAMS, ids=IDS)
def test_the_oracle_gives_each_program_its_mathematical_value(name, text, params, consts, want, rows):
    got = O.matrix(text, params, consts)
    assert np.allclose(got, by_hand(want, rows), atol=1e-12), f'{name}: {np.round(got, 4)}'


# The corpus's programs whose meaning depends on the numbers' convention: each reaches a negative exponent. W01 is the
# zero warning's sample (i^(i - 1)), and L30 is on n >= 1, where its most significant digit is; the oracle, the front
# end and the circuits give these texts their value.
OLD_W01 = 'param n\n[| [i == j] * 2^(i - 1) | i, j : Range n |]\n'  # 2^(i - 1) at i = 0 is 1/2


def test_the_programs_whose_meaning_changes_have_their_new_value():
    def every(text, params):
        oracle = O.matrix(text, params)
        front = np.asarray(marble.evaluate_with_doubles(marble.check_source(text), params, {}).matrix, dtype=complex)
        assert np.allclose(front, oracle), f'{text} at {params}: the front end'
        got, why = circuit(text, params, {})
        assert why is None and np.allclose(got, oracle, atol=1e-6), f'{text} at {params}: the circuits, {why}'
        return oracle
    for n in (1, 2, 3):
        assert np.allclose(np.diag(every(OLD_W01, {'n': n})), [2.0 ** (i - 1) for i in range(n)])


@pytest.mark.parametrize('name, text, params, consts, want, rows', PROGRAMS, ids=IDS)
def test_marble_gives_each_program_its_mathematical_value(name, text, params, consts, want, rows):
    prog = marble.check_source(text)
    got = np.asarray(marble.evaluate_with_doubles(prog, params, consts).matrix, dtype=complex)
    assert np.allclose(got, O.matrix(text, params, consts), atol=1e-9), f'{name}: {np.round(got, 4)}'


# The dense test oracles' reach: the denotation holds at most MAX_DIM rows and as many columns, and the oracle here is
# run on at most DENSE_ENTRIES entries (it evaluates the expanded program entry by entry).
DENSE_ENTRIES = 1 << 14
# The eval's programs whose matrix is past that reach already at their least size; the eval checks them by columns
# against hand-written references (tools/eval_columns.py), and test_the_programs_left_out_are_past_the_dense_oracles
# holds this list to what the programs are.
PAST_THE_DENSE_ORACLES = {
    'R00:lbm_d3q27_carleman', 'R00:lbm_d3q27_carleman_quarter', 'R02:lbm_d3q27_quadratic',
    'R02:lbm_d3q27_quadratic_lattice', 'R03:lbm_d3q27_quadratic_tiled', 'R03:lbm_d3q27_quadratic_tiled_lattice',
    'R28:kinetic_first_quantized',
}


def dense(prog, size: dict) -> bool:
    """Whether both dense oracles hold the program's matrix at `size`."""
    rows, cols = (math.prod(CC.extents(t, size)) for t in (prog.result_type.out, prog.result_type.inp))
    return max(rows, cols) <= MAX_DIM and rows * cols <= DENSE_ENTRIES


def eval_entries():
    """(id, path, its first simulated size, consts) of each eval program the ledger simulates."""
    for run in json.loads((ROOT / 'eval/expected.json').read_text())['runs']:
        for entry in run['programs']:
            if entry.get('simulate') and not run.get('refused') and not entry.get('refused'):
                consts = {k: Fraction(v) for k, v in entry.get('consts', {}).items()}
                key = f"{run['id']}:{Path(entry['file']).stem}"
                yield key, ROOT / 'eval' / entry['file'], entry['simulate'][0], consts


def corpus_points():
    """Each program of the language corpus at its first two sizes the dense oracles hold, with consts at 1/2; each
    eval program at its first simulated size (where that is past the oracles, the test takes the least size)."""
    for path in sorted((ROOT / 'tests/programs/corpus').glob('*.mb')):
        try:
            prog = marble.check_file(path)
            points = [size for size in CC.points(prog) if dense(prog, size)][:2]
        except Exception:  # the corpus's refused programs (test_compile_corpus checks them)
            continue
        for size in points:
            yield pytest.param(path, size, {c: Fraction(1, 2) for c in prog.constants}, id=f'{path.stem}:{size}')
    for key, path, size, consts in eval_entries():
        if key not in PAST_THE_DENSE_ORACLES:
            yield pytest.param(path, size, consts, id=key)


@pytest.mark.parametrize('path, size, consts', list(corpus_points()))
def test_the_oracle_is_the_denotation_on_the_corpora(path, size, consts):
    """Every corpus and eval program: the oracle and the front end's denotation agree."""
    prog = marble.check_file(path)
    size = next((s for s in (size, *CC.points(prog)[:1]) if dense(prog, s)), None)
    assert size is not None, f'{path.stem}: past the dense oracles at its least size'
    want = np.asarray(marble.evaluate_with_doubles(prog, size, consts).matrix, dtype=complex)
    got = O.matrix(path, size, consts)
    assert got.shape == want.shape and np.allclose(got, want, atol=1e-9)


def test_the_programs_left_out_are_past_the_dense_oracles():
    """PAST_THE_DENSE_ORACLES is exactly the eval's simulated programs past the oracles at their least size, and every
    corpus program that checks has a size within them."""
    past = set()
    for key, path, _, _ in eval_entries():
        prog = marble.check_file(path)
        if not dense(prog, CC.points(prog)[0]):
            past.add(key)
    assert past == PAST_THE_DENSE_ORACLES
    for path in sorted((ROOT / 'tests/programs/corpus').glob('*.mb')):
        try:
            prog = marble.check_file(path)
        except MarbleError:
            continue
        assert any(dense(prog, size) for size in CC.points(prog)), path.stem


@pytest.mark.parametrize('name, text, params, consts, want, rows', PROGRAMS, ids=IDS)
def test_the_compiled_circuits_give_each_program_its_value(name, text, params, consts, want, rows):
    got, why = circuit(text, params, consts)
    assert why is None, f'{name}: {why}'
    assert np.allclose(got, O.matrix(text, params, consts), atol=1e-6), f'{name}: {np.round(got, 4)}'


# The numbers' fuzzer's finds (tools/fuzz_numbers.py), each held to the oracle by the front end and the circuits: the
# principal branch at a negative real made by a negation; and what the promotion rule keeps: an integer by its form in a
# position, and a number power whose exponent no comparison reads.
FUZZ_PRELUDE = 'param N >= 1\nconst c\ntable w : Range 4 -> Value = (1, -2, 1/2, 3)\n'
FUZZ_FINDS = [
    '((-2 ^ (1/2)) ^ 0.5)',
    '((-1) ^ ((j - (1/2)) ^ (-1/2)))',  # |(-1)^t| of a complex t is no 1, so α is not 1
    'sqrt(sqrt((-1)))',  # the parts of a complex root
    '(i ^ sqrt((-2)))',  # a power to a complex exponent, by its parts
    'w[N * (-2)]',
    '[i == j] * bit(j, N div 2)',
    '[j == i + [i > 0]]',
    '[j == (if i < 1 then i else i - 1)]',
    'w[if i < 1 then 0 else 1]',
    '[j == (sum k : Range N. [k < i])]',
    # a bracket or an `if` in a power's operand is an Index to the compiler too: they compiled to the fraction
    '[i > 0] * [j == 2 ^ ([i > 0] - 1)]',
    '[i > 0] * [j == 2 ^ (([i > 0] mod 2) - 1)]',
    '[i > 0] * ((i + 4) div (2 ^ (([i > 0] mod 2) - 1)))',
    '[i > 0] * [j == 2 ^ (((sum k : {k : Range 3 | k < i}. 1) mod 3) - 1)]',
    '((N - 1, (-2) ^ i).2)',
    '(2 ^ ([i > 0] - 1)) + (-3/2)',  # a number power: at N = 1 its bracket must not fold, nor be read as an Index's
    '(i + 2) ^ (if i > 0 then 0 else (-1))',
    '[i > 0] * [j == 2 ^ (if i > 1 then 1 else 0)]',
    '[j == (1 + [i >= 0]) ^ i]',
    '[j == 2 ^ [i > 0]]',
    '[i >= 1 and j == 2 ^ (i - 1)]',
    '[i < 1 or j == 2 ^ (i - 1)]',
    # an Index power is total: a guard or a pin keeps its negative exponent from being reached
    '[i > 0] * [j == 2 ^ (i - 1)]',
    'if i > 0 then [j == 2 ^ (i - 1)] else 0',
    '[i == j] * (sum k : Range N. [k == i - 1] * 2 ^ k)',
    '[i == j] * (sum k : Range N. [k == i - 2] * 3 ^ k)',
    '[i == j] * (sum k : Range N. [k == i - 1] * k * 2 ^ k)',
    '[i == j] * (sum k : {k : Range N | k == i - 1}. 2 ^ k)',
    '[i == j] * (sum k : Range N. [k == i + 1] * (i div 2 ^ (N - 1 - k)))',
    '[i == j] * (sum k : {k : Range N | i div 2 ^ (N - 1 - k) >= 0}. [k == i + 1])',
    '[j == (sum k : Range N. [k == i - 1] * 2 ^ k)]',
    '[j == (sum k : Range N. bit(i, k) * 2 ^ (N - 1 - k))]',
    '[j == (sum k : Range N. ((i div 2 ^ k) mod 2) * 3 ^ (N - 1 - k))]',
    '[j == 2 ^ [i > 0]]',
    '[j == 2 ^ (if i < 1 then 1 else 2)]',
    'w[(i mod 2) + [i > 0]]',
    '[(i, j) == (j, [i > 0])]',
    '[j == ((2 ^ 60 + 1) div [i >= 0]) - 2 ^ 60]',
    '[j == (if i > 0 then 2 ^ 70 + 1 else 1) - 2 ^ 70]',
    # a negative real base's power has its sign by its form: its angle's arccos(±1) must be decided, or no file is written
    '(exp(0.5) * phase(1, 8)) ^ (2 * i)',  # a circuit's sign: its value at i = 2 is on the branch cut, and must be decided
    '(exp(0.5) * phase((-3/2), 4)) ^ (2 * i)',
    '(-exp(1)) ^ (i - j)',
    '(-pi) ^ (i - j)',
    '(log(2) - 1) ^ (i - j)',
    '(exp(1/2) * (-3/2)) ^ (i - j)',
    '[j == (sum k : {k : Range N | k < i}. 2 ^ k)]',
    '((sum k : {k : Range N | k != i}. k) div 2)',
    '[j == 2 ^ (N - 1 - i)]',
    '[j == 1 + 2 ^ (N - 1 - i)]',
    '[j == (sum k : Range N. 1 << (N - 1 - k))]',
    '(i div 2 ^ (N - 1 - j))',
    '[i == j] * 2 ^ (N - 1 - i)',
    '[i == j] * (sum k : Range N. [k == i + 1] * 2 ^ (N - 1 - k))',
    '2 ^ ((i - 5, 0).1)',
]


@pytest.mark.parametrize('body', FUZZ_FINDS)
def test_the_fuzzers_finds(body):
    text = f'{FUZZ_PRELUDE}[| {body} | i, j : Range N |]\n'
    consts = {'c': Fraction(-3, 2)}
    for n in (1, 2, 3):
        want = O.matrix(text, {'N': n}, consts)
        front = np.asarray(marble.evaluate_with_doubles(marble.check_source(text), {'N': n}, consts).matrix,
                           dtype=complex)
        assert np.allclose(front, want, atol=1e-9), f'the front end at N = {n}: {np.round(front, 4)}'
        got, why = circuit(text, {'N': n}, consts)
        assert why is None, f'at N = {n}: {why}'
        assert np.allclose(got, want, atol=1e-6), f'the circuits at N = {n}: {np.round(got, 4)}'
