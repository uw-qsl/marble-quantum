"""Values between 2^62 and 2^63 that the compiler reads rightly keep their routes and answers: each family at 2^62 - 1
or below, at 2^62, and up to 2^63 - 1, against the answer derived by hand (the same matrix as a program with the value
reduced, whose answer is elementary).

  the symbol route     shifts by K and K + 1 mod 2^n are S^K (I + S), of norm 2, and the route's alpha is its symbol's
                       supremum sup |e^(iKt)(1 + e^(it))| = 2: a symbol member at alpha 2, at n = 4;
  a table's amounts    X(x) X(x + dx[d] mod 3) with dx = (A, -1) and A not a multiple of 3 is 2 (X0 X1 + X1 X2 + X2 X0)
                       on 3 qubits, its eigenvalues ±2 and ±6 (the X's commute): Pauli words at alpha 6 = sigma1;
  the diagonalization's shifts
                       the Hubbard torus with dx = (K, -K, 0, 0), K = 1 mod L, is the eval program's matrix: at L = 4,
                       t = 1, u = 4 its diagonalization's alpha is 8t(2 csc^2(pi/L) - 1) + uL^2/4 = 40
                       (tests/test_diagonalization.py);
  the obligations      1 / (i - A) at n = 63 divides by 0 at i = A alone: the witness i = j = A.

Each compiles report-only, lowering off (the obligations: their own report)."""
import json

import pytest

import corpus_compile  # noqa: F401  (first: MARBLE_NATIVE, via native_override)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

SYMBOL = '''param n >= 1
[| [i == (j + {k}) mod 2^n] + [i == (j + {k_next}) mod 2^n] | i,j : Qubits n |]
'''
TABLE = '''param L >= 2
table dx : Range 2 -> Index = ({a}, -1)
use pauli(Qubits L)
sum x : Range L, d : Range 2. X(x) @ X((x + dx[d]) mod L)
'''
HUBBARD = '''param L
const t, u
type Fock = Qubits (2 * L * L)
table dx : Range 4 -> Index = ({k}, -{k}, 0, 0)
table dy : Range 4 -> Index = (0, 0, 1, -1)
use pauli(Fock)
def mode(s, x, y) = s * L * L + x * L + y
(sum s : Range 2, x, y : Range L, d : Range 4.
   (t / 2 * im) * gamma0(mode(s, x, y)) @ gamma1(mode(s, (x + dx[d]) mod L, (y + dy[d]) mod L)))
+ (sum x, y : Range L. (u / 4) * Z(mode(0, x, y)) @ Z(mode(1, x, y)))
'''
OBLIGATION = 'param n >= 63\n[| [i == j] * (1 / (i - {a})) | i, j : Qubits n |]\n'


def report(source: str, targets: dict, consts: dict | None = None) -> dict:
    core = core_mlir.program(marble.check_source(source))
    return json.loads(compiler.compile(core, {p: [str(v)] for p, v in targets.items()}, consts or {}, False, False,
                                       False)[0])


def members(rep: dict, head: str) -> list[dict]:
    return [m for m in rep['frontier'] if m['realization'].lstrip('(').startswith(head)]


@pytest.mark.parametrize('k', [2 ** 62 - 1, 2 ** 62, 2 ** 63 - 2])
def test_the_symbol_route_at_a_large_common_shift(k):
    symbol = members(report(SYMBOL.format(k=k, k_next=k + 1), {'n': 4}), 'symbol⟨')
    assert symbol and symbol[0]['alpha']['at'] == ['2'], symbol


@pytest.mark.parametrize('a', [2 ** 62 - 2, 2 ** 62, 2 ** 62 + 1, 2 ** 63 - 1])
def test_a_large_table_amount_keeps_the_pauli_words(a):
    words = members(report(TABLE.format(a=a), {'L': 3}), 'anchored⟨')
    assert words and words[0]['alpha']['at'] == ['6'], words


@pytest.mark.parametrize('k', [2 ** 62 - 3, 2 ** 62 + 1, 2 ** 63 - 3])
def test_the_diagonalization_at_large_table_shifts(k):
    diagonalization = members(report(HUBBARD.format(k=k), {'L': 4}, {'t': '1', 'u': '4'}), 'diagonalization⟨')
    assert diagonalization and abs(float(diagonalization[0]['alpha']['decimal'][0]) - 40) < 1e-9, diagonalization


@pytest.mark.parametrize('a', [5, 2 ** 62 - 1, 2 ** 62 + 1, 2 ** 63 - 1])
def test_an_obligations_witness_at_a_large_literal(a):
    core = core_mlir.program(marble.check_source(OBLIGATION.format(a=a)))
    rep = json.loads(compiler.obligations(core, {}, False, False, True)[0])
    assert [o.get('witness') for o in rep['obligations']] == [{'n': '63', 'i': str(a), 'j': str(a)}], rep['obligations']
