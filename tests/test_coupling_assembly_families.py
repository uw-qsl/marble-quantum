"""Generated families of the coupling and the assembly: Carleman matrices of the D1Q3 and D1Q5 collisions and of
the D2Q9 eval program at several relaxation rates (the coupling on a reducing subspace among the results or not),
and periodic P1 and Q4 assemblies (stiffness, mass, the eval's elasticity and inclusion forms) at n = 1, 2, 3 and
100. Each is compiled and lowered (every lowered result's count compared with its circuit), and its headline and
frontier are the recorded ones (family_cases/coupling_assembly.json): the families that checked the coupling's and
the assembly's port for identity stay as a test. Each is also lowered under a cost model that counts Cliffords, and
sums of random blocks (the block families' shapes, whose sum classes take coupled results) are lowered under both
models: every lowered result's count is compared with its circuit there, so a rotation counted as one gate class and
written as another is a fault."""
import json
from pathlib import Path

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = json.loads((Path(__file__).parent / 'family_cases' / 'coupling_assembly.json').read_text(encoding='utf-8'))

CARLEMAN = '''const omega
type Q = Range {q}
table cx : Q -> Index = ({cx})
table w  : Q -> Value = ({w})
def dot(a, b) = cx[a] * cx[b]
def A(a, b) = (1 - omega) * [a == b] + omega * w[a] * (1 + 3 * dot(a, b))
def B(a, b, c) = omega * w[a] * (9/2 * dot(a, b) * dot(a, c) - 3/2 * dot(b, c))
[| [x.1 == {q} and y.1 == {q}] * A(x.2, y.2)
   + [x.1 == {q} and y.1 < {q}] * B(x.2, y.1, y.2)
   + [x.1 < {q} and y.1 < {q}] * A(x.1, y.1) * A(x.2, y.2)
   | x, y : Range {q1} * Q |]
'''
D1Q5 = CARLEMAN.format(q=5, q1=6, cx='0, 1, -1, 2, -2', w='1/3, 1/6, 1/6, 1/6, 1/6')
D1Q3 = CARLEMAN.format(q=3, q1=4, cx='0, 1, -1', w='2/3, 1/6, 1/6')
P1 = '''param n
table kel : Range 2 * Range 2 -> Value = ({a}, {b}, {b}, {a})
table ox : Range 2 -> Index = (0, 1)
def G = [| [x == (e.1 + ox[e.2]) mod 2^n] | x : Qubits n, e : Qubits n * Range 2 |]
def D = [| [e.1 == f.1] * kel[e.2, f.2] | e, f : Qubits n * Range 2 |]
G @ D @ G'
'''
Q4 = '''param n
table kel : Range 4 * Range 4 -> Value = ({k})
table ox : Range 4 -> Index = (0, 1, 0, 1)
table oy : Range 4 -> Index = (0, 0, 1, 1)
def G = [| [x.1 == (e.1 + ox[e.3]) mod 2^n and x.2 == (e.2 + oy[e.3]) mod 2^n]
          | x : Qubits n * Qubits n, e : Qubits n * Qubits n * Range 4 |]
def D = [| [e.1 == f.1 and e.2 == f.2] * kel[e.3, f.3] | e, f : Qubits n * Qubits n * Range 4 |]
G @ D @ G'
'''
STIFFNESS = '2/3, -1/6, -1/6, -1/3, -1/6, 2/3, -1/3, -1/6, -1/6, -1/3, 2/3, -1/6, -1/3, -1/6, -1/6, 2/3'
MASS = '4/9, 2/9, 2/9, 1/9, 2/9, 4/9, 1/9, 2/9, 2/9, 1/9, 4/9, 2/9, 1/9, 2/9, 2/9, 4/9'
SIZES = [{'n': '1'}, {'n': '2'}, {'n': '3'}, {'n': '100'}]


def programs():
    """(name, source or None, eval file or None, sizes, consts)."""
    out = []
    for omega in ('1/2', '2/3', '1', '5/4', '3/2', '7/4', '19/10'):
        out.append((f'coupling:d1q5:{omega}', D1Q5, None, [{}], {'omega': omega}))
        out.append((f'coupling:d1q3:{omega}', D1Q3, None, [{}], {'omega': omega}))
    for omega in ('1', '3/2', '7/4'):
        out.append((f'coupling:d2q9:{omega}', None, 'lbm_carleman_second_order_d2q9', [{}], {'omega': omega}))
        out.append((f'coupling:d2q9-lattice:{omega}', None, 'lbm_carleman_second_order_d2q9_lattice',
                    [{'n': '1'}, {'n': '3'}], {'omega': omega}))
    for a, b in (('1', '-1'), ('2', '-1'), ('1/3', '1/6'), ('3', '-2')):
        out.append((f'assembly:p1:{a},{b}', P1.format(a=a, b=b), None, SIZES, {}))
    for name, k in (('stiffness', STIFFNESS), ('mass', MASS)):
        out.append((f'assembly:q4:{name}', Q4.format(k=k), None, SIZES, {}))
    for stem in ('fem_q4_poisson_periodic', 'fem_q4_poisson_periodic_inclusion', 'fem_q4_elasticity_periodic',
                 'fem_q4_elasticity_periodic_inclusion'):
        out.append((f'assembly:{stem}', None, stem, SIZES[:3], {}))
    return out


CASES = [pytest.param(name, source, file, size, consts, id=f'{name} {json.dumps(size, sort_keys=True)}')
         for name, source, file, sizes, consts in programs() for size in sizes]


def test_every_case_is_recorded():
    assert sorted(f'{name} {json.dumps(size, sort_keys=True)}' for name, _, _, sizes, _ in programs()
                  for size in sizes) == sorted(EXPECTED)


@pytest.mark.parametrize('name, source, file, size, consts', CASES)
def test_family_compiles_to_its_record(tmp_path, name, source, file, size, consts):
    if file:
        path = ROOT / 'eval' / 'programs' / f'{file}.mb'
    else:
        path = tmp_path / 'program.mb'
        path.write_text(source)
    core = core_mlir.program(marble.check_file(path))
    report, _, diagnostics, failed = compiler.compile(core, {k: [v] for k, v in size.items()}, consts, lower=True)
    assert not failed, diagnostics
    frontier = json.loads(report)['frontier']
    head = frontier[0]
    expected = EXPECTED[f'{name} {json.dumps(size, sort_keys=True)}']
    assert head['realization'] == expected['realization']
    assert head['alpha']['expression'] == expected['alpha']
    assert head['alpha']['at'] == expected['alpha_at']
    assert (head['t']['at'], head['r']['at'], head['qubits']['at']) == (expected['t'], expected['r'],
                                                                        expected['qubits'])
    assert [f['realization'] for f in frontier] == expected['frontier']
    _, _, diagnostics, failed = compiler.compile(core, {k: [v] for k, v in size.items()}, consts, lower=True,
                                                 cost='clifford+t@1e-10')
    assert not failed, diagnostics


class MT19937:
    """std::mt19937, so that the blocks are the C++ fixture's (BlocksFixture.h's random)."""

    def __init__(self, seed):
        self.state = [seed & 0xffffffff]
        for i in range(1, 624):
            self.state.append((1812433253 * (self.state[-1] ^ (self.state[-1] >> 30)) + i) & 0xffffffff)
        self.index = 624

    def __call__(self):
        if self.index == 624:
            for i in range(624):
                y = (self.state[i] & 0x80000000) | (self.state[(i + 1) % 624] & 0x7fffffff)
                self.state[i] = self.state[(i + 397) % 624] ^ (y >> 1) ^ (0x9908b0df if y & 1 else 0)
            self.index = 0
        y = self.state[self.index]
        self.index += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9d2c5680
        y ^= (y << 15) & 0xefc60000
        return (y ^ (y >> 18)) & 0xffffffff


def random_block(seed):
    gen = MT19937(seed)
    block = [[gen() % 7 - 3 for _ in range(2)] for _ in range(2)]
    block[0][0] = 1 + seed % 3  # not a zero block
    return block


def block_sum(levels, terms):
    """Σ_k E(r_k, c_k) ⊗ X_k ⊗ I_N with 2 × 2 blocks X_k, as BlocksFixture.h's program writes it."""
    level = f'!marble.matrix<["{levels}"], ["{levels}"]>'
    block = '!marble.matrix<["2"], ["2"]>'
    identity = '!marble.matrix<["N"], ["N"]>'
    whole = f'!marble.matrix<["{levels}", "2", "N"], ["{levels}", "2", "N"]>'
    out = ['marble.program "N >= 1" {', f'  %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : {identity}']
    for k, (_, _, values) in enumerate(terms):
        listed = ', '.join(f'"{v}"' for row in values for v in row)
        out.append(f'  marble.table @m{k} : scalar ["4"] = [{listed}]')
    for k, (row, col, _) in enumerate(terms):
        out.append(f'  %e{k} = marble.comp "i", "j" (#marble.scalar<"[$i == {row}] * [$j == {col}]">) : {level}')
        out.append(f'  %x{k} = marble.comp "i", "j" (#marble.scalar<"@m{k}{{$i * 2 + $j}}">) : {block}')
        out.append(f'  %k{k} = marble.kron %e{k}, %x{k}, %id : ({level}, {block}, {identity}) -> {whole}')
    names = ', '.join(f'%k{k}' for k in range(len(terms)))
    out.append(f'  %sum = marble.add {names} : ({", ".join([whole] * len(terms))}) -> {whole}')
    out.append(f'  marble.return %sum : {whole}')
    return '\n'.join(out) + '\n}'


PATTERNS = {'two apart': (3, [(0, 2), (1, 0)]), 'three': (3, [(0, 0), (2, 2), (0, 2)]),
            'upper three': (3, [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]),
            'one missing': (3, [(r, c) for r in range(3) for c in range(3) if (r, c) != (2, 1)]),
            'two by two': (2, [(0, 0), (0, 1), (1, 0), (1, 1)])}
# The first seed of each pattern is the C++ fixture's (BlocksTest.cpp); 'two apart' at 40 is the witness of a coupled
# rotation's angle written from a list the writer no longer held.
SEEDS = {'two apart': (40, 50, 60), 'three': (42, 52, 62), 'upper three': (10, 70, 80), 'one missing': (30, 90, 100),
         'two by two': (1, 110, 120)}
BLOCK_CASES = [pytest.param(name, seed, cost, id=f'{name} {seed} {cost}') for name in PATTERNS for seed in SEEDS[name]
               for cost in ('t+r', 'clifford+t@1e-10')]


@pytest.mark.parametrize('name, seed, cost', BLOCK_CASES)
def test_random_block_sums_write_what_they_count(name, seed, cost):
    levels, places = PATTERNS[name]
    terms = [(r, c, random_block(seed + k)) for k, (r, c) in enumerate(places)]
    report, _, diagnostics, failed = compiler.compile(block_sum(levels, terms), {'N': ['1', '2', '3']}, {}, lower=True,
                                                      cost=cost)
    assert not failed, diagnostics
    assert json.loads(report)['frontier']


def test_random_block_sums_reach_coupled_results():
    """The block sums above take coupled results (the class the count-against-circuit check covers)."""
    coupled = 0
    for name, (levels, places) in PATTERNS.items():
        terms = [(r, c, random_block(SEEDS[name][0] + k)) for k, (r, c) in enumerate(places)]
        report, _, diagnostics, failed = compiler.compile(block_sum(levels, terms), {'N': ['1']}, {}, lower=False)
        assert not failed, diagnostics
        coupled += any('coupled' in f['realization'] for f in json.loads(report)['frontier'])
    assert coupled >= 1
