"""The σ₁ certificate's gates that are met, each a closed form the compiler reaches at the stated
sizes: the headline's lo there (to the report's ten digits), and its verdicts where they are stated. A gate that is
not bounded expects the verdict "norm grows", with its witness."""
import json
import math
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
DIGITS = 1e-9  # the report's ten digits
SUP = 2.0 ** -30  # a symbol's supremum is certified to a relative 2^-32 (squared), and printed up


def gate(run, file, consts, sizes, lo, tight=None, bounded=None, hi=None, floor=False):
    """`sizes`: (parameter, values) or None for a program of no parameter; `lo`: the closed form at a size, which the
    report's lo must equal (to its ten digits), or reach where `floor` (a floor a stronger rule may beat), and `hi`:
    the closed form of the upper bound, which the report's hi must equal (the symbol's supremum is rounded up by a
    part in 2^32)."""
    return pytest.param(file, consts, sizes, lo, tight, bounded, hi, floor,
                        id=f'{run}-{Path(file).stem}-{consts or ""}{"-floor" if floor else ""}')


R01 = math.sqrt(17251 + 81 * math.sqrt(44457)) / 32
BGK = {'1': [1.5, 1.5365907429, 1.6244657241, 1.8371173071], '3/2': [2, 2.0624567933, 2.2105060348, 2.5603934758]}
LATTICES = ['d2q9', 'd3q15', 'd3q19', 'd3q27']

GATES = [
    gate('R01', 'lbm_d3q27_moment_collision', {}, None, lambda _: R01, tight=True, bounded='yes'),
    gate('R01', 'lbm_d3q27_moment_collision_lattice', {}, ('n', [1, 2]), lambda _: R01, tight=True, bounded='yes'),
    gate('R02', 'lbm_d3q27_quadratic', {}, None, lambda _: 81 * math.sqrt(10) / 8, tight=True),
    gate('R02', 'lbm_d3q27_quadratic_lattice', {}, ('n', [1]), lambda _: 81 * math.sqrt(10) / 8, tight=True),
    gate('R03', 'lbm_d3q27_quadratic_tiled', {}, None, lambda _: 243 * math.sqrt(30) / 8, tight=True),
    gate('R03', 'lbm_d3q27_quadratic_tiled_lattice', {}, ('n', [1]), lambda _: 243 * math.sqrt(30) / 8, tight=True),
    *[gate('R04', f'lbm_bgk_collision_{lattice}{suffix}', {'omega': omega}, sizes, lambda _, v=value: v, tight=True)
      for omega, values in BGK.items() for lattice, value in zip(LATTICES, values)
      for suffix, sizes in (('', None), ('_lattice', ('n', [1])))],
    gate('R06', 'lbm_quadratic_collision_d2q9', {}, None, lambda _: 6, tight=True),
    gate('R06', 'lbm_quadratic_collision_d2q9_lattice', {}, ('n', [1]), lambda _: 6, tight=True),
    gate('R07', 'lbm_advection_diffusion_equilibrium_d2q5', {'ux': '0', 'uy': '0'}, None,
         lambda _: math.sqrt(2) / 3, tight=True),
    gate('R07', 'lbm_advection_diffusion_equilibrium_d2q5_lattice', {'ux': '0', 'uy': '0'}, ('n', [1]),
         lambda _: math.sqrt(2) / 3, tight=True),
    gate('R13', 'advection_diffusion_periodic_unit_interval', {'a': '4', 'b': '1'}, ('n', [1, 2, 3]),
         lambda n: 4.0 ** (n + 1), bounded='no'),
    gate('R16', 'laplacian_periodic_3d', {}, ('n', [1, 2]), lambda _: 12, tight=True),
    gate('R16', 'second_derivative_order4_periodic', {}, ('n', [1, 2, 3]), lambda _: 16 / 3),
    gate('R17', 'laplacian_periodic_unit_interval', {}, ('n', [1, 2, 3]), lambda n: 4.0 ** (n + 1), bounded='no'),
    gate('R28', 'kinetic_first_quantized', {}, ('np', [2, 3, 4]), lambda m: 3 * (2 ** (m - 1) - 1) ** 2, tight=True,
         bounded='no'),
    # the trace bound at k = 1 (Parseval's, for a circulant), 2^n·√(Σ_d c_d²) from where the offsets are distinct: a
    # floor, which the characters beat
    gate('R15', 'first_derivative_order4_unit_interval', {}, ('n', [3, 4, 5]), lambda n: 2.0 ** n * math.sqrt(65 / 72),
         bounded='no', floor=True),
    gate('R15', 'first_derivative_order6_unit_interval', {}, ('n', [4, 5]),
         lambda n: 2.0 ** n * math.sqrt(2 * (9 / 16 + 9 / 400 + 1 / 3600)), bounded='no', floor=True),
    # the characters at 2π·p/256 (n ≥ 8), the symbol's supremum above (a(t) = 2b(cos t − 1) − i a sin t: sup
    # 8/√3 at cos t = −1/3 for a = 4, b = 1)
    gate('R12', 'advection_diffusion_periodic', {'a': '4', 'b': '1'}, ('n', [8, 9, 10]), lambda _: 4.6187857222,
         tight=True, bounded='yes', hi=lambda _: 8 / math.sqrt(3)),
    gate('R14', 'first_derivative_order4_periodic', {}, ('n', [8, 9, 10]), lambda _: 1.3721953556, tight=True,
         bounded='yes', hi=lambda _: 1.3722219798),
    gate('R14', 'first_derivative_order6_periodic', {}, ('n', [8, 9, 10]), lambda _: 1.5859698404, tight=True,
         bounded='yes', hi=lambda _: 1.5859783963),
    gate('R15', 'first_derivative_order4_unit_interval', {}, ('n', [8, 9]), lambda n: 2.0 ** n * 1.3721953556,
         tight=True, bounded='no', hi=lambda n: 2.0 ** n * 1.3722219798),
    gate('R15', 'first_derivative_order6_unit_interval', {}, ('n', [8, 9]), lambda n: 2.0 ** n * 1.5859698404,
         tight=True, bounded='no', hi=lambda n: 2.0 ** n * 1.5859783963),
    # an entry at a corner, −(σ²N² + r) at (0, 0) (N = 3, 5, 8: 0.41, 1.05, 2.61), a floor the vectors beat
    # the alternating vector, 2σ²N² − σ²N + r (the tapered one beats it)
    gate('R18', 'black_scholes_log_price', {'sigma': '1/5', 'r': '1/20'}, ('N', [3, 5, 8]),
         lambda m: (2 / 25) * m * m - m / 25 + 1 / 20, tight=True, bounded='no', floor=True),
    # the stripe, alternating in x and uniform in y, an eigenvector of the periodic Q4 Poisson matrix (σ₁ = α = 4)
    gate('R09', 'fem_q4_poisson_periodic', {}, ('n', [1, 2, 3, 6]), lambda _: 4, tight=True, bounded='yes'),
    # the stripe on the stiff phase's box, 4(3M⁴ + 12M³ + 14M² + 4M + 17)/(M² + 2M + 2)², M = 2^(n−1) − 1
    gate('R09', 'fem_q4_poisson_periodic_inclusion', {}, ('n', [2, 3, 4, 5]),
         lambda n: 4 * (3 * (2 ** (n - 1) - 1) ** 4 + 12 * (2 ** (n - 1) - 1) ** 3 + 14 * (2 ** (n - 1) - 1) ** 2
                        + 4 * (2 ** (n - 1) - 1) + 17) / ((2 ** (n - 1) - 1) ** 2 + 2 * (2 ** (n - 1) - 1) + 2) ** 2,
         tight=True, bounded='yes', floor=True),
    # the product state (1/2, 0, √3/2) of the ring, 5n/4 (J = h = 1); r ≤ √2/(5/4); and (1/4, 0, √15/4) of the torus
    gate('R22', 'tfim_ring', {'J': '1', 'h': '1'}, ('n', [3, 4, 5, 100]), lambda n: 5 * n / 4, tight=True),
    gate('R23', 'tfim_torus', {'J': '1', 'h': '1'}, ('L', [2, 3, 4, 10]), lambda m: 17 * m * m / 8, tight=True),
    # the alternating vector of a queue, 5(1 − 2^−b) (λ = 1, μ = 3/2)
    gate('R29', 'queue_mm1', {'lam': '1', 'mu': '3/2'}, ('b', [1, 2, 4]), lambda b: 5 * (1 - 2.0 ** -b), tight=True,
         floor=True),
]


@pytest.mark.parametrize('file, consts, sizes, lo, tight, bounded, hi, floor', GATES)
def test_a_gate_is_reached(file, consts, sizes, lo, tight, bounded, hi, floor):
    prog = marble.check_file(ROOT / 'eval' / 'programs' / f'{file}.mb')
    targets = {sizes[0]: [str(v) for v in sizes[1]]} if sizes else {}
    text, _, _, _ = compiler.compile(core_mlir.program(prog), targets, consts, False, False, False)
    report = json.loads(text)
    head = report['frontier'][0]
    for k, size in enumerate(sizes[1] if sizes else [None]):
        want = lo(size)
        got = float(head['lo']['decimal'][k])
        assert (want - got if floor else abs(got - want)) <= DIGITS * want, (size, head['realization'], head['lo'])
        if hi:
            assert abs(float(head['hi']['decimal'][k]) - hi(size)) <= SUP * hi(size), (size, head['hi'])
    verdicts = head['verdicts']  # each size's
    if tight:
        assert set(verdicts['tight']['verdict']) == {'yes'}, verdicts
    if bounded:
        assert set(verdicts['bounded']['verdict']) == {bounded}, verdicts
        if bounded == 'no':  # "norm grows" at each size, with a rule that gave a lower bound its witness
            assert all(verdicts['bounded']['witness']), verdicts
            assert any(w['code'] == 'norm-grows' and verdicts['bounded']['witness'][0] in w['message']
                       for w in report['warnings']), report['warnings']
