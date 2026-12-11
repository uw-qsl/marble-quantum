"""A phase's value at a size is read symbolically before its digits are.

phase(e, m) of index formulas turns by e/m up to whole turns: by e's residue where m is a number, and by e's 2-adic
reading where m is a power of 2 past the bits budget, so that neither e nor m is built as a number of its own size.
Every circuit that writes a phase's values (the per-value loader's table, the phase diagonal) is then written at
n = 2^25 and 2^100, where 3^n has n·log₂3 bits. And a count that is bounded by its form (max(0, −max(−3, …)) ≤ 3) is
certified so, whatever it reads: the phase diagonal is certified efficient beside the loader, and the cheaper of the
two heads at equal α."""
import json

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

# coefficient, modulus: 2^n·i + 1 and 3^n·2^n·i are the CompileTest witnesses; 5·3^n·2^n·i the soundness review's
WEIGHTS = [('2^n * i + 1', '2^(n + 3)'), ('3^n * 2^n * i', '2^(n + 5)'), ('5 * 3^n * 2^n * i', '2^(n + 5)'),
           ('3^n * i', '7'), ('2^n * i', '2^n')]
SIZES = [1, 3, 2 ** 25, 2 ** 100 + 3]


def program(coefficient, modulus):
    return f'param n\n[| [i == j] * phase({coefficient}, {modulus}) | i, j : Range 8 |]\n'


@pytest.mark.parametrize('n', SIZES)
@pytest.mark.parametrize('coefficient, modulus', WEIGHTS)
def test_every_result_of_a_phase_diagonal_is_written_past_the_bits_budget(coefficient, modulus, n):
    core = core_mlir.program(marble.check_source(program(coefficient, modulus)))
    text, runs, _ = compiler.simulate_columns(core, {'n': [str(n)]}, {}, list(range(8)), frontier='⟨')
    report = json.loads(text)
    assert report['circuits']
    for entry, run in zip(report['circuits'], runs):
        assert entry['refusal'] is None, entry['refusal']
        assert not run[3], run[3]
        # the block is the diagonal of phases: one nonzero per column, on the diagonal, of modulus 1/α
        place = int(entry['headline'].split()[1]) if entry['headline'].startswith('frontier') else 0
        alpha = float(report['frontier'][place]['alpha']['decimal'][0])
        for col, nonzeros in enumerate(run[2]):
            on = [(row, amplitude) for row, amplitude in nonzeros if abs(amplitude) > 1e-9]
            assert [row for row, _ in on] == [col], (entry['headline'], col, nonzeros)
            assert abs(abs(on[0][1]) * alpha - 1) < 1e-8


@pytest.mark.parametrize('n', SIZES)
@pytest.mark.parametrize('coefficient, modulus', WEIGHTS)
def test_the_phase_diagonal_is_certified_and_heads_where_it_is_cheapest(coefficient, modulus, n):
    core = core_mlir.program(marble.check_source(program(coefficient, modulus)))
    text, *_ = compiler.compile(core, {'n': [str(n)]}, {}, False, False, False)
    frontier = json.loads(text)['frontier']
    phases = [m for m in frontier if m['realization'] == 'diagonal⟨phase⟩']
    if not phases:
        pytest.skip('no phase diagonal for this weight')
    assert all(m['efficient'] for m in phases), phases
    cost = lambda m: int(m['t']['at'][0]) + int(m['r']['at'][0])  # noqa: E731
    best = min(cost(m) for m in frontier if m['efficient'] and m['alpha']['decimal'] == phases[0]['alpha']['decimal'])
    if cost(phases[0]) == best:
        assert phases[0]['headline'], [(m['realization'], m['headline'], cost(m)) for m in frontier]
