"""A program's facts scale with it: every corpus program A and c·A for c = 1/16 and 16 (the result line wrapped in
c * (...), its denotation checked to be c times A's), at A's smallest target size. The least α of c·A is c times A's,
and so are the class's σ₁ bounds, the greatest lo and the least hi its results report: a block encoding of A is one of
c·A with α scaled, and σ₁'s bounds are homogeneous, so nothing the certificate picks may depend on the scale (the
results themselves are compared by these, not by realization: c·A's carry the scale in their descriptions). The picker strongerAt, which picks the stronger of two lower bounds at a size, could read a bound at most 1
as none, and scaling moves a matrix's bounds across 1; it only breaks a tie of two bounds known at the same sizes, which
no corpus program has with the weaker first, so a mutant that changes only that tie survives this test."""
import json
from fractions import Fraction

import numpy as np
import pytest

import corpus_compile as C
import marble_quantum as marble
from certificate_check import ball
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

SCALES = (Fraction(1, 16), Fraction(16))
SLACK = 1e-8  # the report's decimals: ten digits


def scaled_source(name: str, c: Fraction) -> str:
    """The program with its result (corpus_compile.result_span) wrapped in c * (...)."""
    text = (C.CORPUS / f'{name}.mb').read_text()
    lines = text.splitlines()
    start, end = C.result_span(text)
    result = '\n'.join(lines[start:end])
    return '\n'.join(lines[:start] + [f'({c}) * ({result})'] + lines[end:]) + '\n'


def facts(prog, point: dict, values: dict, explore: bool) -> tuple:
    """The frontier's least α, the greatest lo and the least hi its results report (each carries the class's bounds,
    its own α among the upper ones); None for one none knows."""
    text, _, _, _ = compiler.compile(core_mlir.program(prog), {p: [str(v)] for p, v in point.items()}, values, False,
                                     explore, False)
    frontier = json.loads(text)['frontier']
    alphas = [float(m['alpha']['decimal'][0]) for m in frontier if m['alpha']['decimal'][0] != 'unknown']
    los = [b[0] for m in frontier if (b := ball(m['lo']['ball'][0])) is not None]
    his = [b[1] for m in frontier if (b := ball(m['hi']['ball'][0])) is not None]
    return min(alphas, default=None), max(los, default=None), min(his, default=None)


def close(a, b) -> bool:
    return abs(a - b) <= SLACK * max(abs(a), abs(b), 1e-300)


@pytest.mark.parametrize('scale', (Fraction(1, 10**20), Fraction(1), Fraction(10**20)))
@pytest.mark.parametrize('k', (100, 2000, 10000))
def test_cancelling_scalar_digits_scale_exactly(scale, k):
    """Extend the scale generator beyond small rationals; float tolerance cannot certify the last digit."""
    from decimal_cases import check_decimal, scalar_program, sqrt_enclosure
    n = 1 << k
    low, high = sqrt_enclosure(n*n + 100*n, 2*k + 128)
    source = scalar_program(f'({scale}) * (sqrt(2^(2*{k})+100*2^{k})-2^{k})')
    raw = compiler.compile(core_mlir.program(marble.check_source(source)), {}, {}, False, False, False)[0]
    for member in json.loads(raw)['frontier']:
        check_decimal(member['alpha']['decimal'][0], (scale*(low-n), scale*(high-n)))


@pytest.mark.corpus
@pytest.mark.parametrize('name', C.names())
def test_a_corpus_programs_facts_scale_with_it(name):
    point, values, explore = C.target_points(name)[0], C.consts(name), C.exploratory(name)
    prog = C.checked(name)
    base = facts(prog, point, values, explore)
    den = np.asarray(marble.evaluate_with_doubles(prog, point, {k: Fraction(v) for k, v in values.items()}).matrix,
                     dtype=complex)
    for c in SCALES:
        scaled = marble.check_source(scaled_source(name, c), name=f'{name}*{c}', path=C.CORPUS / f'{name}.mb')
        exact_values = {k: Fraction(v) for k, v in values.items()}
        mine = np.asarray(marble.evaluate_with_doubles(scaled, point, exact_values).matrix, dtype=complex)
        assert np.allclose(mine, float(c) * den, rtol=1e-12, atol=1e-12), (c, 'the wrapped text is not the result')
        got = facts(scaled, point, values, explore)
        for label, a, b in zip(('least α', 'lo', 'hi'), base, got):
            assert (a is None) == (b is None), (c, label, a, b)
            if a is not None:
                assert close(float(c) * a, b), (c, label, a, b)
