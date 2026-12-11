"""One matrix, several spellings, consistent facts, at sizes no dense σ₁ reaches: random sums of stencils, maps and
diagonals on Qubits n, each written ten ways (as drawn; its terms reversed; a sum of comprehensions; on Range (2^n);
its binders renamed; each term split into two halves; the coefficients outside the comprehensions; times the identity;
1/2 written 0.5; its rows split in two, through one library used at the two subset types of the low and the high
rows). The spellings' denotations are equal at small n, and at n = 3, 20 and 100 the facts each spelling's report
proves about the one matrix must agree with every other's:

- σ₁'s bounds: one spelling's lo is at most another's hi, and at most another's α (lo ≤ σ₁ ≤ hi, σ₁ ≤ α);
- a tight verdict within c from P: past P, α ≤ c·σ₁ ≤ c·(another spelling's hi);
- Bounded, a property of the matrix: no spelling proves it while another refutes it.

A report's single-spelling claims are checked against the dense σ₁ elsewhere (test_certificate_soundness,
fuzz_certificate); these checks need no σ₁, so they reach the sizes the eval reports."""
import json
import random
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import marble_quantum as marble
from certificate_check import ball
from marble_quantum._native import compiler
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir
from marble_quantum.report_certificate import certificate_at

SEED = 20261025
# Where the library of the rows split is: tests/fault_cases/restricted.mb, whose identity on a subset type is the
# identity on the subset's values and 0 elsewhere.
LIBRARIES = (Path(__file__).resolve().parent / 'fault_cases',)
PROGRAMS = 40
SIZES = (3, 20, 100)
SLACK = 1e-9  # the report's balls are decimals of ten digits

COEFFICIENTS = ('1', '2', '-1', '1/2', '3')
FACTORS = ('[i == j]', '[j == (i + 1) mod 2^n]', '[j == (i - 1) mod 2^n]', '[i == 2^n - 1 - j]', '(i + 1) * [i == j]',
           '[i == 0]', '[j == 0]', '[j == (i + 2) mod 2^n]')


def drawn(rng: random.Random) -> list[str]:
    """A sum's terms: one to three, each a coefficient times a factor, no factor twice."""
    factors = rng.sample(FACTORS, rng.randint(1, 3))
    return [f'{rng.choice(COEFFICIENTS)} * {f}' for f in factors]


DECIMALS = {'1/2': '0.5'}


def spellings(terms: list[str]) -> dict[str, str]:
    head = 'param n >= 1\n'
    one = ' + '.join(f'({t})' for t in terms)
    renamed = one.replace('i', 'u').replace('j', 'v')
    halves = ' + '.join(f'(({c}) / 2 * {f}) + (({c}) / 2 * {f})' for c, f in (t.split(' * ', 1) for t in terms))
    outside = ' + '.join(f'({c}) * [| {f} | i, j : Qubits n |]' for c, f in (t.split(' * ', 1) for t in terms))
    decimal = one
    for fraction, written in DECIMALS.items():
        decimal = decimal.replace(fraction, written)
    rows_split = ('use restricted({x : Qubits n | x < 2^(n - 1)}) as low\n'
                  'use restricted({x : Qubits n | x >= 2^(n - 1)}) as high\n'
                  f'low.Identity @ [| {one} | i, j : Qubits n |] + high.Identity @ [| {one} | i, j : Qubits n |]\n')
    return {
        'as drawn': f'{head}[| {one} | i, j : Qubits n |]\n',
        'reversed': head + '[| ' + ' + '.join(f'({t})' for t in reversed(terms)) + ' | i, j : Qubits n |]\n',
        'split': head + ' + '.join(f'[| {t} | i, j : Qubits n |]' for t in terms) + '\n',
        'on a range': f'{head}[| {one} | i, j : Range (2^n) |]\n',
        'renamed': f'{head}[| {renamed} | u, v : Qubits n |]\n',
        'halves': f'{head}[| {halves} | i, j : Qubits n |]\n',
        'coefficients outside': f'{head}{outside}\n',
        'times the identity': f'{head}[| {one} | i, j : Qubits n |] @ [| [i == j] | i, j : Qubits n |]\n',
        'decimals': f'{head}[| {decimal} | i, j : Qubits n |]\n',
        'rows split through a library': head + rows_split,
    }


def cases():
    rng = random.Random(SEED)
    for k in range(PROGRAMS):
        terms = drawn(rng)
        yield pytest.param(terms, id=f'{k}:{" + ".join(terms)}')


def report(prog, n: int) -> list[dict] | None:
    try:
        text, _, _, _ = compiler.compile(core_mlir.program(prog), {'n': [str(n)]}, {}, False, False, False)
    except compiler.CompilerError as e:
        assert not is_compiler_fault(str(e)), str(e)
        return None
    return json.loads(text)['frontier']


def end(member: dict, key: str, side: int) -> float | None:
    """A bound's ball end (side 0 the lower, 1 the upper), or None where unknown."""
    b = ball(member[key]['ball'][0])
    return None if b is None else b[side]


def alpha(member: dict) -> float | None:
    text = member['alpha']['decimal'][0]
    return None if text == 'unknown' else float(text)


@pytest.mark.parametrize('terms', list(cases()))
def test_a_matrixs_spellings_prove_consistent_facts(terms):
    check_consistent({name: marble.check_source(text, lib_dirs=LIBRARIES) for name, text in spellings(terms).items()})


def check_consistent(progs: dict) -> None:
    """The programs' denotations are equal at n = 1, 2, 3, and at each of SIZES their reports' facts agree."""
    first = next(iter(progs.values()))
    for n in (1, 2, 3):
        reference = np.asarray(marble.evaluate_with_doubles(first, {'n': n}, {}).matrix, dtype=complex)
        for name, prog in progs.items():
            got = np.asarray(marble.evaluate_with_doubles(prog, {'n': n}, {}).matrix, dtype=complex)
            assert np.array_equal(got, reference), (name, n)
    for n in SIZES:
        reports = {name: report(prog, n) for name, prog in progs.items()}
        members = [(name, m) for name, frontier in reports.items() for m in frontier or []]
        assert members, (n, 'every spelling refused')
        for a_name, a in members:
            lo, a_alpha = end(a, 'lo', 0), alpha(a)
            tight = certificate_at(a, 0)['verdicts']['tight']  # the one size n
            claimed = tight['verdict'] == 'yes' and all(n >= int(v) for v in (tight['from'] or {}).values())
            for b_name, b in members:
                hi, b_alpha = end(b, 'hi', 1), alpha(b)
                where = (n, a_name, a['realization'], b_name, b['realization'])
                if lo is not None and hi is not None:
                    assert lo <= hi * (1 + SLACK), ('lo above another spelling\'s hi', where, lo, hi)
                if lo is not None and b_alpha is not None:
                    assert lo <= b_alpha * (1 + SLACK), ('lo above another spelling\'s alpha', where, lo, b_alpha)
                if claimed and a_alpha is not None and hi is not None:
                    c = float(Fraction(tight['constant']))
                    assert a_alpha <= c * hi * (1 + SLACK), ('alpha above c times another hi', where, a_alpha, c, hi)
        bounded = {certificate_at(m, 0)['verdicts']['bounded']['verdict'] for _, m in members}
        assert not {'yes', 'no'} <= bounded, (n, bounded)


# Compositions, each spelled as the operators and as what they denote: products (and their distribution over a sum),
# a family sum over an index the body does not read, and a Kronecker product as one comprehension over pairs.
SMALL = ('[i == j]', '[i == 1 - j]', '(i + 1) * [i == j]', '[j == 0]', '[i == 0] + [j == 1]')


def composed(rng: random.Random) -> dict[str, str]:
    head = 'param n >= 1\n'
    a, b, c = (f'{rng.choice(COEFFICIENTS)} * {f}' for f in rng.sample(FACTORS, 3))
    small = f'{rng.choice(COEFFICIENTS)} * ({rng.choice(SMALL)})'
    comp = lambda body, shape='Qubits n': f'[| {body} | i, j : {shape} |]'  # noqa: E731
    pairs = small.replace('i', 'i.1').replace('j', 'j.1') + ' * (' + a.replace('i', 'i.2').replace('j', 'j.2') + ')'
    return {
        'product': f'{head}{comp(a)} @ ({comp(b)} + {comp(c)})\n',
        'product distributed': f'{head}{comp(a)} @ {comp(b)} + {comp(a)} @ {comp(c)}\n',
        'product, the identity between': f'{head}{comp(a)} @ {comp("[i == j]")} @ ({comp(b)} + {comp(c)})\n',
        'family sum': f'{head}sum k : Range 3. ({comp(b)} + {comp(c)})\n',
        'family sum as a multiple': f'{head}3 * ({comp(b)} + {comp(c)})\n',
        'kron': f'{head}{comp(small, "Qubits 1")} kron {comp(a)}\n',
        'kron as one comprehension': f'{head}{comp(pairs, "Qubits 1 * Qubits n")}\n',
    }


GROUPS = {'product': ('product', 'product distributed', 'product, the identity between'),
          'family sum': ('family sum', 'family sum as a multiple'),
          'kron': ('kron', 'kron as one comprehension')}


def composed_cases():
    rng = random.Random(SEED + 1)
    for k in range(PROGRAMS // 2):
        texts = composed(rng)
        for group, names in GROUPS.items():
            yield pytest.param({name: texts[name] for name in names}, id=f'{k}:{group}')


@pytest.mark.parametrize('texts', list(composed_cases()))
def test_a_compositions_spellings_prove_consistent_facts(texts):
    check_consistent({name: marble.check_source(text) for name, text in texts.items()})
