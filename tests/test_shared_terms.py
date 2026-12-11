"""One term under two families of different kinds, a sum (Σ) and a direct sum (⊕) over the same index name and shape,
in either order: its normal form is a normal form (no rule of the table applies to it), every member of the frontier is
sound (tests/frontier_soundness.py: every circuit simulated against the denotation, alpha and the lower bound against
sigma1), and the headlines are the same in either order.

Normalization memoizes a term's normal form by the term and the families around it that its indices name. Which
rules apply depends on each such family's kind: under a Σ a pin of its index is left to pinned-sum collapse
(familyFirst), under a ⊕ scale extraction takes it. A key that left the kind out (Driver.cpp's scopedTerm) gave the
direct sum the sum's normal form, to which scale extraction still applies, and another headline than the other order
(alpha 4 sqrt 5 and T 36 for 5 sqrt 2 and T 0 in the witness below)."""
import json

import pytest

import frontier_soundness as F
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

# The term C_k @ H read under the families: C_k reads the family's index k.
ROWS = ('[i == k] * (j + 1)', '[i == k] * (j + 2) + [j == 0]', '[j == k] * (i + 1)')
FACTORS = ('(-1)^(i*j)', '[i == j] * (i + 2)')
SIZE = 2


def program(row: str, factor: str, sum_first: bool) -> str:
    term = f'([| {row} | i, j : Range {SIZE} |] @ [| {factor} | i, j : Range {SIZE} |])'
    under_sum = f'([| [i == j] | i, j : Range 2 |] kron (sum k : Range {SIZE}. {term}))'
    under_direct_sum = f'(dsum k : Range {SIZE}. {term})'
    parts = (under_sum, under_direct_sum) if sum_first else (under_direct_sum, under_sum)
    return f'{parts[0]} + {parts[1]}\n'


def headlines(core: str) -> list:
    report, _files, _diagnostics, failed = compiler.compile(core, {}, {}, False, False, False)
    assert not failed, report
    return sorted((m.get('headline'), m['alpha']['decimal'][0], m['t']['at'][0], m['r']['at'][0], m['qubits']['at'][0])
                  for m in json.loads(report)['frontier'] if m.get('headline'))


CASES = [(row, factor) for row in ROWS for factor in FACTORS]
ORDERED = [(row, factor, sum_first) for row, factor in CASES for sum_first in (True, False)]


@pytest.mark.parametrize('row, factor, sum_first', ORDERED,
                         ids=[f'{r} @ {f} {"sum first" if s else "direct sum first"}' for r, f, s in ORDERED])
def test_one_term_under_a_sum_and_a_direct_sum(row, factor, sum_first):
    text = program(row, factor, sum_first)
    prog = marble.check_source(text)
    normal = compiler.normalize(core_mlir.program(prog), {})
    assert compiler.check_normal(normal) == normal, text
    observed = F.check_at(prog, {}, {})
    assert observed.status == 'compiled' and not observed.findings and not observed.unchecked, (
        text, observed.status, observed.findings, observed.unchecked)


@pytest.mark.parametrize('row, factor', CASES, ids=[f'{r} @ {f}' for r, f in CASES])
def test_one_term_under_a_sum_and_a_direct_sum_has_the_same_headlines_in_either_order(row, factor):
    seen = [headlines(core_mlir.program(marble.check_source(program(row, factor, sum_first))))
            for sum_first in (True, False)]
    assert seen[0] == seen[1], (row, factor, seen)
