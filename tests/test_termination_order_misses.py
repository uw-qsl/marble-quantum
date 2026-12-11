"""The termination order's known misses (compiler/lib/Normalize/Order.h): programs whose own reduction applies a rule
that does not lower the order. The order is a development advisory, checked only in the builds with assertions and only
on the program's reduction, and no result reads it: by default a miss is counted (--marble-normalize's statistic
order-misses) and the program normalizes and compiles as in a build without assertions; the pass's option
enforce-termination-order makes a miss the internal error naming the rule, which the tests of our own programs ask for
(tests/test_normalize.py and the others that normalize them).

The programs: `param N >= 1` and `[| (-1)^(EXPONENT) | i, j : Range N |]`, a sign whose exponent mixes a modulus with
other summands, for the exponents below. tests/ledger/termination_order_misses.tsv lists the misses, one row per
program (exponent, rule), compared as multisets (tools/expected_failures.py): a miss no row names fails, and a row no
miss matches fails, so a repair of the order removes its row. Each program is one comprehension: normalized by
marble-opt in a process of its own and compiled at N = 8 (the size the misses were found at), well under a second
each."""
import functools
import re
import subprocess

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.compiler_errors import is_compiler_fault
from marble_quantum.syntax import core_mlir
from boundary import MARBLE_OPT, needs_opt

import expected_failures as E

LEDGER = E.LEDGERS / 'termination_order_misses.tsv'
ENFORCED = '--marble-normalize=enforce-termination-order=true'
EXPONENTS = [
    '(i * i + N) mod 2',
    '((i * i + N) mod 2) + j',
    '((i * i + i + N) mod 2) + j',
    '(((i * i + i + N) mod 4) + j) mod 2',
    '(2 * i + j + (i mod 3) * j) mod 4',
    '((2 * i + j) mod 4) + (i mod 3) * (j mod 3)',
    '(i mod 2) + 2 * i + i / 2',
]
SECONDS = 120  # a guard against a hang, never an assertion on time


def rows() -> list[dict]:
    return E.read_rows(LEDGER)


def text_of(exponent: str) -> str:
    return core_mlir.program(marble.check_source(f'param N >= 1\n[| (-1)^({exponent}) | i, j : Range N |]\n',
                                                 '<order>'))


def normalized(exponent: str, *passes: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(MARBLE_OPT), '--marble-unfold', *passes, '-'], input=text_of(exponent),
                          capture_output=True, text=True, timeout=SECONDS)


def statistic(stderr: str, name: str) -> int | None:
    """A statistic of --mlir-pass-statistics; None where the build prints none (a build without assertions)."""
    found = re.search(rf'(\d+) {name} ', stderr)
    return int(found.group(1)) if found else None


@functools.cache
def has_assertions() -> bool:
    """Whether MARBLE_OPT checks the order: its comparisons' work, the statistic order-steps, is 0 or not printed
    without assertions."""
    run = normalized('(i * i + N) mod 2', '--marble-normalize=fork-check=false', '--mlir-pass-statistics')
    assert run.returncode == 0, run.stderr[-2000:]
    return bool(statistic(run.stderr, 'order-steps'))


@needs_opt
def test_the_misses_under_the_enforcing_option_are_the_ledgers_rows():
    """Each program normalized with enforce-termination-order: one that fails names the rule that did not decrease
    the order, and those (exponent, rule) are the ledger's rows. Without assertions the option does nothing: no
    program fails."""
    observed = []
    for exponent in EXPONENTS:
        run = normalized(exponent, ENFORCED)
        if run.returncode != 0:
            missed = re.search(r'checking the termination order\. broken invariant `the rule `([^`]*)` '
                               r'did not decrease the termination order', run.stderr)
            assert is_compiler_fault(run.stderr) and missed, (exponent, run.stderr[-2000:])
            observed.append((exponent, missed.group(1)))
    expected = [(row['exponent'], row['rule']) for row in rows()] if has_assertions() else []
    unlisted, gone = E.differences(expected, observed)
    assert not unlisted and not gone, E.described(unlisted, gone, LEDGER.name)


@needs_opt
@pytest.mark.parametrize('exponent', [row['exponent'] for row in rows()])
def test_a_known_miss_normalizes_by_default_with_the_miss_counted(exponent):
    """By default a known miss normalizes, the miss counted with assertions: the statistic order-misses at least 1
    (the application the ledger names). A build without assertions prints no statistics."""
    run = normalized(exponent, '--marble-normalize', '--mlir-pass-statistics')
    assert run.returncode == 0, run.stderr[-2000:]
    assert 'marble.program' in run.stdout
    if has_assertions():
        assert (statistic(run.stderr, 'order-misses') or 0) >= 1, run.stderr[-2000:]


@pytest.mark.parametrize('exponent', [row['exponent'] for row in rows()])
def test_a_known_miss_compiles_by_default(exponent):
    """The compile reads no order: in every build the program compiles at N = 8 with a frontier."""
    report, *_ = compiler.compile(text_of(exponent), {'N': ['8']}, {}, False, False, False)
    assert '"frontier"' in report and '"realization"' in report, report[:2000]


@needs_opt
@pytest.mark.parametrize('exponent', EXPONENTS)
def test_the_enforcing_option_changes_no_normal_form_it_lets_through(exponent):
    """Where the enforcing option lets a program through (every program but a known miss with assertions; every
    program without them, where it does nothing), its normal form is the default's, byte for byte."""
    enforced = normalized(exponent, ENFORCED)
    if has_assertions() and exponent in {row['exponent'] for row in rows()}:
        assert enforced.returncode != 0 and 'did not decrease the termination order' in enforced.stderr, (
            enforced.stderr[-2000:])
        return
    default = normalized(exponent, '--marble-normalize')
    assert default.returncode == 0 and enforced.returncode == 0, (default.stderr[-2000:], enforced.stderr[-2000:])
    assert enforced.stdout == default.stdout
