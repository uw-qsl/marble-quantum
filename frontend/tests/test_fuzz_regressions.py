"""Fuzzer findings that were fixed (tests/programs/fuzz-regressions/): each reproducer, replayed with its choices
through every oracle, passes; one found by an oracle of the old normal form, retired with it,
is replayed through the `normal` oracle, which checks the compiler's normal form of it. Also the fuzzer's smoke run
(`pytest -m fuzz_smoke`, 60 s), left out of the default run."""
import subprocess
import sys

import pytest

from helpers import PROGRAMS, ROOT

sys.path.insert(0, str(ROOT / 'tools'))
from fuzzing.replay import finding_dirs, replay_one  # noqa: E402

REGRESSIONS = finding_dirs(PROGRAMS / 'fuzz-regressions')


@pytest.mark.parametrize('fd', REGRESSIONS, ids=[d.name for d in REGRESSIONS])
def test_fixed_finding_stays_fixed(fd):
    status, detail = replay_one(fd)
    assert status == 'passes', f'{status}: {detail}'


@pytest.mark.parametrize('message, refusal', [
    ("<marble>:3:3: error: 'marble.program' op cannot normalize: a polynomial has 9 terms, more than 3 nodes (the "
     "budget)", True),
    ("<marble>:3:3: error: 'marble.program' op cannot normalize: the expression nests deeper than 400 levels", True),
    ("<marble>:3:3: error: 'marble.comp' op a scalar formula's text would be a tree of at least 13 nodes on 4 distinct "
     "ones, past the text budget of 12", True),
    # Building terms until the work alarm rings identifies a runaway normalization rule.
    ("<marble>:3:3: error: cannot normalize: the work, 50 charged steps at building matrix terms and operands, "
     "would pass 50 steps of work (the budget) during normalization (`x`)", False),
    ("<marble>:3:3: error: 'marble.program' op internal error (error.internal): the rule `x` did not decrease", False),
    # normalization's diagnostics at the terms they are about, no operation named, a refusal in its shape
    ("<marble>:4:9: error: cannot normalize: a polynomial has 9 terms, more than 3 nodes (the budget) [out of a "
     "resource: value_size: used 9, allowed 3]", True),
    ("<marble>:2:13: error: cannot normalize: the work, 51 charged steps at building matrix terms and operands, "
     "would pass 51 steps of work (the budget) during normalization (`x`). Raise compilation_steps to at least 52. "
     "[out of a resource: compilation_steps: used 51, allowed 51]", False),
    ("<marble>:4:9: error: internal error (error.internal): two normal forms of one term, not ≈", False),
    # a word in a later note or the dumped operation is not the diagnostic's
    ("<marble>:3:3: error: 'marble.comp' op the body reads $a, which no enclosing binder binds\nnote: see current "
     "operation: a budget", False),
])
def test_the_normal_oracle_tells_a_refusal_from_a_bug(message, refusal):
    """a refusal within a budget is no finding of the `normal` oracle; any other compiler error is."""
    from fuzzing.normal_checks import refused
    assert refused(message) == refusal


@pytest.mark.fuzz_smoke
def test_fuzz_smoke(tmp_path):
    res = subprocess.run([sys.executable, str(ROOT / 'tools' / 'fuzz.py'), '--smoke', '--seconds', '60', '--workers',
                          '2', '--out', str(tmp_path / 'smoke')], capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
