"""The same work every run: a program normalized again, in a process of its own, reports the same pass statistics,
every counter of every program of tests/programs' normalization programs and corpus, the eval's and the paper's, the
termination order's dev check (order-steps) and the fork check's included; and a corpus program compiled again reports
the same, its work's counters included. A process starts at addresses of its own (ASLR), so a counter that differs
between two identical runs depends on memory layout or on an iteration order: a container keyed or hashed by
addresses, read in its own order. No count of work may: the results do not, and what they took must not either.
WHEN-ORDER-1 found order-steps on normalize/V19.mb 455 in some runs and 456 in others: the termination order's
polynomial of a value read its nodes in the order of a map keyed by their addresses (OrdinalPoly.cpp)."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from native_override import FRONT_END_ENV, MARBLE_OPT  # first: MARBLE_NATIVE, in the compiling child too
import marble_quantum as marble
from boundary import needs_opt, needs_statistics
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
FOLDERS = ('tests/programs/normalize', 'tests/programs/corpus', 'eval/programs')
# The processes compared: one that reads its statistics in an address-dependent order agrees with the first by chance
# at each, so ten disagree somewhere unless the chance is near 1 (V19's order-steps came out 455 about half the time).
RUNS = 10
STATISTIC = re.compile(r'\(S\)\s+(\d+) ([\w-]+)\s+-')


def programs() -> list[tuple[Path, str]]:
    """Each program of FOLDERS the language accepts, as the compiler reads it; a program it refuses (the corpus's E
    programs, the eval's refused runs) has nothing to normalize."""
    out = []
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).glob('*.mb')):
            try:
                out.append((path, core_mlir.program(marble.check_file(path))))
            except MarbleError:
                continue
    return out


def statistics(text: str, count: int, options: str) -> list[dict[str, int]]:
    """Each program's pass statistics, normalized by the tool under test in a new process."""
    normalize = '--marble-normalize' + (f'={options}' if options else '')
    result = subprocess.run([str(MARBLE_OPT), '--split-input-file', '--marble-unfold', normalize,
                             '--mlir-pass-statistics', '-o', os.devnull, '-'],
                            input=text, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    reports = result.stderr.split('... Pass statistics report ...')[1:]
    assert len(reports) == count, (len(reports), count)
    return [{name: int(value) for value, name in STATISTIC.findall(report)} for report in reports]


@needs_opt
@needs_statistics
@pytest.mark.parametrize('options', ['', 'fork-check=true'])
def test_every_program_reports_the_same_statistics_every_run(options):
    found = programs()
    assert {path.parent for path, _ in found} == {ROOT / folder for folder in FOLDERS}
    text = '\n// -----\n'.join(core for _, core in found)
    runs = [statistics(text, len(found), options) for _ in range(RUNS)]
    for k, (path, _) in enumerate(found):
        first = runs[0][k]
        assert 'order-steps' in first and 'terms' in first, (path, first)
        differing = [run[k] for run in runs if run[k] != first]
        assert not differing, (str(path.relative_to(ROOT)), first, differing)


def reports() -> dict[str, str]:
    """Each corpus program's report at its smallest target size, or its refusal, as the tree under test writes them (a
    program with an expected obligation error compiled as --lenient compiles it)."""
    import corpus_compile as C
    from marble_quantum._native import compiler
    expected = C.load_expected()
    out = {}
    for name in C.names():
        targets = {p: [str(v)] for p, v in C.target_points(name)[0].items()}
        try:
            out[name] = compiler.compile(core_mlir.program(C.checked(name)), targets, C.consts(name), False,
                                         expected[name]['exploratory'], False)[0]
        except compiler.CompilerError as error:
            out[name] = str(error)
    return out


def test_every_corpus_program_reports_the_same_compilation_every_run():
    runs = []
    for _ in range(RUNS):
        result = subprocess.run([sys.executable, __file__], env=FRONT_END_ENV, capture_output=True, text=True,
                                timeout=300)
        assert result.returncode == 0, result.stderr[-2000:]
        runs.append(json.loads(result.stdout))
    for name, first in runs[0].items():
        assert '"work"' in first, (name, first[:200])
        differing = [run[name] for run in runs if run[name] != first]
        assert not differing, (name, first[:400], differing[0][:400])


if __name__ == '__main__':
    print(json.dumps(reports()))
