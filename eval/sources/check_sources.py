"""Every eval program against its paper, entry by entry (25 October 2026): for each row of the eval table whose matrix a
paper defines, a reference matrix written from that paper's printed equations (read from the PDF's page images, not
from the program or the compiler), compared with the program's denotation at small sizes and every const setting. A
check expects SAME (the program is the paper's matrix) or DIFFERENT (a control: a reading the program is not, such as a
paper's misprint, so that the comparison is seen to tell matrices apart). The families: carleman.py (rows 1-4, 27-30,
36-38), collision.py (rows 5-26, 31-35), pde.py (rows 39-53), hamiltonians.py (rows 54-74). Exits 1 if any check is not
as expected.

With --files, the same checks read each program from the OpenQASM file the compiler writes (each headline's: least
alpha, and least alpha (T + R) where it is another circuit), simulated by tests/qasm_sparse.py, the independent reader,
and scaled by its alpha: the written file against the paper, with no step between. A file with more data-register
codes than program.SIMULATED_COLUMNS is read at the matrix's own columns alone (its padding columns unread), where its
estimated work is within program.LOCAL_WORK; past that (unless --all: every file read, for a larger machine), or where
no file is written, a check is counted as skipped, and listed with why.

    .venv/bin/python eval/sources/check_sources.py [--files [--all]] [family ...]
"""
import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import program  # noqa: E402
from program import Report  # noqa: E402

FAMILIES = ['carleman', 'collision', 'pde', 'hamiltonians']


def run_families(names: list[str]) -> Report:
    report = Report()
    for name in names:
        start = time.perf_counter()
        print(f'=== {name}')
        importlib.import_module(name).run(report)
        print(f'=== {name}: {time.perf_counter() - start:.1f} s')
    return report


def main(argv: list[str]) -> int:
    names = [a for a in argv if not a.startswith('--')] or FAMILIES
    modes = program.MODES[1:] if '--files' in argv else program.MODES[:1]
    program.ALL = '--all' in argv
    failed = 0
    for mode in modes:
        program.MODE = mode
        print(f'\n##### the programs read from: {mode if mode == "denotation" else f"the {mode} file"}')
        report = run_families(names)
        bad = [c for c in report.checks if not c.ok]
        same = sum(c.expect == 'same' for c in report.checks)
        print(f'\n{mode}: {len(report.checks)} checks: {same} of the programs against their papers, '
              f'{len(report.checks) - same} controls; {len(bad)} not as expected; {len(report.skipped)} skipped')
        for c in bad:
            print(f'  row {c.rows} {c.program} {c.label}: expected {c.expect}, max|diff| = {c.diff:.3e}')
        reasons: dict[str, list[str]] = {}
        for rows, name, _, why in report.skipped:
            reasons.setdefault(why, []).append(f'row {rows} {name}')
        for why, where in sorted(reasons.items()):
            print(f'  skipped ({why}): {len(where)} checks, of ' + ', '.join(dict.fromkeys(where)))
        failed += len(bad)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
