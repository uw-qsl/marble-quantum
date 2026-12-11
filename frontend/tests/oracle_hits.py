"""The conventions the oracle applies on the corpus: the evaluator (marble.semantics.denotation) counts,
for each site, the source location of a construct, and each convention it reaches there under the site's path condition;
this evaluates every program of tests/programs that checks at its three smallest sizes (every parameter at its minimum,
plus 0, 1 and 2, as the boundary's tests do), its consts at fixed nonzero values, and sums the counts.

`tests/ledger/oracle_hits.tsv` is the record, one table for the whole corpus: program, site, convention, points reached.
A program with no row reaches none (an eval-like program). Write it with `.venv/bin/python -I frontend/tests/oracle_hits.py`
(from the repository root, with `frontend` on the path, as conftest.py puts it)."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PROGRAMS = ROOT / 'tests' / 'programs'
LEDGER = ROOT / 'tests' / 'ledger' / 'oracle_hits.tsv'
# The record's first line, prose for whoever finds the file: `recorded` skips it, the writer below writes it.
COMMENT = ('# Do not delete: the conventions the denotation reaches on each corpus program, with their points. Read by '
           'frontend/tests/test_oracle_hits.py; rewritten by frontend/tests/oracle_hits.py, which keeps this line.')


def recorded() -> list[str]:
    """The record's rows, its comment left out."""
    return [line for line in LEDGER.read_text().splitlines() if not line.startswith('#')]

sys.path[:0] = [str(ROOT / 'frontend')]
import marble_quantum as marble  # noqa: E402
from marble_quantum.diagnostics import MarbleError  # noqa: E402
from marble_quantum.semantics.hits import SIZES, program_hits as counted  # noqa: E402


def site(where: str) -> str:
    """A site's location with the path relative to the corpus's directory (to the repository, for the standard library),
    so that the record is the same in any checkout and from any directory."""
    file, line, col = where.rsplit(':', 2)
    path = Path(file).resolve()
    for base in (PROGRAMS, ROOT):
        if path.is_relative_to(base):
            return f'{path.relative_to(base)}:{line}:{col}'
    return where


def program_hits(path: Path) -> Counter | None:
    """The hits of one program at its sizes, by (site, convention); None for a file that is not a program that checks
    (a library, or a rejected program)."""
    try:
        prog = marble.check_file(path)
    except MarbleError:
        return None
    total = counted(prog, SIZES)
    return Counter({(site(where), convention): n for (where, convention), n in total.items()})


def corpus_hits() -> dict[str, Counter]:
    """Each program's hits (those that reach any), by its path in tests/programs."""
    out = {}
    for path in sorted(PROGRAMS.rglob('*.mb')):
        hits = program_hits(path)
        if hits:
            out[str(path.relative_to(PROGRAMS))] = hits
    return out


def rows(hits: dict[str, Counter]) -> list[str]:
    return [f'{name}\t{where}\t{convention}\t{n}' for name, counter in hits.items()
            for (where, convention), n in sorted(counter.items())]


if __name__ == '__main__':
    LEDGER.write_text('\n'.join([COMMENT, *rows(corpus_hits())]) + '\n')
    print(f'wrote {LEDGER}')
