"""The obligations on the corpus: every program of tests/programs is run through the compiler's pass
`--marble-obligations` as written, and each obligation that is not proved is a row of `tests/ledger/obligations.tsv`:
program, location (the comprehension, as the compiler reports it), code, site, state, and the reason that diagnostic is
expected. A program with no row checks clean. A new or changed row fails the test until it is recorded, with a reason;
the reason of a row that stays is kept when the file is written again. Write it with
`.venv/bin/python -I frontend/tests/obligations_audit.py` (from the repository root), then fill in the empty reasons."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PROGRAMS = ROOT / 'tests' / 'programs'
LEDGER = ROOT / 'tests' / 'ledger' / 'obligations.tsv'
HEADER = 'program\tlocation\tcode\tsite\tstate\treason'
# The ledger's first line, prose for whoever finds the file: `recorded` skips it, the writer below writes it.
COMMENT = ('# Do not delete: each obligation of the corpus that is not proved, with the reason it is expected. Read by '
           'frontend/tests/test_obligations_audit.py; rewritten by frontend/tests/obligations_audit.py, which keeps each '
           'reason and this line. The generated cases in tests/test_guard_equivalence.py cover equivalent Value and Index '
           'guards and reachable zeros.')

sys.path[:0] = [str(ROOT / 'frontend')]
import marble_quantum as marble  # noqa: E402
from marble_quantum._native import compiler  # noqa: E402
from marble_quantum.diagnostics import MarbleError  # noqa: E402
from marble_quantum.semantics.hits import exact_consts  # noqa: E402
from marble_quantum.syntax import core_mlir  # noqa: E402

_LOCATION = re.compile(r'"([^"]*)":(\d+):(\d+)')


def relative(file: str) -> str:
    """A location's file as the ledger records it: a program relative to tests/programs, a library file
    (frontend/lib) relative to frontend/, as the compiler reports it from there (it reports a library file relative
    to the directory it runs in)."""
    path = Path(file).resolve()
    for base in (PROGRAMS, ROOT / 'frontend'):
        if path.is_relative_to(base):
            return str(path.relative_to(base))
    return file


def program_obligations(path: Path, data: bool = False) -> list[dict] | None:
    """The report's obligations for one program, as `check` has them or, with `data`, as `eval` does (the scalar tables'
    entries, and the consts the evaluator is run at); None for a file that is not a program that checks."""
    try:
        prog = marble.check_file(path)
    except MarbleError:
        return None
    consts = exact_consts(prog) if data else {}
    return json.loads(compiler.obligations(core_mlir.program(prog), consts, data)[0])['obligations']


def corpus_obligations(data: bool = False) -> dict[str, list[dict]]:
    out = {}
    for path in sorted(PROGRAMS.rglob('*.mb')):
        found = program_obligations(path, data)
        if found is not None:
            out[str(path.relative_to(PROGRAMS))] = found
    return out


def key_rows(obligations: dict[str, list[dict]]) -> list[tuple]:
    """(program, location, code, site, state) of each obligation not proved, in the order of the report."""
    rows = []
    for name, found in obligations.items():
        for o in found:
            if o['state'] != 'proved':
                file, line, col = _LOCATION.search(o['location']).groups()
                rows.append((name, f'{relative(file)}:{line}:{col}', o['code'], o['site'], o['state']))
    return rows


def recorded() -> dict[tuple, str]:
    lines = [line for line in LEDGER.read_text().splitlines() if not line.startswith('#')]
    assert lines[0] == HEADER
    return {tuple(f[:5]): f[5] for f in (line.split('\t') for line in lines[1:])}


if __name__ == '__main__':
    old = recorded() if LEDGER.exists() else {}
    keys = key_rows(corpus_obligations())
    LEDGER.write_text('\n'.join([COMMENT, HEADER, *('\t'.join([*k, old.get(k, '')]) for k in keys)]) + '\n')
    print(f'wrote {LEDGER}: {len(keys)} rows, {sum(not old.get(k) for k in keys)} without a reason')
