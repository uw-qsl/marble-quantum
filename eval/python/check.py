"""eval/python/check.py [NAME ...]: each evaluation program written in Python (eval/python/NAME.py, a function NAME under
@marble.program) held to its .mb file (eval/programs/NAME.mb), by two comparisons:
- the matrix, exactly, entry by entry, at the sizes and consts the evaluation simulates (eval/expected.json), wherever
  the denotation writes the matrix out (it refuses past its own bound of rows, as it does for the .mb file);
- each row of the evaluation table (eval/results/eval-table.json) compiled from both at the row's sizes and consts:
  alpha, its lower bound, and the T gates, rotations, qubits and gates of the circuit of least alpha and of the
  cheapest one.
A program that the front end's printer has no Python form of (marble.python.printer_programs) has no Python file, and
the check says why. With NAMEs, only those programs. Prints a line per comparison; exit 1 when one differs or fails, a
program with a Python form has no file, or one without has a file."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent
TABLE = EVAL / 'results' / 'eval-table.json'
LEDGER = EVAL / 'expected.json'
FIELDS = ('alpha', 'alpha_lower_bound', 't_count', 'rotation_count', 'qubits', 'gate_count', 'refusal')


def rows(names=()) -> list[dict]:
    """The table's rows (each names its program, and gives its sizes and consts or the language's refusal); only the
    named programs' when names are given."""
    return [row for row in json.loads(TABLE.read_text())['rows'] if not names or row['program'] in names]


def programs(names=()) -> list[str]:
    """The table's programs, in the order of their first row; only the named ones when names are given."""
    return list(dict.fromkeys(row['program'] for row in rows(names)))


def simulated(names=()) -> list[tuple[str, dict, dict]]:
    """(program, sizes, consts) at each size the evaluation simulates each program (eval/expected.json), with every set
    of consts the ledger or a row of the table gives the program; only the named programs' when names are given."""
    sizes_of: dict[str, list[dict]] = {}
    consts_of: dict[str, list[dict]] = {}
    for run in json.loads(LEDGER.read_text())['runs']:
        for entry in run['programs']:
            name = Path(entry['file']).stem
            sizes_of.setdefault(name, []).extend(dict(s) for s in entry.get('simulate') or [])
            consts_of.setdefault(name, []).append(dict(entry.get('consts') or {}))
    for row in rows():
        consts_of.setdefault(row['program'], []).append(dict(row.get('consts') or {}))
    out = []
    for name, sizes in sizes_of.items():
        for point in ((name, s, c) for s in sizes for c in consts_of[name]):
            if (not names or name in names) and point not in out:
                out.append(point)
    return out


def no_python_form(name: str) -> str | None:
    """Why the front end's printer writes no Python form of eval/programs/NAME.mb (a table whose length grows with a
    size, a subset type), or None when it writes one."""
    import marble_quantum as marble
    from marble_quantum.python.printer import NoPythonForm
    from marble_quantum.python.printer_programs import program_text
    try:
        program_text(marble.parse_file(EVAL / 'programs' / f'{name}.mb'), name)
    except NoPythonForm as err:
        return str(err)
    return None


def python_file(name: str) -> Path:
    return EVAL / 'python' / f'{name}.py'


def python_program(name: str):
    """The function `name` of eval/python/NAME.py, loaded from its file as a module of its own name, which
    sys.modules holds while the program is read (a class in it, a marble.Library, reads its source through it)."""
    path = python_file(name)
    if not path.is_file():
        raise FileNotFoundError(f'eval/python/{name}.py is missing')
    module_name = f'eval_python_{name}'
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return getattr(module, name)


def values(sizes: dict, consts: dict) -> dict:
    """A program's inputs as Python passes them: each size an int, each const an exact Fraction."""
    return {name: int(v) for name, v in sizes.items()} | {name: Fraction(v) for name, v in consts.items()}


def matrix_difference(name: str, sizes: dict, consts: dict) -> str | None:
    """None when the Python program's matrix is the .mb file's, entry by entry, at these sizes and consts (or where the
    denotation refuses to write the .mb file's matrix out, and so the Python program's too); otherwise what differs."""
    import marble_quantum as marble
    from marble_quantum.diagnostics import MarbleError
    from marble_quantum.python.exact import Exact
    program = python_program(name)
    try:
        written = marble.evaluate(marble.check_file(EVAL / 'programs' / f'{name}.mb'), sizes,
                                  {c: Fraction(v) for c, v in consts.items()}).matrix
    except MarbleError as err:
        if err.code == 'too-large':  # the denotation's own bound of rows
            return None
        raise
    python = program.matrix(**values(sizes, consts))
    if len(python) != len(written) or any(len(row) != len(other) for row, other in zip(python, written)):
        return f'the .py matrix is {len(python)} x {len(python[0]) if python else 0}, the .mb one {len(written)} x ' \
               f'{len(written[0]) if written else 0}'
    for r, (row, other) in enumerate(zip(python, written)):
        for c, (entry, value) in enumerate(zip(row, other)):
            if entry != Exact(None, value):  # decided exactly, as marble_math decides two exact values equal
                return f'entry ({r}, {c}): .py {entry!r}, .mb {Exact(None, value)!r}'
    return None


def summary(result) -> tuple:
    """What the comparison reads of a Result: the selection of least alpha, then the cheapest."""
    def one(r):
        return tuple(getattr(r, field) for field in FIELDS)
    return one(result), one(result.cheapest)


def from_mb(row: dict):
    """The Result of the row's .mb file, compiled as `marble compile` compiles it."""
    from marble_quantum.cli import main
    from marble_quantum.python.result import Result
    file = EVAL / 'programs' / f'{row["program"]}.mb'
    with tempfile.TemporaryDirectory() as out:
        argv = ['compile', str(file), '-o', out]
        argv += [a for name, value in row['size'].items() for a in ('-p', f'{name}={value}')]
        argv += [a for name, value in (row.get('consts') or {}).items() for a in ('-c', f'{name}={value}')]
        with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(printed):
            code = main(argv)
        if code != 0:
            raise RuntimeError(f'marble compile {file.name} exited {code}: {printed.getvalue()[-500:]}')
        return Result(json.loads((Path(out) / 'report.json').read_text()), {})


def row_difference(row: dict) -> str | None:
    """None when the row's two compilations agree; otherwise what differs."""
    if 'refused' in row:
        return f'the table records the .mb file as refused ({row["refused"]}), and the check compares no refusals'
    written = summary(from_mb(row))
    python = summary(python_program(row['program']).compile(**values(row['size'], row.get('consts') or {})))
    if written == python:
        return None
    return '; '.join(f'{which} {field}: .mb {a!r}, .py {b!r}'
                     for which, mb, py in (('least alpha', written[0], python[0]), ('cheapest', written[1], python[1]))
                     for field, a, b in zip(FIELDS, mb, py) if a != b)


def report(label: str, find) -> bool:
    """Prints SAME or DIFFERS for one comparison; True when it differs or fails."""
    try:
        difference = find()
    except Exception as err:  # a failure is reported with its comparison, and the others still run
        difference = f'{type(err).__name__}: {err}'
    print(f'{"SAME" if difference is None else "DIFFERS"} {label}' + (f': {difference}' if difference else ''),
          flush=True)
    return difference is not None


def main(names: list[str]) -> int:
    failed = False
    written = []
    for name in programs(names):
        why = no_python_form(name)
        if why is None:
            written.append(name)
        elif python_file(name).is_file():
            print(f'DIFFERS {name}: eval/python/{name}.py exists, but the printer has no Python form of it: {why}')
            failed = True
        else:
            print(f'NO PYTHON FORM {name}: {why}')
    for name, sizes, consts in simulated(written):
        failed |= report(f'matrix {name} {sizes} {consts}', lambda: matrix_difference(name, sizes, consts))
    for row in rows(written):
        label = f'row {row["row"]} {row["program"]} {row.get("size", {})} {row.get("consts") or {}}'
        failed |= report(label, lambda: row_difference(row))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
