#!/usr/bin/env python3
"""tools/fault_fires.py FAULT: whether a planted fault changes anything on its base programs
(tests/ledger/variant_fault_bases.tsv). Each base is compiled at its sizes with every frontier member's circuit
written, once with no fault and once with the fault on, a process each, and what the compiler returned is compared:
the report, the files, the diagnostics, or the error it raised. A fault that changes none of it never ran: the code
no longer reaches its site on any path its bases take. tools/fault_check.sh asks this before it runs the whole Python
suite for a fault that neither lit nor the unit tests caught, so that a dead site costs seconds and not the suite's
hours. (Lit and the unit tests reach faults these programs do not: a fault they catch is not asked.)

Exit 0: the fault fires on a base (named). 1: it fires on none. 3: the ledger names no base for it.

    MARBLE_NATIVE=build/faults/bindings/_native*.so PYTHONPATH=tests:tools .venv/bin/python tools/fault_fires.py FAULT
"""
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASES = ROOT / 'tests' / 'ledger' / 'variant_fault_bases.tsv'
SWITCHES = {
    'MARBLE_COMPILER_FAULT': 'compiler/include/marble/Transforms/Faults.def',
    'MARBLE_MATH_FAULT': 'math/include/marble/math/Faults.def',
}
HANG = 600  # seconds a base may take, a guard against a hang only


def switch_of(fault: str) -> str | None:
    for variable, path in SWITCHES.items():
        if fault in re.findall(r'^MARBLE_FAULT_POINT\(\w+,\s*"([^"]+)"', (ROOT / path).read_text(), re.M):
            return variable
    return None


def bases_of(fault: str) -> list[str]:
    rows = csv.DictReader((line for line in BASES.read_text().splitlines() if not line.startswith('#')),
                          delimiter='\t')
    return [base for row in rows if row['fault'] == fault for base in row['bases'].split()]


def observe(path: str) -> None:
    """The child: what the compiler returns for the program at each of its sizes, as one digest a size."""
    import native_override  # noqa: F401  (MARBLE_NATIVE's extension)
    import marble_quantum as marble
    from marble_quantum._native import compiler
    from marble_quantum.syntax import core_mlir
    import frontier_soundness as F

    text = (ROOT / path).read_text()
    program = marble.check_file(ROOT / path)
    core = core_mlir.program(program)
    points, consts = F.program_sizes(program, text)
    seen = {}
    for point in points:
        targets = {name: [str(value)] for name, value in point.items()}
        try:
            returned = repr(compiler.compile(core, targets, consts, frontier='⟨'))
        except Exception as err:  # noqa: BLE001  (a refusal or an internal error is an observation too)
            returned = f'{type(err).__name__}: {err}'
        seen[F.sizes_text(point)] = hashlib.sha256(returned.encode()).hexdigest()
    print(json.dumps(seen))


def observed(path: str, variable: str | None, fault: str) -> str:
    env = {**os.environ, **dict.fromkeys(SWITCHES, ''), 'PYTHONPATH': 'tests:tools'}
    if variable:
        env[variable] = fault
    child = subprocess.run(['perl', '-e', f'alarm {HANG}; exec @ARGV', '--', sys.executable, __file__, '--observe', path],
                           cwd=ROOT, env=env, text=True, capture_output=True, check=False)
    last = child.stderr.strip().splitlines()
    return child.stdout.strip() if child.returncode == 0 else f'exit {child.returncode}: {last[-1] if last else ""}'


def main() -> int:
    if sys.argv[1] == '--observe':
        observe(sys.argv[2])
        return 0
    fault = sys.argv[1]
    variable = switch_of(fault)
    if variable is None:
        print(f'{fault} is no fault point of {", ".join(SWITCHES.values())}')
        return 2
    bases = bases_of(fault)
    if not bases:
        print(f'{fault}: {BASES.name} names no base program for it')
        return 3
    for base in bases:
        clean = observed(base, None, fault)
        if clean.startswith('exit '):
            print(f'{fault}: {base} does not compile with no fault ({clean})')
            return 2
        if observed(base, variable, fault) != clean:
            print(f'{fault} fires on {base}')
            return 0
        print(f'{fault} changes nothing on {base}')
    print(f'{fault}: NO EFFECT on its base programs: the code does not reach its site there')
    return 1


if __name__ == '__main__':
    sys.exit(main())
