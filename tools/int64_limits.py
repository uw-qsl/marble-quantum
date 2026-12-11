#!/usr/bin/env python3
"""tools/int64_limits.py [TREE] [--out DIR] [--long]: the programs at and past the limits of a 64-bit integer
(tests/int64_limits: offsets of 2^62, 2^63 - 1, -2^63, 2^63, 2^64 and -2^64, lanes whose difference passes int64,
exponents and moduli past it, registers 2^61 to 2^64 qubits wide, and MLIR text the front end never writes) compiled,
lowering off, by TREE's marblec (default build/asan, built with AddressSanitizer and UndefinedBehaviorSanitizer, which
stop at the first undefined operation). Each run's outcome is compared with the one tests/ledger/int64_limits.tsv
expects, exactly:

  compiled                    the compile ends with a report, and no sanitizer reports;
  refused: WORDS              it ends with a diagnostic, not an internal error, WORDS its first clause
                              (tests/frontier_soundness.first_clause: without the numbers after it);
  internal error: WORDS       it ends with an internal error;
  undefined FUNCTION KIND     UndefinedBehaviorSanitizer reports an undefined operation of KIND (`negation`, `signed
                              integer overflow`: its message's words before its operands) in FUNCTION, our function
                              where it happened (`certify::Certifier::toeplitz`: the qualified name without `marble::`,
                              its parameters and an anonymous namespace), or where it names a library header
                              (std::abs's) the function of ours that called it. A report whose frames name no function
                              of ours is `undefined (unsymbolized) KIND`, which no row may expect: symbolize the build.
                              The file and line are printed, not compared, so that an edit above them fails nothing;
  hang                        still running after HANG seconds: a guard against a hang, and only limited evidence (a
                              clean compile here takes well under a second in the release build). Run only with
                              --long or MARBLE_LONG=1; otherwise its row is reported not run, never as passed.

Any other outcome (a memory error, an abort, an exit without a diagnostic) fails, and so does an expected undefined
operation, refusal or hang that no longer happens as named: a fix updates its row (the row's fault then goes from
tests/ledger/faults.tsv when no ledger names it). A `.mlir` program is given to marblec as it is (sizes `-`); a `.mb`
program through the front end's `marble core`. tools/check.sh runs it as one job of the sanitizer's, with lib.sh's
ASAN_OPTIONS and UBSAN_OPTIONS. Exit 0 when every program run does as expected, else 1; a line per program, and a
summary line last that counts the rows not run apart."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import expected_failures as E  # noqa: E402
from marble_quantum.compiler_errors import is_compiler_fault  # noqa: E402

LEDGER = E.LEDGERS / 'int64_limits.tsv'
HANG = 120  # seconds; the slowest clean program takes a few seconds under the sanitizers
COMPILED, REFUSED, INTERNAL, UNDEFINED, HANGS = 'compiled', 'refused', 'internal error', 'undefined', 'hang'
UNSYMBOLIZED = '(unsymbolized)'
# A sanitizer's report line, and a stack frame: `#3 0x0001 in marble::...(...) CertifierBoxes.cpp:125`, or with
# another symbolizer `#3 0x0001 in marble::...(...) (/path/marblec:arm64+0x1001)`.
RUNTIME_ERROR = re.compile(r'^(\S+?):(\d+):\d+: runtime error: (.*)$', re.M)
FRAME = re.compile(r'^\s*#\d+ 0x[0-9a-f]+ in (.*)$', re.M)
SOURCE = re.compile(r' (\w[\w.+-]*\.(?:cpp|h|inc)):(\d+)$')
# The kind of an undefined operation: its message's words before its operands (`negation of -9...`, `signed integer
# overflow: -2 - 9...`, `shift exponent 64 is too large`)
KIND = re.compile(r'[a-z][a-z ]*?(?= of |:| -?\d|$)')


def frame_of(text: str) -> tuple[str, str]:
    """(the function's signature, `File.cpp:line` or '') of a frame's text after `in`."""
    source = SOURCE.search(text)
    if source:
        return text[:source.start()], f'{source.group(1)}:{source.group(2)}'
    return (text.rsplit(' (', 1)[0] if text.endswith(')') and ' (/' in text else text), ''


def ours(signature: str) -> bool:
    """Whether a frame's function is in namespace marble (its return type, if printed, before it)."""
    return ' marble::' in ' ' + signature.replace('(anonymous namespace)::', '').split('(')[0]


def function_name(signature: str) -> str:
    """`certify::Certifier::toeplitz` of `marble::certify::Certifier::toeplitz(marble::saturate::ClassId, ...)`: the
    qualified name without `marble::`, its parameters, its return type or an anonymous namespace."""
    name = signature.replace('(anonymous namespace)::', '').split('(')[0].split(' ')[-1]
    return name.removeprefix('marble::')


def kind_of(what: str) -> str:
    found = KIND.match(what)
    return found.group(0).strip() if found else what.split()[0]


def outcome(returncode: int, output: str) -> tuple[str, str]:
    """(the outcome as the ledger names it; the detail printed) of one marblec run."""
    if returncode in (142, -14):
        return HANGS, f'still running after {HANG} s'
    report = RUNTIME_ERROR.search(output)
    if report:
        path, line, what = report.groups()
        where = f'{Path(path).name}:{line}: {what}'
        frame = next((f for f in map(frame_of, FRAME.findall(output)) if ours(f[0])), None)
        if frame is None:
            return f'{UNDEFINED} {UNSYMBOLIZED} {kind_of(what)}', where
        return f'{UNDEFINED} {function_name(frame[0])} {kind_of(what)}', f'{frame[1] or where.split(": ")[0]}: {what}'
    if 'AddressSanitizer' in output or 'LeakSanitizer' in output:
        summary = next((line for line in output.splitlines() if line.startswith('SUMMARY')), 'a sanitizer report')
        return 'memory error', summary
    if returncode not in (0, 1):
        return 'aborted', f'exit {returncode}: ' + (output.strip().splitlines() or [''])[-1][:200]
    error = next((line for line in output.splitlines() if ': error: ' in line), '')
    if returncode == 0:
        return (COMPILED, 'compiled') if not error else (f'{REFUSED}: {first_clause(error)}', error[:200])
    if not error:
        return 'no diagnostic', f'exit 1 without a diagnostic: {output.strip()[:160]}'
    message = error.split(': error: ', 1)[1]
    if is_compiler_fault(message):
        return f'{INTERNAL}: {first_clause(message)}', message[:200]
    return f'{REFUSED}: {first_clause(message)}', message[:200]


def first_clause(message: str) -> str:
    """A diagnostic's first clause (as tests/frontier_soundness.first_clause): without `internal error: `, and
    without what follows its first `: ` or `; `."""
    line = message.split(': error: ')[-1].removeprefix('internal error: ')
    return re.split(r': |; ', line, maxsplit=1)[0][:160]


def core_text(program: Path) -> str:
    """The program as the compiler reads it: a `.mlir` file as it is, else the front end's `marble core`."""
    if program.suffix == '.mlir':
        return program.read_text()
    sys.path.insert(0, str(ROOT / 'frontend'))
    import marble_quantum as marble
    from marble_quantum.syntax import core_mlir
    return core_mlir.program(marble.check_file(program))


def run(row: dict, tree: Path, out: Path) -> tuple[str, str]:
    """One row: its program's core text written to `out`, compiled by the tree's marblec at the row's sizes."""
    program = ROOT / row['program']
    name = f"{program.stem}-{row['sizes'].replace('=', '').replace(',', '-')}"
    core = out / f'{name}.mlir'
    core.write_text(core_text(program))
    args = [part for size in row['sizes'].split() if size != '-' for part in ('-p', size)]
    env = {**os.environ, 'UBSAN_OPTIONS': os.environ.get('UBSAN_OPTIONS', 'print_stacktrace=1:halt_on_error=1')}
    done = subprocess.run(['perl', '-e', f'alarm {HANG}; exec @ARGV', '--', str(tree / 'compiler' / 'marblec'),
                           '--no-lower', *args, '-o', str(out / name), str(core)],
                          capture_output=True, text=True, env=env, cwd=ROOT)
    return outcome(done.returncode, done.stdout + done.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('tree', nargs='?', default='build/asan', help='the build tree whose marblec runs')
    parser.add_argument('--out', default='build/int64-limits', help='where the core texts and reports are written')
    parser.add_argument('--long', action='store_true', default=os.environ.get('MARBLE_LONG') == '1',
                        help='run the hang probes too (MARBLE_LONG=1 sets it)')
    args = parser.parse_args(argv)
    tree, out = ROOT / args.tree, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows, wrong, tally, not_run = E.read_rows(LEDGER), [], {}, []
    for row in rows:
        if row['outcome'] == HANGS and not args.long:
            not_run.append(row)
            print(f"not run {row['program']} {row['sizes']}: the hang probe (fault {row['fault']}); --long or "
                  f"MARBLE_LONG=1 runs it")
            continue
        kind, detail = run(row, tree, out)
        ok = kind == row['outcome'] and UNSYMBOLIZED not in kind
        tally[kind.split(':')[0].split(' ')[0]] = tally.get(kind.split(':')[0].split(' ')[0], 0) + 1
        print(f"{'ok  ' if ok else 'FAIL'} {row['program']} {row['sizes']}: {kind} ({detail})"
              + ('' if ok else f"; expected {row['outcome']} (fault {row['fault']})"))
        if not ok:
            wrong.append(row['program'])
    counts = ', '.join(f'{count} {kind}' for kind, count in sorted(tally.items()))
    ran = len(rows) - len(not_run)
    print(f'int64 limits: {ran - len(wrong)} of {ran} programs run as expected ({counts}); '
          f'{len(not_run)} not run (the hang probes: --long or MARBLE_LONG=1)')
    return 1 if wrong else 0


if __name__ == '__main__':
    sys.exit(main())
