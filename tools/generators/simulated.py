"""The generators judged by the compiler, not by marble-opt's normal form (anchored.py, compositions.py): each program
compiled with lowering at its points, its least-α circuit simulated against the front end's denotation, in a worker
process replaced after a TIMEOUT (a native compile cannot be interrupted in-process). A program the front end rejects
is counted `front`; a compile past the work budget `budget` (a fallback's, exponential by design); a finding is a
MISMATCH (α·block is not the denotation), a REFUSED compile for any other cause, an ERROR (an internal error, such as a
circuit that keeps more qubits than its lemma counts, or an exception) or a TIMEOUT.

MARBLE_NATIVE=<path to _native*.so> judges another build's compiler (tests/native_override.py).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests'))
if os.environ.get('MARBLE_NATIVE'):  # before the harness's front end loads the installed extension
    import native_override  # noqa: F401,E402

from generators import harness  # noqa: E402
from marble_quantum.compiler_errors import is_compiler_fault  # noqa: E402
RUN_SECONDS = 60.0  # a compile and simulation of one program past this is a TIMEOUT: slowness is an error
EXAMPLES = 6        # each outcome is printed with this many of the shortest programs


def judge(src: str, points: list[dict[str, int]]) -> tuple[str, str]:
    """(the outcome, its detail) of one program: compiled at every point at once, each block against the denotation."""
    import numpy as np  # the worker's imports: the front end and the native module (MARBLE_NATIVE: another build's)

    import marble_quantum as marble
    from marble_quantum._native import compiler
    from marble_quantum.diagnostics import MarbleError
    from marble_quantum.syntax import core_mlir
    from corpus_compile import compare
    try:
        prog = marble.check_source(src)
    except MarbleError as err:
        return 'front', err.code
    targets = {p: [str(point[p]) for point in points] for p in (points[0] if points else {})}
    try:
        text, blocks, diagnostics, _ = compiler.simulate(core_mlir.program(prog), targets, {}, False, False)
    except compiler.CompilerError as err:
        errors = [line for line in str(err).splitlines() if 'error:' in line] or [str(err)]
        if any(is_compiler_fault(line) for line in errors):
            return 'ERROR', errors[0][:200]
        # a fallback past the work budget (the per-value loader is exponential by design): counted, not a finding
        budget = all('[out of a resource:' in line for line in errors)
        return ('budget' if budget else 'REFUSED'), errors[0][errors[0].find('error:'):][:200]
    report = json.loads(text)
    if not report['frontier']:
        return 'REFUSED', diagnostics.splitlines()[0][:160] if diagnostics else 'no result'
    head = report['frontier'][0]
    for k, point in enumerate(points or [{}]):
        rows, cols, entries, error, _ = blocks[k]
        if error:
            return 'unsimulable', error[:80]
        alpha = float(head['alpha']['decimal'][k])
        detail = compare(prog, point, {}, np.array(entries, dtype=complex).reshape(rows, cols), alpha)
        if detail is not None:
            return 'MISMATCH', f'{point}, {head["realization"][:80]}: {detail[:120]}'
    return 'ok', head['realization'][:60]


def worker(judged: Callable[[str], tuple[str, str]]) -> int:
    """Judges each program read from stdin (one JSON string a line), one JSON reply a line."""
    for line in sys.stdin:
        try:
            outcome = judged(json.loads(line))
        except Exception as err:  # noqa: BLE001  (an exception is an outcome: ERROR)
            outcome = ('ERROR', f'{type(err).__name__}: {err}'[:160])
        print(json.dumps(outcome), flush=True)
    return 0


class Pool:
    """One worker process of the generator `module`, replaced after a TIMEOUT."""

    def __init__(self, module: str):
        self.module = module
        self.process: subprocess.Popen | None = None

    def ask(self, src: str) -> tuple[str, str]:
        if self.process is None:
            self.process = subprocess.Popen([sys.executable, '-m', f'generators.{self.module}', '--worker'],
                                            cwd=Path(__file__).resolve().parent.parent, stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, text=True)
        self.process.stdin.write(json.dumps(src) + '\n')
        self.process.stdin.flush()
        reply: list[str] = []
        reader = threading.Thread(target=lambda: reply.append(self.process.stdout.readline()), daemon=True)
        reader.start()
        reader.join(RUN_SECONDS)
        if not reply or not reply[0]:
            self.process.kill()
            self.process.wait()
            self.process = None
            return 'TIMEOUT', f'past {RUN_SECONDS:.0f} s'
        return tuple(json.loads(reply[0]))

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            self.process.wait()


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--count', type=int, default=300)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)


def main(module: str, description: str, argv, programs: Callable[[argparse.Namespace], list[str]],
         judged: Callable[[str], tuple[str, str]]) -> int:
    """The harness's arguments (--builds and --sound are marble-opt's and ignored: the compiler judged is the editable
    install's, or MARBLE_NATIVE's), --seed and --count, and the run: each program through the worker, the outcomes and
    the RESULT line run_generators.py reads; exit 1 on a finding."""
    parser = argparse.ArgumentParser(prog=f'generators.{module}', description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    harness.common_arguments(parser)
    add_arguments(parser)
    args = parser.parse_args(argv)
    if args.worker:
        return worker(judged)
    started = time.monotonic()
    outcomes: collections.Counter = collections.Counter()
    examples: dict[str, list[str]] = collections.defaultdict(list)
    pool = Pool(module)
    count = stopped = 0
    for src in programs(args):
        if args.seconds and time.monotonic() - started > args.seconds:
            stopped = 1
            break
        count += 1
        outcome, detail = pool.ask(src)
        outcomes[outcome] += 1
        examples[outcome].append(src.splitlines()[-1] + '  -- ' + detail)
        if outcome.isupper() and args.dump:
            with open(args.dump, 'a') as out:
                out.write(json.dumps({'outcome': outcome, 'detail': detail, 'program': src}) + '\n')
    pool.close()
    print(dict(outcomes))
    for outcome, lines in examples.items():
        if outcome != 'ok':
            print(outcome, len(lines), '|', ' ;; '.join(sorted(lines, key=len)[:EXAMPLES]))
    findings = {o: n for o, n in outcomes.items() if o.isupper()}
    print('RESULT ' + json.dumps({'generator': module, 'programs': count, 'planned': args.count, 'runs': count,
                                  'stopped': bool(stopped), 'outcomes': dict(outcomes), 'findings': findings}))
    return 1 if findings else 0
