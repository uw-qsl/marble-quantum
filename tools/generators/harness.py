"""What every generator shares (tools/generators/__init__.py): a build of `marble-opt`, a watchdog around one run of it,
the judging of one program through the builds, and the report.

A generator module defines `add_arguments(parser)`, `programs(args)` (the program sources, in an order that depends on
the seed alone, so that a run stopped by its time limit has covered a prefix of the full run) and calls `main`.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir, core_mlir_read

ROOT = Path(__file__).resolve().parents[2]

# The harness's own settings; none of them is a limit of the compiler.
RUN_SECONDS = 20.0         # a run of marble-opt past this is killed and counted TIMEOUT: slowness is an error
RUN_MEMORY_MB = 2048       # and past this resident size, counted MEM
POLL_SECONDS = 0.25        # the watchdog's look at a run that has not ended
FIRST_WAIT_SECONDS = 0.5   # a run that ends within this is never watched
POINTS = (1, 2, 3)         # the parameter values N a normal form's denotation is compared at
TEXT_LIMIT = 6000          # characters of core text past which a program is skipped as too long (counted `long`)
EXAMPLES = 6               # outcomes are printed with this many of the shortest programs
OUTCOMES_OK = frozenset({'ok', 'front', 'long', 'skipped point', 'larger', 'smaller', 'same'})  # not findings


# Every normalization a generator runs enforces the termination order: a rule application that does not lower it is an
# error in the builds with assertions (by default only counted, the order being a development advisory); without
# assertions the option does nothing.
ENFORCED = 'enforce-termination-order=true'


@dataclass(frozen=True)
class Build:
    """A `marble-opt` and the options its normalization is run with (`seed=3`: the random order of seed 3)."""
    label: str
    path: Path
    options: str = ''

    @staticmethod
    def parse(spec: str) -> Build:
        """`dev`, `release`, `release:seed=3`, or a path to a marble-opt (with `:seed=K` too)."""
        name, _, option = spec.partition(':')
        path = Path(name) if '/' in name else ROOT / 'build' / name / 'compiler' / 'marble-opt'
        if not path.exists():
            raise SystemExit(f'generators: {path} does not exist (build it: cmake --build --preset {name})')
        options = ''
        if option:
            key, _, value = option.partition('=')
            if key != 'seed' or not value.isdigit():
                raise SystemExit(f'generators: build option `{option}`: only seed=K is known')
            options = f'random-seed={value}'
        return Build(spec, path, options)

    def normalization_flag(self) -> str:
        return f'--marble-normalize={" ".join(filter(None, (self.options, ENFORCED)))}'

    def normalize(self) -> list[str]:
        return [str(self.path), '--marble-unfold', self.normalization_flag(), '-']

    def verify(self) -> list[str]:
        return [str(self.path), '--marble-verify-normal', '--marble-pieces', '-']

    def again(self) -> list[str]:
        return [str(self.path), self.normalization_flag(), '-']


@dataclass(frozen=True)
class Run:
    returncode: int | None
    out: str
    err: str
    status: str  # ok, TIMEOUT or MEM


def _resident_mb(pid: int) -> float:
    try:
        out = subprocess.run(['ps', '-o', 'rss=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()
        return int(out) / 1024 if out else 0.0
    except (OSError, ValueError):
        return 0.0


def run(argv: Sequence[str], text: str, seconds: float = RUN_SECONDS) -> Run:
    """argv with `text` on its input, at the lowest priority, killed past `seconds` or RUN_MEMORY_MB."""
    process = subprocess.Popen(['nice', '-n', '19', *argv], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    started = time.monotonic()
    status = 'ok'
    try:
        out, err = process.communicate(text, timeout=FIRST_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        while True:
            try:
                out, err = process.communicate(timeout=POLL_SECONDS)
                break
            except subprocess.TimeoutExpired:
                pass
            if _resident_mb(process.pid) > RUN_MEMORY_MB:
                status = 'MEM'
            elif time.monotonic() - started > seconds:
                status = 'TIMEOUT'
            if status != 'ok':
                process.kill()
                out, err = process.communicate()
                break
    return Run(process.returncode, out or '', err or '', status)


def refusal_key(result: Run) -> str:
    """What a run that failed is counted as: its status, the rule that did not decrease, or the first error."""
    if result.status != 'ok':
        return result.status
    rule = re.search(r'the rule `([^`]*)` did not decrease', result.err)
    first = (result.err.strip().splitlines() or ['?'])[0]
    return rule.group(1) if rule else re.sub(r'^.*?error: ', '', first)[:90]


def same_matrix(want, got) -> bool:
    return want.shape == got.shape and bool(np.allclose(want, got))


class Session:
    """The programs of one generator through its builds, and what came of them."""

    def __init__(self, args: argparse.Namespace, *, verify: bool = True, points: Sequence[int] = POINTS,
                 idempotent: bool = False, seconds: float = RUN_SECONDS, text_limit: int | None = None):
        self.builds = [Build.parse(spec) for spec in args.builds.split(',')]
        self.sound = args.sound
        self.verify, self.points, self.idempotent = verify, tuple(points), idempotent
        self.seconds, self.text_limit = seconds, text_limit
        self.dump = Path(args.dump) if args.dump else None
        self.deadline = time.monotonic() + args.seconds if args.seconds else None
        self.outcomes: collections.Counter = collections.Counter()
        self.examples: dict = collections.defaultdict(list)
        self.programs = 0
        self.runs = 0
        self.stopped = False

    # -- one program

    def expired(self) -> bool:
        return self.deadline is not None and time.monotonic() > self.deadline

    def note(self, build: Build | None, key: str, example: str) -> None:
        self.outcomes[(build.label if build else '', key)] += 1
        self.examples[(build.label if build else '', key)].append(example)

    def record(self, build: Build, src: str, **fields) -> None:
        if self.dump is not None:
            with self.dump.open('a') as dump:
                dump.write(json.dumps({'build': build.label, 'src': src, **fields}) + '\n')

    def front_end(self, src: str):
        """The checked program and its core text, or None (counted `front`, or `long`). A refusal (MarbleError) is no
        finding of the compiler; any other exception is the front end's own bug, counted as a finding (`FRONT`)."""
        try:
            program = marble.check_source(src)
            text = core_mlir.program(program)
        except MarbleError:
            self.outcomes[('', 'front')] += 1
            return None
        except Exception as e:  # noqa: BLE001  (the front end's bug: reported, and the run goes on)
            self.note(None, 'FRONT', f'{src.splitlines()[-1]} :: {type(e).__name__}: {str(e)[:100]}')
            return None
        if self.text_limit is not None and len(text) > self.text_limit:
            self.outcomes[('', 'long')] += 1
            return None
        return program, text

    def examine(self, build: Build, program, text: str, src: str) -> str | None:
        """One build on one program: its normal form when every check passed, else None (the outcome is noted)."""
        line = src.splitlines()[-1]
        self.runs += 1
        result = run(build.normalize(), text, self.seconds)
        if result.status != 'ok' or result.returncode != 0:
            self.record(build, src, err=result.err, rc=result.returncode)
            self.note(build, refusal_key(result), line)
            return None
        if self.sound and not self.sound_normal_form(build, program, result.out, src, line):
            return None
        self.note(build, 'ok', line)
        return result.out

    def sound_normal_form(self, build: Build, program, out: str, src: str, line: str) -> bool:
        try:
            normal = core_mlir_read.read(out, 'nf')
        except Exception as e:  # noqa: BLE001
            self.note(build, 'READ', f'{line} :: {str(e)[:100]}')
            return False
        different = False
        for n in self.points:
            try:
                want = marble.evaluate_with_doubles(program, {'N': n}, {}).matrix
                got = marble.evaluate_with_doubles(normal, {p: n for p in normal.parameters}, {}).matrix
            except Exception:  # noqa: BLE001  (the denotation's size cap)
                self.outcomes[('', 'skipped point')] += 1
                continue
            different = different or not same_matrix(want, got)
        if different:
            self.record(build, src, out=out)
            self.note(build, 'DIFF', line)
            return False
        if self.verify:
            self.runs += 1
            checked = run(build.verify(), out, self.seconds)
            if checked.returncode != 0 or checked.status != 'ok':
                first = (checked.err.strip().splitlines() or [checked.status])[0]
                self.note(build, 'CHECK ' + re.sub(r'^.*?error: ', '', first)[:80], line)
                return False
        if self.idempotent:
            self.runs += 1
            again = run(build.again(), out, self.seconds)
            if again.returncode != 0 or again.status != 'ok' or again.out != out:
                self.note(build, 'NOT IDEMPOTENT', line)
                return False
        return True

    # -- the report

    def findings(self) -> dict:
        return {f'{label} {key}'.strip(): n for (label, key), n in self.outcomes.items() if key not in OUTCOMES_OK}

    def finish(self, name: str, planned: int | None) -> int:
        print(dict(self.outcomes))
        for (label, key), lines in self.examples.items():
            if key not in ('ok', 'smaller', 'same'):
                print(label, key, len(lines), '|', ' ;; '.join(sorted(lines, key=len)[:EXAMPLES]))
        summary = {'generator': name, 'programs': self.programs, 'planned': planned, 'runs': self.runs,
                   'stopped': self.stopped, 'outcomes': {f'{label} {key}'.strip(): n
                                                         for (label, key), n in sorted(self.outcomes.items())},
                   'findings': self.findings()}
        print('RESULT ' + json.dumps(summary))
        return 1 if summary['findings'] else 0


def common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--builds', default='dev,release',
                        help='comma-separated builds: dev, release, release:seed=K (the random order of seed K), or '
                             'a path to a marble-opt (default: dev,release)')
    parser.add_argument('--sound', action='store_true',
                        help='also compare the normal form\'s denotation with the program\'s, and run verify-normal')
    parser.add_argument('--dump', help='append each failure as a JSON line to this file')
    parser.add_argument('--seconds', type=float, default=0.0,
                        help='stop at the next program after this many seconds (default: run the whole count)')


def main(name: str, description: str, argv: Sequence[str] | None, add_arguments: Callable[[argparse.ArgumentParser], None],
         programs: Callable[[argparse.Namespace], Iterable[str]], *, forced_sound: bool = False,
         after: Callable[[Session, dict, str], None] | None = None, **session_options) -> int:
    """Runs the generator `name`: every source `programs(args)` gives through the builds, until its end or the time
    limit. `after(session, outputs, src)` sees each program's normal forms by build (copies.py compares their sizes)."""
    parser = argparse.ArgumentParser(prog=name, description=description)
    common_arguments(parser)
    add_arguments(parser)
    args = parser.parse_args(argv)
    if forced_sound:
        args.sound = True
    session = Session(args, **session_options)
    sources = programs(args)
    planned = len(sources) if hasattr(sources, '__len__') else getattr(args, 'count', None)  # type: ignore[arg-type]
    for src in sources:
        if session.expired():
            session.stopped = True
            break
        session.programs += 1
        front = session.front_end(src)
        if front is None:
            continue
        outputs = {}
        for build in session.builds:
            out = session.examine(build, front[0], front[1], src)
            if out is not None:
                outputs[build.label] = out
        if after is not None:
            after(session, outputs, src)
    return session.finish(name, planned)
