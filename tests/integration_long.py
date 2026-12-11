"""The oracle's long mode, for fuzz runs outside the check:

    python tests/integration.py --long --out DIR [--seed S] [--minutes M]
    python tests/integration.py --case tests/integration_cases/FILE      (one case, exit 1 on a failure)

--long runs the corpus (the integration cases, the corpus, the eval) times its contexts (integration_contexts) times
its sizes, in an order fixed by the seed, then random programs forever: the front end's makers (RandomPrograms and the
FAMILIES of frontend/tools/fuzzing), and polynomials of tests/mathgen.py, until the minutes are up. Each failure is
written under DIR as a minimized repro (program.mb, the sizes and consts, the message); never in the repository unless
DIR is. The jobs run in a child process, restarted past a job that crashes it (the crash is then a failure too,
saved unminimized) or that runs over JOB_SECONDS."""
from __future__ import annotations

import argparse
import json
import random
import re
import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path

import corpus_compile as C
import integration
import integration_cases
import integration_contexts as X
import marble_quantum as marble
import rank_one_sums
from marble_quantum.diagnostics import MarbleError

JOB_SECONDS = 180      # a job's hard limit in the child (SIGALRM): a hang is a failure
SHRINK_ROUNDS = 3      # passes of line removal over a failing program
POLYNOMIALS = 20       # mathgen polynomials per batch of random jobs


def corpus() -> list[tuple[str, str, dict | None]]:
    """(label, source, consts) of the integration cases that are expected to pass, the corpus and the eval."""
    out = [(c.name, c.source, c.consts()) for c in integration_cases.cases() if c.path.suffix == '.mb' and not c.xfail]
    for pattern in ('tests/programs/corpus/[LW]*.mb', 'eval/programs/*.mb'):
        out += [(p.stem, p.read_text(), None) for p in sorted(C.ROOT.glob(pattern))]
    return out


def polynomials(seed: int, count: int) -> list[str]:
    """Programs `[| [i == j] * <polynomial> | ... |]` from mathgen's strategy, reproducible from the seed."""
    import hypothesis
    import mathgen
    trees: list = []

    @hypothesis.seed(seed)
    @hypothesis.settings(max_examples=count, database=None, deadline=None, suppress_health_check=list(hypothesis.HealthCheck))
    @hypothesis.given(mathgen.polynomials(depth=3, bases=mathgen.ALL_BASES))
    def draw(tree):
        trees.append(tree)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        draw()
    return [''.join(f'param {p}\n' for p in mathgen.PARAMS) + f'[| [i == j] * {render(t)} | i, j : Range 2 |]\n' for t in trees]


def render(tree) -> str:
    """A mathgen polynomial in the language's syntax."""
    kind = tree[0]
    if kind in ('int', 'param'):
        return f'({tree[1]})' if kind == 'int' and tree[1] < 0 else str(tree[1])
    if kind in ('add', 'sub', 'mul'):
        return f'({render(tree[1])} {dict(add="+", sub="-", mul="*")[kind]} {render(tree[2])})'
    if kind == 'neg':
        return f'(-{render(tree[1])})'
    if kind == 'powk':
        return f'({render(tree[1])})^{tree[2]}'
    return f'{tree[1]}^({render(tree[2])})'  # power


def randoms(seed: int):
    """Endless (label, source) of random programs: the front end's makers and mathgen's polynomials."""
    sys.path.insert(0, str(C.ROOT / 'frontend' / 'tools'))
    from fuzzing.families import FAMILIES
    from fuzzing.programs import RandomPrograms
    makers = [RandomPrograms(), *FAMILIES.values(), rank_one_sums.source]  # the last: complex vectors (the fused sum)
    for batch in range(1 << 30):
        for k in range(POLYNOMIALS):
            yield f'random {seed}.{batch}.{k}', makers[k % len(makers)](random.Random(f'integration/{seed}/{batch}/{k}'))
        for k, source in enumerate(polynomials(seed + batch, POLYNOMIALS)):
            yield f'polynomial {seed}.{batch}.{k}', source


def jobs(seed: int):
    """(label, source, sizes, consts), the corpus times contexts times sizes shuffled by source, then the randoms."""
    entries = corpus()
    random.Random(seed).shuffle(entries)
    sources = ((label, source, consts) for label, source, consts in entries)
    random_sources = ((label, source, None) for label, source in randoms(seed))
    for label, source, consts in (job for part in (sources, random_sources) for job in part):
        try:
            sizes = X.sizes(source, large=20)
            variants = [('', source), *X.contexts(source)]
        except MarbleError:
            continue  # the maker's near misses do not check
        for variant, text in variants:
            yield f'{label} {variant}'.strip(), text, sizes, consts


def signature(message: str) -> str:
    """A failure's kind: its message with numbers and long names dropped."""
    return re.sub(r'[\w.\-+]*\d[\w.\-+]*', '#', message.splitlines()[0])[:80]


def fails(source: str, sizes, consts, kind: str) -> bool:
    """Whether the program, checked, still fails with a message of the same signature."""
    try:
        marble.check_source(source)
        integration.check(source, sizes, consts, refuses='')
    except MarbleError:
        return False
    except Exception as err:
        return signature(f'{type(err).__name__}: {err}') == kind
    return False


def shrink(source: str, sizes, consts, kind: str) -> tuple[str, list]:
    """The program without the lines it does not need, and the failing size alone: a repro to read."""
    for point in sizes:
        if fails(source, [point], consts, kind):
            sizes = [point]
            break
    for _ in range(SHRINK_ROUNDS):
        lines, changed = source.splitlines(), False
        for k in range(len(lines) - 1):
            trial = '\n'.join(lines[:k] + lines[k + 1:]) + '\n'
            if fails(trial, sizes, consts, kind):
                source, changed = trial, True
                break
        if not changed:
            break
    return source, sizes


def save(out: Path, label: str, source: str, sizes, consts, message: str, minimize: bool = True) -> Path:
    kind = signature(message)
    if minimize:
        source, sizes = shrink(source, sizes, consts, kind)
    path = out / f'{len(list(out.glob("*/")))+1:03d}-{re.sub(r"[^A-Za-z0-9]+", "-", label)[:40]}'
    path.mkdir(parents=True)
    (path / 'program.mb').write_text(source)
    (path / 'case.json').write_text(json.dumps({'label': label, 'sizes': sizes, 'consts': consts, 'message': message}, indent=1))
    return path


def worker(args) -> int:
    """The child: jobs from index `start` until the deadline, each with a hard limit; a failure is saved."""
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError(f'a job over {JOB_SECONDS} s')))
    state = args.out / 'current.json'
    for k, (label, source, sizes, consts) in enumerate(jobs(args.seed)):
        if k < args.start:
            continue
        if time.time() > args.deadline:
            return 0
        state.write_text(json.dumps({'k': k, 'label': label, 'source': source, 'sizes': sizes, 'consts': consts}))
        signal.alarm(JOB_SECONDS)
        try:
            integration.check(source, sizes, consts, refuses='')
        except Exception as err:
            message = f'{type(err).__name__}: {err}'
            print(f'FAIL {label}: {message[:200]}', flush=True)
            save(args.out, label, source, sizes, consts, message)
        finally:
            signal.alarm(0)
    return 0


def long_run(args) -> int:
    """The parent: the worker restarted past a job that kills it or hangs it beyond its own alarm."""
    args.out.mkdir(parents=True, exist_ok=True)
    deadline, start = time.time() + 60 * args.minutes, 0
    command = [sys.executable, str(Path(__file__).with_name('integration.py')), '--worker', '--out', str(args.out),
               '--seed', str(args.seed), '--deadline', str(deadline)]
    while time.time() < deadline:
        try:
            code = subprocess.run([*command, '--start', str(start)], timeout=deadline - time.time() + 2 * JOB_SECONDS).returncode
        except subprocess.TimeoutExpired:
            code = 'timeout'
        if code == 0:
            break
        job = json.loads((args.out / 'current.json').read_text())
        message = f'the compiler process died (exit {code})'
        print(f'CRASH {job["label"]}: {message}', flush=True)
        save(args.out, job['label'], job['source'], job['sizes'], job['consts'], message, minimize=False)
        start = job['k'] + 1
    reached = json.loads((args.out / 'current.json').read_text())['k'] if (args.out / 'current.json').exists() else 0
    print(f'done: {reached} jobs reached, {len(list(args.out.glob("*/")))} failures saved in {args.out}')
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--long', action='store_true')
    ap.add_argument('--case', type=Path)
    ap.add_argument('--out', type=Path, help='the directory the failures are saved in (--long)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--minutes', type=float, default=10.0)
    ap.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--start', type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument('--deadline', type=float, default=0.0, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.case:
        integration_cases.run(integration_cases.load(args.case))
        sys.exit(0)
    if (args.long or args.worker) and not args.out:
        ap.error('--out DIR is required: failures are never written in the repository by default')
    sys.exit(worker(args) if args.worker else long_run(args) if args.long else ap.print_help())
