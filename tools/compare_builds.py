#!/usr/bin/env python3
"""tools/compare_builds.py: two builds of MARBLE compared by value on a stated set of programs. Each program of the
set is compiled at each of its sizes by each build, in a process of its own under a hang guard, and the two runs'
results are compared field by field: every difference is listed as worse, better, or changed but neither better nor
worse (text, bytes, counters, names), worse first; a field the tool does not know is listed as not judged.

A contradictory σ₁ certificate appears first and fails the comparison. Default-budget cuts are checked
against tests/ledger/default_work_cuts.tsv. A new cut or a stale ledger entry fails the comparison.
Worse is the maintainers' bar for a changed result: a result lost; the least α up, the same cost headline's α up,
or the least α·(T + R) up; an efficient point lost; a written circuit's counts up; a verdict or a claim weakened;
a count formula up or turned into an opaque call; a number the paper quotes changed; work (the meter's steps) grown
by more than a quarter. tools/compare_builds_rules.py says how each field is judged. Seconds and memory are never compared.
Source locations are compared relative to the recording's build.sourceTree, the checkout supplying the
program files. The recording's build.tree names the build's checkout and supplies the root for other locations.

    .venv/bin/python tools/compare_builds.py compare quick --old-tree BASE -o build/compare
                                     # BASE's build, then this checkout's, then their comparison (--old, --new: others)
    .venv/bin/python tools/compare_builds.py run SET -o RUN.json [--native SO] [--tree DIR] [--jobs N] [--only TEXT]
    .venv/bin/python tools/compare_builds.py diff OLD.json NEW.json [--all] [--json OUT.json]
    .venv/bin/python tools/compare_builds.py coverage RUN.json    # what of the build a run exercised

SET is a set's name (quick, full: tools/compare_builds/) or a set file. A build is an extension (--native; default
TREE's build/release one, else the one tools/setup.sh installed in TREE/.venv) and the front end of its tree (--tree,
default this checkout): an older extension does not load under this checkout's front end. The extension is copied
beside the run before the run starts, so that a rebuild during it changes nothing. Both builds should be built alike
(release with release): a build with assertions charges more work. A size whose compile passes the hang guard (HANG)
is recorded failed, and the program's next sizes run in a new process.

Explained differences: tools/compare_builds/explained.tsv (or --explained) lists differences made on purpose or found
to be fixes (an old value that was wrong), each against the base it was observed on (the old build's commit, or `*`):
base, program, size (or `*` for every size), field, old, new, reason. An entry a row names is listed as explained
with the row's reason; a row for this base that names no entry is listed as not judged (it no longer shows).

Exit status: 0 when nothing is worse; 1 when something is worse (the caller decides what to do with it); 3 when nothing
is worse but something is not judged (an unknown field, a missing record, or a target or route that cannot
be matched); 2 on a usage error.
coverage exits 1 when the run leaves a rule, an exploration rule, a construction or a refusal kind unexercised.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import compare_builds_judge as judge  # noqa: E402
import compare_builds_sets as sets  # noqa: E402
from expected_failures import read_rows  # noqa: E402

FORMAT = 1         # the run file's layout
HANG = 600         # seconds one size's compile may take: a guard against a hang, never a measure
JOBS = 2           # jobs at once (--jobs)
SHOWN = 3          # examples shown for each field of the neither list, without --all
WORKER = ROOT / 'tools' / 'compare_builds_record.py'
EXPLAINED = ROOT / 'tools' / 'compare_builds' / 'explained.tsv'  # the differences explained, against their base
REFUSAL_KINDS = ('outside the domain', 'undecided', 'out of a resource', 'no circuit at a size')
MARKS = ('least α', 'least α·(T + R)', 'both')


def native_of(tree: Path) -> Path:
    """A tree's extension: its release build's, else the one tools/setup.sh installed in its .venv (built Release)."""
    found = sorted((tree / 'build' / 'release' / 'bindings').glob('_native*.so')) or \
        sorted(tree.glob('.venv/lib/python*/site-packages/marble_quantum/_native*.so'))
    if not found:
        raise SystemExit(f'compare_builds: no extension in {tree}/build/release/bindings or {tree}/.venv: run '
                         'tools/setup.sh there, or name one with --native')
    return found[0]


def worker(tree: Path, native: Path, args: list[str], stdin: str | None, seconds: int) -> tuple[list[dict], str]:
    """The worker's JSON lines, and why it stopped early ('' when it ended): each line must come within `seconds` of
    the one before (the hang guard is per size), else the worker is killed."""
    env = {k: v for k, v in os.environ.items() if k != 'MARBLE_NATIVE'}  # the worker loads the build it is given
    command = [sys.executable, str(WORKER), str(tree), str(native), *args]
    lines: queue.Queue = queue.Queue()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          cwd=ROOT, env=env) as process:
        def read(stream, into):
            for text in stream:
                into.put(text)
            into.put(None)
        errors: list[str] = []
        threading.Thread(target=read, args=(process.stdout, lines), daemon=True).start()
        threading.Thread(target=lambda: errors.extend(process.stderr), daemon=True).start()
        process.stdin.write(stdin or '')
        process.stdin.close()
        out, stopped = [], ''
        while True:
            try:
                text = lines.get(timeout=seconds)
            except queue.Empty:
                process.kill()
                stopped = f'past the hang guard of {seconds} s'
                break
            if text is None:
                break
            if text.startswith('{'):
                try:
                    out.append(json.loads(text))
                except ValueError:
                    break  # cut off as it was written
        code = process.wait()
    if not stopped and code != 0:
        stopped = (''.join(errors).strip().splitlines() or [f'exit {code}'])[-1][:300]
    return out, stopped


def run_job(job: dict, tree: Path, native: Path) -> list[dict]:
    """The job's records, one per size: a size that hangs or crashes its worker is recorded failed, and the sizes
    after it run in a new worker."""
    spec = {**job, 'file': str(ROOT / job['file']) if job.get('file') else None}
    results: dict[int, dict] = {}
    start = 0
    while start < len(job['sizes']):
        lines, stopped = worker(tree, native, [], json.dumps({**spec, 'sizes': job['sizes'][start:]}), HANG)
        for line in lines:
            results[start + line.pop('index')] = line
        done = start + len(lines)
        if done < len(job['sizes']) and done not in results:
            results[done] = {'outcome': 'failed', 'message': stopped or 'the worker printed no result'}
        start = done + 1
    from marble_quantum.compiler_errors import is_compiler_fault  # the one predicate: a fault is never a refusal
    for result in results.values():
        if result['outcome'] == 'stopped':
            result['outcome'] = 'fault' if is_compiler_fault(result['message']) else 'refused'
    out = [{'program': job['name'], 'size': size, 'consts': job['consts'], 'quoted': job['quoted'],
            **results[k]} for k, size in enumerate(job['sizes'])]
    print(f"  {job['name']}: " + ', '.join(r['outcome'] for r in out), file=sys.stderr, flush=True)
    return out


def commit_of(tree: Path) -> str | None:
    """The tree's commit, where it is a git checkout."""
    done = subprocess.run(['git', '-C', str(tree), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 and (tree / '.git').exists() else None


def run(set_name: str, out: Path, native: Path | None, tree: Path, jobs: int, only: str,
        commit: str | None = None) -> dict:
    tree = tree.resolve()
    native = (native or native_of(tree)).resolve()
    out = out.resolve()  # the workers run in this checkout's root, not where the command was given
    out.parent.mkdir(parents=True, exist_ok=True)
    copy = out.with_suffix('.so')  # the extension as it was when the run started
    shutil.copyfile(native, copy)
    described, stopped = worker(tree, copy, ['describe'], None, HANG)
    if not described:
        raise SystemExit(f'compare_builds: the build {native} under {tree}/frontend does not load: {stopped}')
    job_list = sets.resolve(sets.load(set_name) if isinstance(set_name, str) else set_name, only)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        records = [r for rs in pool.map(lambda j: run_job(j, tree, copy), job_list) for r in rs]
    result = {'format': FORMAT, 'set': str(set_name),
              'build': {'native': str(native), 'tree': str(tree), 'sourceTree': str(ROOT),
                        'commit': commit or commit_of(tree),
                        'sha256': hashlib.sha256(copy.read_bytes()).hexdigest(), **described[0]},
              'records': records}
    if only:
        result['only'] = only
    out.write_text(json.dumps(result, ensure_ascii=False, indent=0) + '\n', encoding='utf-8')
    outcomes = {}
    for r in records:
        outcomes[r['outcome']] = outcomes.get(r['outcome'], 0) + 1
    print(f'compare_builds: {len(job_list)} programs, {len(records)} sizes through {native}: '
          + ', '.join(f'{v} {k}' for k, v in sorted(outcomes.items())) + f'; {out}')
    return result


def short(text: str, width: int = 160) -> str:
    return text if len(text) <= width else text[:width - 1] + '…'


def line(e: judge.Entry) -> str:
    return f'  {e.program} | {e.size} | {e.field}: {short(e.old)} -> {short(e.new)} ({e.why})'


def report(entries: list[judge.Entry], every: bool) -> None:
    counts = {v: sum(e.verdict == v for e in entries) for v in judge.ORDER}
    print('compare_builds: ' + ', '.join(f'{k} {v}' for k, v in counts.items()))
    for verdict, title in (('worse', 'WORSE'), ('better', 'BETTER'), ('explained', 'EXPLAINED'),
                           ('neither', 'CHANGED, NEITHER BETTER NOR WORSE'), ('not judged', 'NOT JUDGED')):
        listed = [e for e in entries if e.verdict == verdict]
        if not listed:
            continue
        print(f'{title} ({len(listed)})')
        if verdict != 'neither' or every:
            for e in listed:
                print(line(e))
            continue
        fields: dict[str, list] = {}
        for e in listed:  # by the field, the record's part named once ('least α: x', 'circuit both@0: y')
            fields.setdefault(e.field.split(': ', 1)[-1], []).append(e)
        for field, group in sorted(fields.items(), key=lambda kv: -len(kv[1])):
            print(f'  {field}: {len(group)} change(s)' + (f', e.g. (--all for every one)' if len(group) > SHOWN
                                                          else ''))
            for e in group[:SHOWN]:
                print('  ' + line(e))


def diff(old: Path, new: Path, every: bool, json_out: Path | None, ledger: Path | None = None) -> int:
    runs = [json.loads(p.read_text(encoding='utf-8')) for p in (old, new)]
    ledger = ledger or (EXPLAINED if EXPLAINED.exists() else None)
    entries = judge.judge(*runs, read_rows(ledger) if ledger else [])
    report(entries, every)
    if json_out:
        json_out.write_text(json.dumps([e.__dict__ for e in entries], ensure_ascii=False, indent=1) + '\n',
                            encoding='utf-8')
    return judge.status(entries)


def matched(result: dict, rules: set[str]) -> set[str]:
    """The rules among `rules` that match a program of the run's set (compiler.apply_rule, tests/test_rules.py's
    test), with this checkout's front end and extension: exploration applies some reduction rules, and the
    report counts only normalization's applications by name."""
    try:
        from marble_quantum._native import compiler
        from marble_quantum.syntax import core_mlir
        jobs = sets.resolve(sets.load(result['set']))
    except Exception:  # noqa: BLE001 - no set to read (a run of a set file since moved): nothing matched
        return set()
    found: set[str] = set()
    for job in jobs:
        try:
            text = core_mlir.program(sets.program(job['file'], job['source']))
        except Exception:  # noqa: BLE001 - a program the check rejects matches no rule
            continue
        for rule in rules - found:
            try:
                if compiler.apply_rule(text, rule)[1] > 0:
                    found.add(rule)
            except compiler.CompilerError:
                continue  # refused (past a budget): no match here
        if found == rules:
            break
    return found


def coverage(result: dict) -> dict[str, list[str]]:
    """What of the build the run did not exercise: each rule that neither applied in a report nor matches a program
    of the set, each exploration rule that never added a node, each construction in no headline, each refusal kind no
    record shows."""
    rules, exploration_rules, constructions, refusals = set(), set(), set(), set()
    for r in result['records']:
        kind = r.get('kind') or ''
        if r['outcome'] == 'rejected' and kind == 'domain':
            refusals.add('outside the domain')
        for k in REFUSAL_KINDS:
            if kind.startswith(k) or k in (r.get('message') or ''):
                refusals.add(k)
        report_ = r.get('report') or {}
        trace = report_.get('trace') or {}
        rules |= {k for k, v in (trace.get('rules') or {}).items() if v}
        counts = trace.get('explorationRules', trace.get(judge.LEGACY_EXPLORATION_RULES))
        exploration_rules |= {k for k, v in (counts or {}).items() if v}
        for m in report_.get('frontier') or []:
            if m.get('headline') in MARKS:
                constructions |= set(m.get('parts') or [])
        if any(c.get('refusal') for c in report_.get('circuits') or []):
            refusals.add('no circuit at a size')
    build = result['build']
    unapplied = set(build.get('rules', [])) - rules
    known_exploration_rules = build.get('explorationRules', build.get(judge.LEGACY_EXPLORATION_RULES, []))
    return {'rules': sorted(unapplied - matched(result, unapplied)) if unapplied else [],
            'explorationRules': sorted(set(known_exploration_rules) - exploration_rules),
            'constructions': sorted(set(build.get('constructions', [])) - constructions),
            'refusals': [k for k in REFUSAL_KINDS if k not in refusals]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('set')
    r.add_argument('-o', required=True, type=Path)
    r.add_argument('--native', type=Path)
    r.add_argument('--tree', type=Path, default=ROOT)
    r.add_argument('--jobs', type=int, default=JOBS)
    r.add_argument('--only', default='')
    r.add_argument('--commit', help="the tree's commit, where it is no git checkout")
    d = sub.add_parser('diff')
    d.add_argument('old', type=Path)
    d.add_argument('new', type=Path)
    d.add_argument('--all', action='store_true')
    d.add_argument('--json', type=Path)
    d.add_argument('--explained', type=Path, help=f'the explained ledger (default {EXPLAINED.relative_to(ROOT)})')
    c = sub.add_parser('compare')
    c.add_argument('set')
    c.add_argument('--old', type=Path)
    c.add_argument('--old-tree', type=Path, default=ROOT)
    c.add_argument('--new', type=Path)
    c.add_argument('--new-tree', type=Path, default=ROOT)
    c.add_argument('-o', required=True, type=Path)
    c.add_argument('--jobs', type=int, default=JOBS)
    c.add_argument('--only', default='')
    c.add_argument('--all', action='store_true')
    c.add_argument('--old-commit', help="the old tree's commit, where it is no git checkout")
    c.add_argument('--explained', type=Path)
    v = sub.add_parser('coverage')
    v.add_argument('run', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'run':
        run(args.set, args.o, args.native, args.tree, args.jobs, args.only, args.commit)
        return 0
    if args.command == 'diff':
        return diff(args.old, args.new, args.all, args.json, args.explained)
    if args.command == 'compare':
        run(args.set, args.o / 'old.json', args.old, args.old_tree, args.jobs, args.only, args.old_commit)
        run(args.set, args.o / 'new.json', args.new, args.new_tree, args.jobs, args.only)
        return diff(args.o / 'old.json', args.o / 'new.json', args.all, args.o / 'entries.json', args.explained)
    missing = coverage(json.loads(args.run.read_text(encoding='utf-8')))
    for what, names in missing.items():
        print(f'{what}: ' + ('every one exercised' if not names else 'not exercised: ' + ', '.join(names)))
    return 1 if any(missing.values()) else 0


if __name__ == '__main__':
    # A caller's MARBLE_NATIVE (the tests' way to name a build) is not this command's: its builds are named by
    # --native and --tree. Left set, the front end this process reads the sizes through would load one extension and
    # the tests' override a second copy of it, which ends the process.
    os.environ.pop('MARBLE_NATIVE', None)
    sys.exit(main())
