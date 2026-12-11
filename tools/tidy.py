"""tools/tidy.py [--jobs N] [--shard K/S] CLANG_TIDY BUILD: clang-tidy on every translation unit of ours (math/,
compiler/, bindings/) in BUILD's compilation database (with --shard, the K-th of S parts by path, so that check.sh's
pool runs them as jobs of their own), N at a time, skipping one that was clean before when nothing it reads of this
checkout has changed since. Its key hashes clang-tidy's version, the .clang-tidy files, its compile command and the
contents of the files under the checkout that it includes (ninja's record of its object's dependencies, generated
headers among them); a header outside the checkout, the toolchain's, is keyed by its path in the command. A clean run
leaves the key in BUILD/tidy-clean/. A unit with no record (never built) is always checked. A finding fails, with its
output, and so does finding no file of ours."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def recorded_deps(build: Path) -> dict[str, list[str]]:
    """Each object's dependencies, absolute, as ninja recorded them when it built the object."""
    out: dict[str, list[str]] = {}
    current: list[str] = []
    text = subprocess.run(['ninja', '-C', str(build), '-t', 'deps'], capture_output=True, text=True, check=True).stdout
    for line in text.splitlines():
        if line and not line.startswith(' '):
            current = out.setdefault(str((build / line.split(':', 1)[0]).resolve()), [])
        elif line.strip():
            current.append(str((build / line.strip()).resolve()))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=int, default=os.cpu_count() or 2)
    parser.add_argument('--shard', default='0/1', help='K/S: the K-th of S parts of the units, by path')
    parser.add_argument('tidy')
    parser.add_argument('build', type=Path)
    args = parser.parse_args()
    build = args.build.resolve()
    ours = tuple(f'{ROOT}/{d}/' for d in ('math', 'compiler', 'bindings'))
    units = [u for u in json.loads((build / 'compile_commands.json').read_text())
             if str(Path(u['file']).resolve()).startswith(ours)]  # resolved, as ROOT is: a checkout may be a link
    if not units:
        print(f'clang-tidy: no file of ours in {build / "compile_commands.json"}')  # checking nothing must not pass
        return 1
    k, s = (int(v) for v in args.shard.split('/'))
    units = sorted(units, key=lambda u: u['file'])[k::s]
    version = subprocess.run([args.tidy, '--version'], capture_output=True, text=True, check=True).stdout
    # Every .clang-tidy that applies: the checkout's, outside its build trees, and those above it.
    found = [p for p in ROOT.rglob('.clang-tidy') if 'build' not in p.relative_to(ROOT).parts]
    found += [d / '.clang-tidy' for d in ROOT.parents if (d / '.clang-tidy').is_file()]
    configs = ''.join(str(p) + p.read_text() for p in sorted(found))
    deps = recorded_deps(build)
    digests: dict[str, bytes] = {}

    def digest(path: str) -> bytes:
        if path not in digests:
            try:
                digests[path] = hashlib.sha256(Path(path).read_bytes()).digest()
            except OSError:
                digests[path] = b'missing'
        return digests[path]

    clean = build / 'tidy-clean'
    clean.mkdir(exist_ok=True)
    todo = []
    for unit in units:
        files = deps.get(str(Path(unit['directory'], unit['output']).resolve()))
        if not files:
            todo.append((unit, None))
            continue
        key = hashlib.sha256((version + configs + unit['command']).encode())
        for path in sorted(f for f in set(files) if f.startswith(f'{ROOT}/')):
            key.update(path.encode() + digest(path))
        if not (clean / key.hexdigest()).exists():
            todo.append((unit, key.hexdigest()))

    def check(job):
        unit, key = job
        run = subprocess.run([args.tidy, '-p', str(build), '--quiet', unit['file']], capture_output=True, text=True)
        found = run.returncode != 0 or re.search(r'(warning|error):', run.stdout) is not None
        if not found and key is not None:
            (clean / key).touch()
        return unit['file'], found, run.stdout + run.stderr

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        bad = [(f, out) for f, found, out in pool.map(check, todo) if found]
    for f, out in bad:
        print(f'==== {f}\n{out}')
    print(f'clang-tidy: {len(units)} files, {len(todo)} checked and {len(units) - len(todo)} unchanged since a clean run, '
          f'{"no finding" if not bad else f"findings in {len(bad)}"}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
