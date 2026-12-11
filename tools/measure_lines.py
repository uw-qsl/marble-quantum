#!/usr/bin/env python3
"""tools/measure_lines.py: the lines whose executions grew fastest between two compiles of one family, from the
measure build's counts (marble/math/Measure.h). Each compile runs in a process of its own on the measure
build's extension, its counts set to 0 before it and written as a raw profile after it; llvm-profdata and llvm-cov
(from the LLVM the build was configured with) give each line's executions and each function's entries; it lists the
lines and the functions whose executions grew fastest from the smaller member to the larger, among those
holding at least 1/SHARE of the larger compile's count. A profile covers the whole compile call, the writing of the
report's JSON included (compiler/lib/Entry/Report.cpp), which the report's own `measure.count` cannot hold. It names
the work a growth test on the compiler's count found; it decides nothing.

    tools/measure_lines.py [--native SO] [--lower] [--consts JSON] [--without RULE ...] [--top 15]
                           SOURCE_SMALL POINT_SMALL SOURCE_LARGE POINT_LARGE

A SOURCE is a file or the program's text; a POINT is JSON ({"n": 8}). The default extension is build/measure's.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / 'build' / 'measure' / 'bindings' / '_native.cpython-314-darwin.so'
HANG = 600  # seconds: a hang guard, never a measure
# llvm-cov derives some lines' counts by subtracting counters, and on a defaulted comparison or a coroutine's frame the
# difference can come out negative, printed modulo 2^64: such a line's count is unreadable and left out.
UNREADABLE = 2 ** 63
SHARE = 1000  # the growth list reads lines and functions holding at least 1/SHARE of the larger compile's count

# One compile in its own process: argv[1] the source, argv[2] the point, argv[3] the consts, argv[4] '1' to lower,
# argv[5] the profile's path, argv[6] the exploration rules left out.
CHILD = r'''
import json, sys
import native_override  # MARBLE_NATIVE first
import marble_quantum as marble
from marble_quantum._native import compiler, measure
from marble_quantum.syntax import core_mlir
source, point, consts, lower, path = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]), sys.argv[4] == '1', sys.argv[5]
without = json.loads(sys.argv[6])
core = core_mlir.program(marble.check_source(source))
assert measure.counts(), 'not the measure build'
measure.reset()
report = json.loads(compiler.compile(core, {k: [str(v)] for k, v in point.items()}, consts, False, False, lower,
                                     without_rules=without)[0])
assert measure.write_profile(path), 'the profile was not written'
print(json.dumps({'steps': report['work']['steps'], 'count': report['measure']['count']}))
'''


def llvm_prefix(native: Path) -> Path:
    """The LLVM the extension's build was configured with (its CMakeCache's MARBLE_LLVM_PREFIX)."""
    cache = native.resolve().parent.parent / 'CMakeCache.txt'
    for line in cache.read_text().splitlines():
        if line.startswith('MARBLE_LLVM_PREFIX:'):
            return Path(line.split('=', 1)[1])
    raise SystemExit(f'measure_lines: no MARBLE_LLVM_PREFIX in {cache}')


def compile_once(source: str, point: dict, consts: dict, lower: bool, without: list[str], native: Path,
                 profile: Path) -> dict:
    env = {**os.environ, 'MARBLE_NATIVE': str(native),
           'PYTHONPATH': os.pathsep.join(p for p in (str(ROOT / 'tests'), os.environ.get('PYTHONPATH')) if p)}
    cmd = ['perl', '-e', f'alarm {HANG}; exec @ARGV', '--', sys.executable, '-c', CHILD, source, json.dumps(point),
           json.dumps(consts), '1' if lower else '0', str(profile), json.dumps(without)]
    done = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT / 'frontend')
    if done.returncode != 0:
        raise SystemExit(f'measure_lines: the compile failed: {done.stderr.strip()[-400:]}')
    return json.loads(done.stdout.strip().splitlines()[-1])


def line_counts(profile: Path, native: Path, llvm: Path) -> dict[tuple[str, int], int]:
    """Each source line's executions in `profile`: llvm-cov's lcov export (DA:line,count under SF:file)."""
    merged = profile.with_suffix('.profdata')
    subprocess.run([str(llvm / 'bin' / 'llvm-profdata'), 'merge', '-sparse', '-o', str(merged), str(profile)],
                   check=True)
    lcov = subprocess.run([str(llvm / 'bin' / 'llvm-cov'), 'export', '-format=lcov', f'-instr-profile={merged}',
                           str(native)], check=True, capture_output=True, text=True).stdout
    out, file = {}, ''
    for line in lcov.splitlines():
        if line.startswith('SF:'):
            file = line[3:]
        elif line.startswith('DA:'):
            number, count = line[3:].split(',')[:2]
            if 0 < int(count) < UNREADABLE:
                out[(file, int(number))] = int(count)
    return out


def function_counts(profile: Path, llvm: Path) -> dict[str, int]:
    """Each function's entries in `profile` (llvm-profdata's `Function count`), by its demangled name."""
    merged = profile.with_suffix('.profdata')
    shown = subprocess.run([str(llvm / 'bin' / 'llvm-profdata'), 'show', '--all-functions', str(merged)], check=True,
                           capture_output=True, text=True).stdout
    names, counts, name = [], [], None
    for line in shown.splitlines():
        if line.startswith('  ') and line.rstrip().endswith(':') and not line.startswith('    '):
            name = line.strip()[:-1]
        elif line.strip().startswith('Function count:') and name is not None:
            names.append(name.split(';')[-1])
            counts.append(int(line.split(':')[1]))
            name = None
    demangled = subprocess.run([str(llvm / 'bin' / 'llvm-cxxfilt')], input='\n'.join(names), capture_output=True,
                               text=True, check=True).stdout.splitlines()
    out = {}
    for full, count in zip(demangled, counts):
        out[full] = out.get(full, 0) + count
    return out


def text_of(file: str, number: int) -> str:
    try:
        return Path(file).read_text().splitlines()[number - 1].strip()[:90]
    except (OSError, IndexError):
        return ''


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--native', default=str(NATIVE))
    parser.add_argument('--lower', action='store_true')
    parser.add_argument('--consts', default='{}')
    parser.add_argument('--top', type=int, default=15)
    parser.add_argument('--without', nargs='*', default=[], help='exploration rules left out of both compiles')
    parser.add_argument('small_source')
    parser.add_argument('small_point')
    parser.add_argument('large_source')
    parser.add_argument('large_point')
    args = parser.parse_args(argv)
    native = Path(args.native).resolve()
    llvm = llvm_prefix(native)
    read = lambda s: Path(s).read_text() if Path(s).is_file() else s  # noqa: E731
    consts = json.loads(args.consts)
    counts = []
    with tempfile.TemporaryDirectory(dir=ROOT / 'build' / 'measure') as scratch:
        for name, source, point in (('small', args.small_source, args.small_point),
                                    ('large', args.large_source, args.large_point)):
            profile = Path(scratch) / f'{name}.profraw'
            totals = compile_once(read(source), json.loads(point), consts, args.lower, args.without, native, profile)
            counts.append((totals, line_counts(profile, native, llvm), function_counts(profile, llvm)))
    (small, small_lines, small_functions), (large, large_lines, large_functions) = counts
    print(f"compiler's count {small['count']} -> {large['count']} ({large['count'] / max(small['count'], 1):.2f}x); "
          f"steps {small['steps']} -> {large['steps']} ({large['steps'] / max(small['steps'], 1):.2f}x)")
    floor = large['count'] // SHARE

    def growth_of(before: int, count: int) -> float:
        return count / before if before else float('inf')

    print(f"lines whose executions grew fastest (each at least 1/{SHARE} of the larger compile's count):")
    ranked = sorted(((key, count) for key, count in large_lines.items() if count >= floor),
                    key=lambda item: (-growth_of(small_lines.get(item[0], 0), item[1]), -item[1]))[:args.top]
    for (file, number), count in ranked:
        before = small_lines.get((file, number), 0)
        shown = re.sub(rf'^{re.escape(str(ROOT))}/', '', file)
        print(f'  {shown}:{number}  {before:,} -> {count:,} ({growth_of(before, count):.2f}x)  {text_of(file, number)}')
    print(f"functions whose entries grew fastest (each entered at least 1/{SHARE} of the larger compile's count):")
    ranked = sorted(((name, count) for name, count in large_functions.items() if count >= floor),
                    key=lambda item: (-growth_of(small_functions.get(item[0], 0), item[1]), -item[1]))[:args.top]
    for name, count in ranked:
        before = small_functions.get(name, 0)
        print(f'  {before:,} -> {count:,} ({growth_of(before, count):.2f}x)  {name[:150]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
