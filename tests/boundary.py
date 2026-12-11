"""The programs the boundary's tests run: the corpus's and the fuzzer's that check, printed as
the marble dialect, and marble-opt's print of them, verified and unfolded; each computed once for the session
(test_core_mlir, test_core_mlir_read, test_unfold)."""
import functools
import hashlib
import re
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
PROGRAMS = ROOT / 'tests' / 'programs'
sys.path.insert(0, str(ROOT / 'frontend' / 'tools'))
from fuzzing.families import FAMILIES  # noqa: E402
from fuzzing.programs import RandomPrograms  # noqa: E402

from native_override import MARBLE_OPT  # noqa: E402  (the tree under test's driver)
# Fuzzed programs: the fuzzer's generators (frontend/tools/fuzzing), each seeded by its index, so a run reproduces.
FUZZED = 40
SIZES = 3  # the denotations agree at the three smallest sizes of each domain

needs_opt = pytest.mark.skipif(not MARBLE_OPT.exists(),
                               reason=f'no marble-opt at {MARBLE_OPT}: build the compiler (tools/check.sh does)')


@functools.cache
def opt_prints_statistics() -> bool:
    """Whether this marble-opt prints the passes' statistics. LLVM compiles them out of a build without assertions,
    so a test that reads one cannot run there: it is skipped and says why, not failed on a missing key."""
    if not MARBLE_OPT.exists():
        return False
    text = core_mlir.program(marble.check_source('param N >= 1\n[| i + j | i, j : Range N |]\n', 'statistics.mb'))
    run = subprocess.run([str(MARBLE_OPT), '--marble-unfold', '--marble-normalize', '--mlir-pass-statistics', '-'],
                         input=text, capture_output=True, text=True, timeout=120)
    return run.returncode == 0 and '(S)' in run.stderr


needs_statistics = pytest.mark.skipif(
    not opt_prints_statistics(),
    reason=f'{MARBLE_OPT} prints no pass statistics (a build without assertions): run this test on the dev build')


@functools.cache
def programs() -> tuple:
    """(name, source, checked program, its path) for every program of the corpus (tests/programs) that
    checks, and the fuzzer's programs that check (some families make near misses on purpose)."""
    out = []
    for path in sorted(PROGRAMS.rglob('*.mb')):
        try:
            out.append((str(path.relative_to(PROGRAMS)), path.read_text(), marble.check_file(path), path))
        except MarbleError:
            continue
    makers = [RandomPrograms(), *FAMILIES.values()]
    for k in range(FUZZED):
        source = makers[k % len(makers)](random.Random(f'core-mlir/{k}'))
        try:
            out.append((f'fuzzed {k}', source, marble.check_source(source), None))
        except MarbleError:
            continue
    return tuple(out)


def opt(texts: list[tuple[str, str]], *passes: str) -> list[str]:
    """marble-opt's print of each (name, text), parsed and verified in one run split at `// -----`, after `passes`."""
    joined = '\n// -----\n'.join(f'// {name}\n{text}' for name, text in texts)
    res = subprocess.run([str(MARBLE_OPT), '--split-input-file', *passes, '-'], input=joined, capture_output=True,
                         text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-4000:]
    out = res.stdout.split('// -----\n')
    assert len(out) == len(texts)
    return out


@functools.cache
def printable() -> tuple:
    """(name, text, checked program, path) for each program printed, and the refused ones' errors by name."""
    out, refused = [], {}
    for name, _, prog, path in programs():
        try:
            out.append((name, core_mlir.program(prog), prog, path))
        except MarbleError as err:
            if err.code != 'too-large':
                raise
            refused[name] = err.message
    return tuple(out), refused


@functools.cache
def printed() -> tuple[list, list]:
    """The (name, text) of each program printed, and marble-opt's print of each, parsed and verified."""
    texts = [(name, text) for name, text, _, _ in printable()[0]]
    return texts, opt(texts)


@functools.cache
def unfolded() -> list:
    """marble-opt's print of each program printed, after --marble-unfold."""
    return opt(printed()[0], '--marble-unfold')


def unlocated(text: str) -> str:
    """`text` without its locations (the `loc(...)` ending a line, and the aliases of call-site chains): what a program
    prints as whatever file it was written in, for the texts of a program read back from the compiler's, whose source is
    the reader's own."""
    lines = (line.rpartition(' loc(')[0] or line for line in text.splitlines() if not line.startswith('#loc'))
    return '\n'.join(lines) + '\n'


def operations(text: str) -> int:
    return sum(1 for line in text.splitlines() if ' = marble.' in line)


def same_denotation(prog, read, name: str, wider: bool = False) -> int:
    """The two programs' denotations agree at the three smallest sizes of the first's domain; the sizes compared.
    `wider`: the second may hold terms wider than the first's (a normal form's index maps), which the denotation may
    refuse as too large where the first's is not: that size is not compared."""
    minima = prog.domain().minima
    # each with an imaginary part, so that a conj of it is visible
    consts = {c: complex(0.5 + 0.25 * k, 0.125 * (k + 1)) for k, c in enumerate(prog.constants)}
    compared = 0
    for j in range(SIZES):
        params = {p: minima.get(p, 0) + j for p in prog.parameters}
        try:
            want = marble.evaluate_with_doubles(prog, params, consts).matrix
        except MarbleError:  # refused by the denotation (too large): nothing to compare
            continue
        try:
            got = marble.evaluate_with_doubles(read, {p: params[p] for p in read.parameters}, consts).matrix
        except MarbleError as err:
            if not (wider and err.code == 'too-large'):
                raise
            continue
        assert want.shape == got.shape and np.allclose(want, got, rtol=1e-9, atol=1e-12), (name, params)
        compared += 1
    return compared


_DEF = re.compile(r'^\s*(%[\w.]+) = marble\.(\w+)(.*)$')
_END = re.compile(r'^\s*marble\.(yield|return) (%[\w.]+)')
_ALIAS = re.compile(r'^([#!][\w.]+) = (.*)$')
_CHAINS = ('add', 'matmul', 'kron')


def tree_key(text: str) -> str:
    """The result's tree as a key: each operation by its name, its attributes and types (aliases resolved) and its
    operands' keys in order, an add, matmul or kron's operands through those of the same operation (flattened), a
    binder by its header and its body's key; linear in the text, each value keyed once."""
    aliases = {}
    for line in text.splitlines():
        if m := _ALIAS.match(line):
            aliases[m.group(1)] = m.group(2)
    def resolved(s: str) -> str:
        return re.sub(r'[#!][\w.]+', lambda a: aliases.get(a.group(0), a.group(0)), s)
    scopes = [{}]          # the values of each open region, innermost last
    binders = []           # each open binder: its name, its header
    flat = {}              # a chain's operands, through chains of its operation
    def get(name):
        return next(scope[name] for scope in reversed(scopes) if name in scope)
    for line in text.splitlines():
        if m := _DEF.match(line):
            name, op, rest = m.groups()
            if rest.rstrip().endswith('{'):  # a binder: its body follows
                binders.append((name, op + resolved(rest)))
                scopes.append({})
                continue
            head, _, types = resolved(rest).rpartition(' : ')  # the types last: a formula may hold " : "
            operands = [get(r) for r in re.findall(r'%[\w.]+', head)]
            if op in _CHAINS:
                parts = [p for o in operands for p in (flat.get(o, [o]) if o.startswith(op + '(') else [o])]
                key = hashlib.sha1(f'{op}({",".join(parts)})'.encode()).hexdigest()
                key = op + '(' + key
                flat[key] = parts
            else:
                attrs = re.sub(r'%[\w.]+', '%', head)
                key = op + '(' + hashlib.sha1(f'{op}{attrs}|{types}|{",".join(operands)}'.encode()).hexdigest()
            scopes[-1][name] = key
        elif m := _END.match(line):
            if m.group(1) == 'return':
                return get(m.group(2))
            body = get(m.group(2))
            scopes.pop()
            name, header = binders.pop()
            scopes[-1][name] = 'binder(' + hashlib.sha1(f'{header}|{body}'.encode()).hexdigest()
    raise AssertionError('no marble.return')


def expanded_tree(text: str) -> int:
    """The size of the program's expanded tree: its terms as a tree, each counted at each use, a binder
    counted with its body, no yield."""
    size, binders = {}, []
    for line in text.splitlines():
        if m := _DEF.match(line):
            name, op, rest = m.groups()
            if op in ('sum', 'dsum'):  # counted at its yield, with its body
                binders.append(name)
            else:
                size[name] = 1 + sum(size.get(r, 0) for r in re.findall(r'%[\w.]+', rest.split(':')[0]))
        elif m := _END.match(line):
            if m.group(1) == 'return':
                return size[m.group(2)]
            size[binders.pop()] = 1 + size[m.group(2)]
    raise AssertionError('no marble.return')
