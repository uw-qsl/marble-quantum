"""The eval programs as matrices, for the checks against their papers (eval/sources/check_sources.py): a program
evaluated whole, or one of its definitions alone (the program cut at its `# the result` line, the definition's name
appended), by the front end's denotation with its evaluation guard raised (tools/eval_one.py's raised_guard); and the
record of each comparison with a matrix written from a paper's equations."""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # the checkout
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tests'))
import corpus_compile as C  # noqa: E402
import marble_quantum as marble  # noqa: E402
import qasm_sim  # noqa: E402
import qasm_sparse  # noqa: E402
from eval_one import raised_guard  # noqa: E402
from marble_quantum._native import compiler  # noqa: E402
from marble_quantum.syntax import core_mlir  # noqa: E402

PROGRAMS = ROOT / 'eval' / 'programs'
LIB = [str(ROOT / 'frontend' / 'lib')]
LARGEST = 2 ** 16  # rows or columns of the largest matrix compared (F2 on two sites: 216 x 46656)
TOLERANCE = 1e-12  # entrywise, absolute: the references are built in doubles from exact entries
# What a program's matrix is read from: its denotation, or the OpenQASM file the compiler writes for a headline, read
# by tests/qasm_sparse.py (the independent reader, on sparse states) and scaled by that headline's alpha.
MODES = ('denotation', 'least α', 'least α·(T + R)')
MODE = 'denotation'
SIMULATED_COLUMNS = 2 ** 10  # within this many data-register codes a file is read whole (each code a column run)
# Past them, the matrix's own columns alone (its padding columns unread), where the read's estimated work (live entries
# per column in a sample of SAMPLE columns, times the columns, times the statements) is within LOCAL_WORK, or with ALL
# (check_sources --all, for a larger machine); a file past it is deferred, its checks skipped and listed. Measured
# 26 October on the wide files: every one but the F3 files at most 9e11 (the F2 block at n = 1, minutes on ten cores),
# the F3 files 2e13 to 3e13 (hours: 19,683 columns in about three hours on ten cores); the bound between them.
SAMPLE = 8
LOCAL_WORK = 4e12
ALL = False
ROUNDING = 1e-9              # a written angle's rounding, its error through the circuit (relative to alpha)
REBUILT = 1e-7               # in a file mode, where a check rebuilt the matrix (an embedding): relative to its scale

_checked: dict = {}
_written: dict = {}
_read: dict = {}  # a written file's block, read once
_pool: list = []  # the processes that read a file's columns in parts, started at the first file
# the readers: MARBLE_READERS, else the CPUs this process may run on (a cluster job's allotment, not its node's)
READERS = int(os.environ.get('MARBLE_READERS') or (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity')
                                                   else os.cpu_count()))


def checked(name: str, block: str | None = None, text: str | None = None):
    """The program `name` (a file of eval/programs), or its definition `block` alone, or `text` in its place (a copy of
    it rewritten, for a program the language refuses: its data table given as a definition)."""
    key = (name, block, text)
    if key not in _checked:
        path = PROGRAMS / name
        if block is None and text is None:
            _checked[key] = marble.check_file(str(path), lib_dirs=LIB)
        else:
            if text is None:
                lines = path.read_text().splitlines()
                cut = next(k for k, line in enumerate(lines) if line.strip().startswith('# the result'))
                text = '\n'.join(lines[:cut] + [block]) + '\n'
            _checked[key] = marble.check_source(text, name=f'{name}:{block or "rewritten"}', lib_dirs=LIB, path=path)
    return _checked[key]


class Written(np.ndarray):
    """A matrix read from a written file, with the tolerance its reading carries (alpha's decimal, the angles'
    rounding), kept through the checks' permutations and slices."""

    def __array_finalize__(self, obj):
        self.tolerance = getattr(obj, 'tolerance', TOLERANCE)
        self.unread = getattr(obj, 'unread', None)  # why a file was not read (its entries NaN), or None


def unread(shape, why: str) -> Written:
    out = np.full(shape, np.nan).view(Written)
    out.unread = why
    return out


def matrix(name: str, params: dict | None = None, consts: dict | None = None, block: str | None = None,
           text: str | None = None) -> np.ndarray:
    """The program's matrix (or its definition `block`'s, or `text`'s in its place) at those sizes and consts, as
    complex doubles: its denotation, or in a file mode (MODE) its written file's."""
    params, consts = params or {}, consts or {}
    with raised_guard(LARGEST):
        den = marble.evaluate_with_doubles(checked(name, block, text), params, consts)
    if MODE != 'denotation':
        return written(name, params, consts, block, text, den)
    m = np.asarray(den.matrix)
    return np.vectorize(complex, otypes=[complex])(m) if m.dtype == object else m.astype(complex)


def written(name, params, consts, block, text, den) -> np.ndarray:
    """alpha * B of the counted OpenQASM file the compiler writes for MODE's headline at those sizes, read by
    tests/qasm_sparse.py, at the denotation's rows and columns in its order. A file within SIMULATED_COLUMNS codes is
    read whole, a wider one at the matrix's own columns alone. NaN (not read: the check is skipped, the array's `unread`
    saying why) where no file is written for the headline or a wide file's read is past LOCAL_WORK; inf where
    the file is not 0 on padding (every padding entry of a file read whole, the padding rows of the columns read of a
    wider one)."""
    shape = (len(den.rows), len(den.columns))
    if text is not None:  # a program the language refuses, rewritten for its check: the eval writes no file for it
        return unread(shape, 'a program the language refuses, rewritten for its check')
    prog = checked(name, block, text)
    key = (name, block, text, tuple(sorted(params.items())), tuple(sorted(consts.items())))
    if key not in _written:
        report, files, diagnostics, failed = compiler.compile(
            core_mlir.program(prog), {p: [str(v)] for p, v in params.items()}, {c: str(v) for c, v in consts.items()},
            False, False, True)
        assert not failed, diagnostics
        _written[key] = (json.loads(report), dict(files))
    report, files = _written[key]
    circuit = next((c for c in report['circuits'] if c['target'] == 0 and c['headline'] in (MODE, 'both')), None)
    if circuit is None or not circuit.get('file') or circuit['file'] not in files:
        why = (circuit or {}).get('refusal') or 'no circuit for the headline'
        return unread(shape, f'no file written: {why}')
    text_qasm = files[circuit['file']]
    codes = 1 << sum(q.startswith('data[') for q in qasm_sim.Program(text_qasm).qubits)
    r = C.codes(den.rows, C.extents(prog.result_type.out, params))
    c = C.codes(den.columns, C.extents(prog.result_type.inp, params))
    # every column within SIMULATED_COLUMNS codes; past them the matrix's own columns alone, within LOCAL_WORK
    columns = None if codes <= SIMULATED_COLUMNS else tuple(sorted(set(int(k) for k in c)))
    if columns is not None and not ALL and (text_qasm, columns) not in _read:
        estimate = qasm_sparse.work(text_qasm, columns[::max(1, len(columns) // SAMPLE)][:SAMPLE], len(columns))
        if estimate > LOCAL_WORK:
            return unread(shape, f'deferred to a larger machine (check_sources --all): {len(columns)} columns, '
                                 f'about {estimate:.0e} entry-steps, past {LOCAL_WORK:.0e}')
    head = next(m for m in report['frontier'] if m.get('headline') == circuit['headline'])
    try:
        alpha, slack = float(Fraction(head['alpha']['at'][0])), 0.0  # exact where alpha is rational
    except (ValueError, ZeroDivisionError):
        alpha = float(head['alpha']['decimal'][0])
        slack = alpha * 1e-9  # ten digits, rounded up
    if (text_qasm, columns) not in _read:
        if not _pool:
            _pool.append(concurrent.futures.ProcessPoolExecutor(READERS))
        _read[text_qasm, columns] = qasm_sparse.block_parallel(text_qasm, pool=_pool[0], parts=READERS,
                                                               columns=columns)
    full = alpha * _read[text_qasm, columns]
    out = full[np.ix_(r, c)].view(Written)
    out.tolerance = TOLERANCE + slack + ROUNDING * max(1.0, alpha)
    padding = np.abs(full if columns is None else full[:, list(columns)])  # the columns read, every row
    padding[np.ix_(r, c if columns is None else np.searchsorted(columns, c))] = 0.0
    if padding.max(initial=0.0) > out.tolerance:
        out[...] = np.inf
    return out


@dataclass
class Check:
    rows: str     # the eval table's rows
    program: str
    label: str    # what is compared with what, and where in the paper
    expect: str   # 'same': the program is the paper's matrix; 'different': a control, a reading the program is not
    shape: tuple
    diff: float   # max |entry difference|; inf where the shapes differ
    same: bool

    @property
    def ok(self) -> bool:
        return self.same == (self.expect == 'same')


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    skipped: list[tuple] = field(default_factory=list)  # (rows, program, label, why) of the files not read
    quiet: bool = False

    def compare(self, rows, program: str, label: str, ours, ref, expect: str = 'same') -> Check:
        """Ours against the reference entry by entry, recorded and printed."""
        assert expect in ('same', 'different'), expect
        tolerance, why = getattr(ours, 'tolerance', None), getattr(ours, 'unread', None)
        ours, ref = np.asarray(ours, dtype=complex), np.asarray(ref, dtype=complex)
        if tolerance is None:
            tolerance = TOLERANCE if MODE == 'denotation' else REBUILT * max(1.0, float(np.abs(ref).max(initial=0.0)))
        if np.isnan(ours).any():  # a file not read here (Written): skipped, not failed
            self.skipped.append((str(rows), program, label, why or 'built from a file not read'))
            return None
        if ours.shape != ref.shape:
            check = Check(str(rows), program, label, expect, (ours.shape, ref.shape), float('inf'), False)
        else:
            diff = float(np.max(np.abs(ours - ref))) if ours.size else 0.0
            check = Check(str(rows), program, label, expect, ours.shape, diff, diff <= tolerance)
        self.checks.append(check)
        if not self.quiet:
            verdict = ('SAME' if check.same else 'DIFFERENT') + ('' if check.ok else f'  <-- expected {expect.upper()}')
            print(f'row {check.rows} {program} {label}: shape {check.shape}, max|diff| = {check.diff:.3e} -> {verdict}')
        return check

    def fact(self, rows, program: str, label: str, holds: bool, expect: str = 'same') -> Check:
        """A statement about a paper's matrices that is not one matrix against another (a ratio, a norm, a maximum)."""
        check = Check(str(rows), program, label, expect, (), 0.0 if holds else float('inf'), bool(holds))
        self.checks.append(check)
        if not self.quiet:
            verdict = ('HOLDS' if holds else 'FAILS') + ('' if check.ok else f'  <-- expected {expect.upper()}')
            print(f'row {check.rows} {program} {label} -> {verdict}')
        return check

    def note(self, text: str) -> None:
        if not self.quiet:
            print('  ' + text)
