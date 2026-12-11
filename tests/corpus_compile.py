"""The corpus compiled and simulated: every accepted corpus program (L01-L41,
W01-W11) at its three smallest target sizes, its circuits simulated (`compiler.simulate`), and alpha * B compared with
the front end's denotation on every stored entry and with 0 on padding. `observed()` is what the programs do now;
tests/programs/corpus/compile-expected.json is what they are expected to do; tools/corpus_verdicts.py --update
rewrites it, and test_compile_corpus.py fails on any difference.

The register convention (CompileFixture.h): a shape's value (x1, ..., xk) over the extents (m1, ..., mk) is the basis
code with the first component in the highest bits, each component w(m) = ceil(log2 m) bits (w(1) = 0); other codes
are padding. The denotation lists a matrix's rows in the order of the flat type's values (the first axis slowest), so
row r of the denotation is the value `ty.out` numbers r, and `code` maps it."""
from __future__ import annotations

import functools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

import native_override  # noqa: F401  (first, in a pool's worker too: MARBLE_NATIVE)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.compiler_errors import is_compiler_fault  # noqa: F401  (the one predicate, for C.is_compiler_fault)
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir
from marble_quantum.types import rtypes as R

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / 'tests' / 'programs' / 'corpus'
EXPECTED = CORPUS / 'compile-expected.json'
# The file's first key, prose for whoever finds the file: load_expected drops it, dump writes it.
EXPECTED_COMMENT = ('Do not delete: what each corpus program is expected to do at its sizes. Read by '
                    'tests/test_compile_corpus.py (through tests/corpus_compile.py); rewritten by '
                    'tools/corpus_verdicts.py --update, which keeps this comment.')
SIZES = 3  # the three smallest target sizes of the domain
WALK = 64  # the steps up from the domain's minima in which those sizes are looked for
TOLERANCE = 1e-9  # relative to max(1, alpha)
# The most gates a circuit may have (the report's gates at the target, Cliffords too) to be simulated: the lowering
# writes, and the simulator runs, that many gates for each of the 2^w columns. Work, not time.
MAX_GATES = 100_000
# The consts' values, by the const's place in the program's sorted names: distinct, so that a swap of two is caught.
CONST_VALUES = ('1/2', '1/3', '3/4', '2/5', '3/7', '5/8', '2/9', '4/11')


def names() -> list[str]:
    """The accepted corpus programs: L01-L41 and W01-W11 (the E programs are rejected, hop is a library)."""
    return sorted(p.stem for p in CORPUS.glob('*.mb') if p.stem[0] in 'LW')


@functools.cache
def checked(name: str):
    return marble.check_file(CORPUS / f'{name}.mb')


def width(extent: int) -> int:
    """w(m) = ceil(log2 m) bits; w(1) = 0."""
    return (extent - 1).bit_length() if extent > 1 else 0


def flatten(value) -> tuple:
    return tuple(x for part in value for x in flatten(part)) if isinstance(value, tuple) else (value,)


def extents(shape, params: dict) -> tuple[int, ...]:
    return tuple(R.count(axis, params) for axis in R.axes(shape))


def code(value, extent: tuple[int, ...]) -> int:
    """The register's basis code of a shape's value: the first component in the highest bits."""
    out = 0
    for x, m in zip(flatten(value), extent, strict=True):
        assert 0 <= x < m
        out = (out << width(m)) | x
    return out


def codes(values: list, extent: tuple[int, ...]) -> np.ndarray:
    return np.array([code(v, extent) for v in values], dtype=np.int64)


def target_points(name: str) -> list[dict]:
    return points(checked(name))


def points(prog, walk: int = WALK) -> list[dict]:
    """The three smallest target sizes: each parameter at its domain minimum, +1, +2 (all together), moved up to the
    first points the domain holds when its constraints are not of the form p >= k; a parameter whose size the program
    gives at that size, so a program of given sizes alone has the one. Looked for in at most `walk` steps up (a domain
    such as n - m >= 1 holds no point on the walk from the minima together): fewer, or none."""
    dom = prog.domain()
    given = prog.given_values()
    free = [p for p in prog.parameters if p not in given]
    if not free:
        return [given]  # one target size: the empty one, or the program's
    out, shift = [], 0
    while len(out) < SIZES and shift < walk:
        point = {**{p: dom.minima.get(p, 0) + shift for p in free}, **given}
        shift += 1
        try:
            dom.check(point)
        except MarbleError:
            continue
        out.append(point)
    return out


# The lines that declare (at the margin; a declaration's continuations are indented).
DECLARATIONS = ('def ', 'param ', 'const ', 'table ', 'type ', 'use ')


def result_span(text: str) -> tuple[int, int]:
    """The program's result as its lines [start, end): from the first line at the margin after the last declaration to
    its last line that is no comment. A result may go on at the margin (L18's `(sum ...)` and then `+ (sum ...)`)."""
    lines = text.splitlines()
    last = max((i for i, line in enumerate(lines) if line.startswith(DECLARATIONS)), default=-1)
    start = next(i for i in range(last + 1, len(lines)) if lines[i][:1].strip() and not lines[i].startswith('#'))
    end = 1 + max(i for i in range(start, len(lines)) if lines[i].strip() and not lines[i].lstrip().startswith('#'))
    return start, end


def consts(name: str) -> dict[str, str]:
    prog = checked(name)
    return {c: CONST_VALUES[k] for k, c in enumerate(sorted(prog.constants))}


def exploratory(name: str) -> bool:
    """Whether the program has an expected obligation error at some of its target sizes: compile's policy witnesses a
    convention (state "witnessed" in the report's obligations); it is then compiled with --lenient, which turns the
    obligations' errors into warnings."""
    prog = checked(name)
    for point in target_points(name):
        try:
            text, *_ = compiler.compile(core_mlir.program(prog), {p: [str(v)] for p, v in point.items()}, consts(name),
                                        False, False, False)
        except compiler.CompilerError:  # stopped for another reason than an obligation
            continue
        if any(o['state'] == 'witnessed' for o in json.loads(text)['obligations']['obligations']):
            return True
    return False


def compare(prog, point: dict, values: dict, block, alpha: float) -> str | None:
    """None if alpha * B is the denotation on every stored entry and 0 on padding, else what differs."""
    den = marble.evaluate_with_doubles(prog, point, {c: Fraction(v) for c, v in values.items()})
    rows, cols = len(den.rows), len(den.columns)
    r_codes = codes(den.rows, extents(prog.result_type.out, point))
    c_codes = codes(den.columns, extents(prog.result_type.inp, point))
    bound = TOLERANCE * max(1.0, alpha)
    full = alpha * block
    worst, pad, (r, c) = block_difference(full, den.matrix, r_codes, c_codes)
    if worst > bound:
        got = full[np.ix_(r_codes, c_codes)]
        return f'entry ({den.rows[r]}, {den.columns[c]}) of {rows} x {cols}: {got[r, c]}, not {den.matrix[r, c]}'
    if pad > bound:
        padding = np.abs(full)
        padding[np.ix_(r_codes, c_codes)] = 0.0
        r, c = np.unravel_index(np.argmax(padding), padding.shape)
        return f'padding entry ({r}, {c}) is {full[r, c]}, not 0'
    return None


def block_difference(full, want, row_codes, col_codes) -> tuple[float, float, tuple[int, int]]:
    """A block placed on the register against a matrix: (the largest difference on the stored entries, the largest
    modulus on padding, where the largest difference is as (row, column) of the matrix)."""
    bad = np.abs(full[np.ix_(row_codes, col_codes)] - want)
    padding = np.abs(full)
    padding[np.ix_(row_codes, col_codes)] = 0.0
    r, c = np.unravel_index(int(np.argmax(bad)), bad.shape) if bad.size else (0, 0)
    return float(bad.max(initial=0.0)), float(padding.max(initial=0.0)), (int(r), int(c))


def refusal(message: str) -> str:
    """A refusal's reason as a short stable word: the first line, the file and line of a diagnostic dropped."""
    lines = [line for line in message.splitlines() if ': error: ' in line] or message.strip().splitlines() or ['refused']
    return lines[0].split(': error: ')[-1].split(': warning: ')[-1][:160]


def verdict(report: dict) -> dict:
    """The headline's verdicts: efficient or not, the pieces built by a fallback with the fallback's name, and α polylog
    (yes, no or undecided, a no's cause)."""
    head = report['frontier'][0]
    alpha = head['alphaPolylog']
    return {'efficient': head['efficient'], 'blockers': sorted([b['piece'], b['fallback']] for b in head['blockers']),
            'alphaPolylog': alpha['verdict'] + (f" ({alpha['cause']})" if alpha['cause'] else '')}


def gates(report: dict) -> int | None:
    """The headline's gates at the (one) target size, Cliffords too, from the report's costs; None if it gives none."""
    head = report['frontier'][0]
    try:
        return int(head['gates']['at'][0])  # every gate, Cliffords too: what the simulation's work follows
    except (IndexError, ValueError):
        return None


def case(name: str, point: dict, values: dict, explore: bool) -> tuple[dict, str]:
    """(the record of one target size, the detail of a mismatch or a refusal). The record: the verdict, the blockers
    and the simulation's status ("ok", "unsimulable: ...", "no denotation: ...", "mismatch", "simulator: ...")."""
    prog = checked(name)
    targets = {p: [str(v)] for p, v in point.items()}
    program = core_mlir.program(prog)
    try:
        costed_text, _, diagnostics, _ = compiler.compile(program, targets, values, False, explore, False)
    except compiler.CompilerError as err:
        return {'efficient': None, 'blockers': [], 'status': 'refused: ' + refusal(str(err))}, str(err)
    from selection_coverage import selection_report
    costed = selection_report(costed_text)
    if not costed['frontier']:  # a refusal before any realization
        return {'efficient': None, 'blockers': [], 'status': 'refused: ' + refusal(diagnostics)}, diagnostics
    cost = gates(costed)
    if cost is not None and cost > MAX_GATES:
        return verdict(costed) | {'status': 'unsimulable: more gates than the bound'}, f'{cost} gates'
    try:
        text, blocks, diagnostics, _ = compiler.simulate(program, targets, values, False, explore)
    except compiler.CompilerError as err:
        return {'efficient': None, 'blockers': [], 'status': 'refused: ' + refusal(str(err))}, str(err)
    report = selection_report(text)
    head = report['frontier'][0]
    record = verdict(report)
    rows, cols, entries, error, _ = blocks[0]
    if error:
        record['status'] = ('unsimulable: more than 64 qubits' if error.startswith('more than 64 qubits')
                            else 'unsimulable: a block past the simulator' if error.startswith('a block of 2^')
                            else 'unsimulable: no circuit written' if error == 'no circuit was written'
                            else 'simulator: ' + refusal(error))
        return record, error
    alpha = float(head['alpha']['decimal'][0])
    try:
        detail = compare(prog, point, values, np.array(entries, dtype=complex).reshape(rows, cols), alpha)
    except MarbleError as err:
        record['status'] = f'no denotation: {err.code}'
        return record, err.message
    record['status'] = 'ok' if detail is None else 'mismatch'
    return record, detail or ''


def observed_program(name: str) -> tuple[dict, list[str]]:
    """(what the program does now, the details of what is not ok)."""
    explore = exploratory(name)
    values = consts(name)
    sizes, details = [], []
    for point in target_points(name):
        record, detail = case(name, point, values, explore)
        sizes.append({'targets': {p: str(v) for p, v in sorted(point.items())}, **record})
        if record['status'] != 'ok':
            details.append(f'{name} at {point}: {record["status"]}: {detail}')
    # The verdict is each size's own: the cut domain simplifies the pieces at a small size (a Range of 1 is no axis).
    return {'exploratory': explore, 'consts': values, 'sizes': sizes}, details


def load_expected() -> dict:
    expected = json.loads(EXPECTED.read_text())
    expected.pop('comment', None)
    return expected


def dump(expected: dict) -> str:
    return json.dumps({'comment': EXPECTED_COMMENT, **expected}, indent=1, sort_keys=True, ensure_ascii=False) + '\n'
