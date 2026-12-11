"""The end-to-end oracle: a program compiled by the dev compiler, and every claim of the report checked against the
circuit it describes and against the program's meaning, over the contexts of integration_contexts.py.
The checks below cover every claim of a report. For each circuit (a headline at a target size):

  (a) no error and no internal error; a refusal only where the case says so (`refuses`);
  (b) alpha * block == the denotation up to the report's delta and a double's rounding, and 0 on padding: the spec
      reader (qasm_sim) on the unitary file, where the circuit is small enough (SIMULATE_QUBITS, SIMULATE_WORK);
  (c) the counted file declares the report's qubits, and its T and R (qasm_count) are the report's afterPasses;
  (d) lo <= sigma_1 <= alpha at the target (certificate_check's sigma1), a "tight" verdict's constant and the ratio's
      ends around alpha / sigma_1; nothing the case forbids is claimed; the same at each target of one compilation of
      the sizes that differ in one parameter (a claim from a threshold is one claim for every size);
  (e) the layout (columns, rows, postselected columns, ancillas) agrees with the file's comments and the shapes.

check() returns a Result of what was compared and what was skipped, and raises Violation (an AssertionError) at the
first claim that fails. `python tests/integration.py --long` is the fuzz mode (integration_long.py)."""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

if __name__ == '__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / 'tools')]

import corpus_compile as C  # noqa: E402  (first: MARBLE_NATIVE, via native_override)
import marble_quantum as marble  # noqa: E402
import qasm_count  # noqa: E402
from certificate_check import ALPHA_DIGITS  # noqa: E402
from integration_certificate import Violation, check_certificate, check_forbidden  # noqa: E402
from marble_quantum._native import compiler  # noqa: E402
from marble_quantum.diagnostics import MarbleError  # noqa: E402
from marble_quantum.syntax import core_mlir  # noqa: E402
from qasm_exact import alpha_of, headline_of, settled  # noqa: E402
from qasm_sim import Program, QasmError, block  # noqa: E402

EPS = 2.0 ** -53
ROUNDING_UNITS = 8           # a gate in doubles moves an amplitude by at most this many units of eps (readback's)
SIMULATE_QUBITS = 16         # the spec reader's dense state: the whole circuit
SIMULATE_WORK = 2 ** 26      # columns * gates * 2^qubits: the reader's work, not time


@dataclass
class Result:
    compared: list[str] = field(default_factory=list)   # 'size: claim' for each claim checked
    skipped: list[str] = field(default_factory=list)    # 'size: claim: why' for each claim not checked
    refused: list[str] = field(default_factory=list)    # 'size: reason' for each allowed refusal

    def says(self, text: str) -> bool:
        return any(text in line for line in self.compared)


def const_values(prog, consts: dict | None = None) -> dict:
    """The consts' values: the given ones, else distinct fractions (a swap of two is caught)."""
    return consts or {c: C.CONST_VALUES[k] for k, c in enumerate(sorted(prog.constants))}


def compile_point(prog, targets: dict, values: dict, lower: bool = True) -> tuple[dict, dict]:
    """(report, {file name: text}) of one compilation at the targets ({parameter: [values]}, their product), circuits
    written where `lower`; a CompilerError for a refusal. A program with a convention witnessed (an obligation's state,
    or a refusal that names the convention) is compiled again with --lenient, as the corpus tests do."""
    explore = False
    while True:
        try:
            text, files, diagnostics, failed = compiler.compile(core_mlir.program(prog), targets, values, False, explore,
                                                                lower)
            if failed or not text:
                raise compiler.CompilerError(diagnostics)
        except compiler.CompilerError as err:
            if explore or 'the convention' not in str(err):
                raise
            explore = True
            continue
        report = json.loads(text)
        if explore or not any(o['state'] == 'witnessed' for o in report['obligations']['obligations']):
            return report, dict(files)
        explore = True


def head(text: str, size: int = 100) -> list[dict]:
    """The results of the frontier at n = `size`, without lowering."""
    report, _ = compile_point(marble.check_source(text), {'n': [str(size)]}, {}, lower=False)
    return report['frontier']


def the_map(text: str) -> dict:
    """The compilation's map: one of a frontier whose first result is a map at α = 1, efficient."""
    first = head(text)[0]
    assert first['realization'].startswith('map⟨'), first['realization']
    assert first['efficient'] and first['alpha']['expression'] == '1'
    return first


def width(shape: list[str]) -> int:
    return sum(C.width(int(e)) for e in shape)


def check_layout(prog, point, circuit, counted: str) -> None:
    """(e): the layout against the file's comments, declarations and the program's shapes at the target."""
    layout, file = circuit['layout'], Program(counted)
    data = [q for q in file.qubits if q.startswith('data[')]
    columns, ancillas = layout['columns'], layout['ancillas']['qubits']
    expect = {'rows': file.output == layout['rows'], 'columns': columns == data,
              'postselected': file.postselected == layout['postselectedColumns'] + ancillas,
              'column qubits are the shape': len(columns) == width(layout['columnShape']),
              'row qubits are the shape': len(layout['rows']) == width(layout['rowShape']),
              'postselected columns apart from rows': set(layout['postselectedColumns']) <= set(columns) - set(layout['rows']),
              'ancillas apart from columns': not set(ancillas) & set(columns),
              'ancillas start at 0': layout['ancillas']['start'] == layout['ancillas']['postselectedOn'] == '0',
              'shapes are the program\'s': (layout['columnShape'], layout['rowShape']) == (
                  [str(e) for e in C.extents(prog.result_type.inp, point)],
                  [str(e) for e in C.extents(prog.result_type.out, point)])}
    bad = [name for name, ok in expect.items() if not ok]
    if bad:
        raise Violation(f'layout disagrees with the file: {bad}: {layout}')


def check_counts(circuit, counted: str, unitary: str) -> None:
    """(c): the file declares the report's qubits; T and R recounted from it alone. The gates are not recounted: the
    report's count is not a function of the file's statements (a ladder's AND, uncompute and flips are counted by rules
    the file does not show), so no independent recount exists."""
    after = circuit['afterPasses']
    for name, text in (('counted', counted), ('unitary', unitary)):
        if len(Program(text).qubits) != after['qubits']:
            raise Violation(f'{name} file declares {len(Program(text).qubits)} qubits, the report {after["qubits"]}')
    if qasm_count.count(counted) != (after['t'], after['r']):
        raise Violation(f'counted file has (T, R) = {qasm_count.count(counted)}, the report {(after["t"], after["r"])}')


def denotation(prog, point, values: dict, shape) -> np.ndarray:
    """The front end's denotation placed at the register codes of a block of `shape` (0 on padding)."""
    den = marble.evaluate_with_doubles(prog, point, {c: Fraction(v) for c, v in values.items()})
    out = np.zeros(shape, dtype=complex)
    out[np.ix_(C.codes(den.rows, C.extents(prog.result_type.out, point)),
               C.codes(den.columns, C.extents(prog.result_type.inp, point)))] = den.matrix
    return out


def simulable(circuit) -> str | None:
    """Why the circuit is not simulated, else None."""
    qubits = circuit['afterPasses']['qubits']
    if qubits > SIMULATE_QUBITS:
        return f'{qubits} qubits'
    if (1 << len(circuit['layout']['columns'])) * max(1, circuit['gates']) * (1 << qubits) > SIMULATE_WORK:
        return 'past the reader\'s work'
    return None


def alpha_exact(report, circuit) -> tuple[float, float]:
    """(alpha, its relative slack) of what the circuit's file writes: the headline's, from the report's exact text,
    else (an algebraic number, which qasm_exact does not read) from its decimal, printed to ten places. A file written
    instead by another result, the headline's own not written (`writtenInstead`), writes that result's alpha, which the
    report prints as a decimal to ten places; NaN where it prints it unknown."""
    instead = circuit.get('writtenInstead')
    if instead:
        return (math.nan if instead['alpha'] == 'unknown' else float(instead['alpha'])), ALPHA_DIGITS
    try:
        return float(settled(lambda: alpha_of(report, circuit)).real), 0.0
    except QasmError:
        return float(headline_of(report, circuit)['alpha']['decimal'][circuit['target']]), ALPHA_DIGITS


def check_block(prog, point, values, report, circuit, unitary: str) -> str | None:
    """(b): alpha * block is the denotation within delta plus the simulation's rounding, and 0 on padding; None, or why
    it was not compared."""
    alpha, slack = alpha_exact(report, circuit)
    if math.isnan(alpha):
        return 'the alpha written instead is unknown'
    if not math.isfinite(alpha):
        return 'alpha past a double'
    tolerance = float(circuit['delta']['doubles']) + ROUNDING_UNITS * EPS * max(1.0, alpha) * (circuit['gates'] + 2)
    tolerance += slack * alpha
    full = alpha * block(unitary)
    err = np.abs(full - denotation(prog, point, values, full.shape))
    if not np.isfinite(err).all():
        return 'entries past a double'
    if err.max(initial=0.0) > tolerance:
        r, c = np.unravel_index(np.argmax(err), err.shape)
        raise Violation(f'alpha * block differs from the denotation by {err[r, c]:.3g} at ({r}, {c}) (tolerance '
                        f'{tolerance:.3g}, alpha {alpha}): {full[r, c]}')
    return None


def check_circuit(prog, point, values, report, files, circuit, result: Result, label: str) -> None:
    counted, unitary = files[circuit['file']], files[circuit['unitaryFile']]
    check_layout(prog, point, circuit, counted)
    check_counts(circuit, counted, unitary)
    result.compared.append(f'{label}: layout and counts of {circuit["headline"]}')
    why = simulable(circuit)
    if why:
        result.skipped.append(f'{label}: block of {circuit["headline"]}: {why}')
        return
    try:
        why = check_block(prog, point, values, report, circuit, unitary)
    except MarbleError as err:  # a program with a denotation the evaluator refuses (too large, unsupported)
        why = f'no denotation ({err.code})'
    if why:
        result.skipped.append(f'{label}: block of {circuit["headline"]}: {why}')
    else:
        result.compared.append(f'{label}: alpha * block is the denotation ({circuit["headline"]})')


def check_point(prog, point, values, refuses, forbid, result: Result) -> None:
    label = ', '.join(f'{p}={v}' for p, v in sorted(point.items())) or 'no parameters'
    try:
        report, files = compile_point(prog, {p: [str(v)] for p, v in point.items()}, values)
    except compiler.CompilerError as err:
        if C.is_compiler_fault(str(err)):
            raise Violation(f'{label}: internal error: {str(err)[:600]}') from err
        refused(label, str(err), refuses, result)
        return
    check_forbidden(report, forbid, label)
    for circuit in report['circuits']:
        if circuit['file'] is None:
            refused(label, str(circuit['refusal']), refuses, result)
        else:
            check_circuit(prog, point, values, report, files, circuit, result, label)
    check_certificate(prog, point, values, report, result, label)


def check_together(prog, sizes: list[dict], values, forbid, result: Result) -> None:
    """(d) at each target of one compilation of the sizes that differ in one parameter: a claim valid from a threshold
    (lo, tight) is a symbolic one, which a compilation at one size checks at that size only (a pin decided at N = 1 read
    reached at N = 5: lo 1 and tight for a matrix 0). A refusal was the sizes' own (each is
    compiled alone first)."""
    for param in sorted(set().union(*sizes)):
        groups: dict[tuple, list] = {}
        for point in sizes:
            groups.setdefault(tuple(sorted((p, v) for p, v in point.items() if p != param)), []).append(point[param])
        for rest, varied in groups.items():
            if len(set(varied)) < 2:
                continue
            targets = {**{p: [str(v)] for p, v in rest}, param: [str(v) for v in dict.fromkeys(varied)]}
            label = f'{param} in {targets[param]}' + ''.join(f', {p}={v}' for p, v in rest)
            try:
                report, _ = compile_point(prog, targets, values, lower=False)
            except compiler.CompilerError as err:
                if C.is_compiler_fault(str(err)):
                    raise Violation(f'{label}: internal error: {str(err)[:600]}') from err
                continue
            check_forbidden(report, forbid, label)
            for k, target in enumerate(report['targets']):
                point = {p: int(v) for p, v in target.items()}
                check_certificate(prog, point, values, report, result, f'{label}: target {point}', k)


def refused(label: str, reason: str, refuses: str | None, result: Result) -> None:
    """(a): a refusal is allowed only where the case says so (a substring of its reason, or '' for any)."""
    if C.is_compiler_fault(reason):
        raise Violation(f'{label}: internal error: {reason[:600]}')
    if refuses is None or refuses not in reason:
        raise Violation(f'{label}: unexpected refusal: {C.refusal(reason)}')
    result.refused.append(f'{label}: {C.refusal(reason)}')


def check(source: str, sizes: list[dict], consts: dict | None = None, refuses: str | None = None,
          forbid: tuple[str, ...] = ()) -> Result:
    """Every claim of the report of `source` at each size (a dict of parameter values); see the module's docstring."""
    prog = marble.check_source(source)
    values, result = const_values(prog, consts), Result()
    for point in sizes:
        check_point(prog, point, values, refuses, forbid, result)
    check_together(prog, sizes, values, forbid, result)
    return result


if __name__ == '__main__':
    import integration_long
    integration_long.main()
