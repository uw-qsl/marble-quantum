"""Every result of a program checked at its smallest sizes, not only the headlines: for EVERY member of the frontier,

  alpha    at least sigma1, the largest singular value of the program's matrix;
  lo       the reported lower bound, where it gives one, at most sigma1;
  circuit  every circuit written, on every column, alpha times the matrix on the stored entries and 0 on padding
           (tests/corpus_compile.py's register convention), within the allowance below;
  headline a headline's circuit written, unless the lowering budget or an inapplicable route stops it;
  numbers  every alpha and lo a decimal or `unknown`, nothing else;

and a compile that stops with an internal error, or a circuit the simulator stops on for a reason other than its own
limits. Each wrong result is a Finding (kind, the member's realization, what differs).

Nothing passes unseen: every size and every member ends either checked or Unchecked, with why (a front end that
refuses the program, a size past the denotation's 2^8 rows, a compile refused or declined, a member whose alpha is
unknown, a circuit refused by the lowering budget or past the simulator, a comparison that could not tell a missing
entry from rounding). A size past the denotation is compiled all the same, lowering off, for what needs no matrix (an
internal error, a malformed number). tests/test_frontier_soundness.py lists both against their ledgers.

The matrix is the front end's denotation, unless the program gives the matrix derived by hand in a `# @matrix` line
(`# @matrix 1 0; 0 1`: rows split by `;`, entries fractions, in the order of the result type's values; a program of
one size). Then everything above is checked against the matrix derived by hand, and a denotation that differs from it
is a finding too: the front end gave the compiler another program, or the reference is wrong (the denotation is
computed in doubles and machine integers), a fault of the reference and not of the compiler.

The allowance of a circuit's entry: the report's delta, the rounding of a double through each gate (ROUNDING_UNITS
units of EPS times alpha, per gate, as tests/integration.py allows), alpha's own rounding where only its decimal is
read, and the amplitude the simulator drops (SIMULATOR_ZERO, compiler/lib/Circuit/Simulate.cpp's kZero) times alpha.
Where that allowance reaches half the smallest nonzero entry of the matrix, the comparison could not see that entry
lost: the circuit is still compared, and recorded unchecked too (ill-conditioned), so that what it cannot see shows.

The sizes of a program: those its `# @sizes` lines name (`# @sizes n=3 m=1; n=4 m=1`), else its three smallest
(corpus_compile.points, walked at most corpus_compile.WALK steps up from the domain's minima); its consts those its
`# @consts` line names, else corpus_compile's distinct fractions."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import mpmath
import numpy as np

import corpus_compile as C  # first: MARBLE_NATIVE, via native_override
import marble_quantum as marble
import qasm_count
from marble_quantum._native import compiler
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core_mlir
from qasm_exact import settled, value
from qasm_sim import QasmError

ROOT = Path(__file__).resolve().parent.parent
# The corpora: every program the repository writes. tests/route_cases holds programs chosen from a campaign of 1,400
# for the routes they reached and the kinds of value they wrote (the choice was made once and is not re-checked here),
# tests/fault_cases the programs of the faults found by reading, tests/int64_limits the programs at the limits of a
# 64-bit integer (run large by tools/int64_limits.py; their smallest sizes here).
CORPORA = ('tests/programs', 'tests/integration_cases', 'tests/route_cases', 'tests/fault_cases', 'tests/int64_limits',
           'eval/programs', 'tutorials')
RELATIVE = 1e-8         # alpha and lo against sigma1: their decimals carry ten significant digits
ALPHA_DIGITS = 1e-9     # the relative rounding of alpha's decimal, where its exact text is not read
EPS = 2.0 ** -53
ROUNDING_UNITS = 8      # a gate in doubles moves an amplitude by at most this many units of EPS
SIMULATOR_ZERO = 1e-15  # the simulator drops an amplitude below it (compiler/lib/Circuit/Simulate.cpp, kZero)
# The refusals that stop a headline's circuit for a reason other than a fault: the lowering's budget (a circuit too
# large to write), and a route that has no values at the size (the stars' network below its least L).
FIXED_LOADER_WIDTH = '[out of a resource: stored values register width:'
STOPPED_BY_DESIGN = ('the lowering budget', 'no values at')
# The simulator's own limits: a register past its 64-bit rows, a state past a support budget. Any other stop of the
# simulator (an AND whose target is not |0>, a temporary not |0> when freed) is a wrong circuit.
SIMULATOR_LIMITS = ('a data register past 64 qubits', 'the state holds more than')
DECIMAL = re.compile(r'-?\d+(?:\.\d+)?(?:e[+-]?\d+)?')

ALPHA_BELOW = 'alpha below sigma1'
LOWER_ABOVE = 'lower bound above sigma1'
CIRCUIT_DIFFERS = 'circuit differs'
NOT_WRITTEN = 'headline circuit not written'
MEMBER_NOT_WRITTEN = 'frontier circuit not written'
COUNTS_DIFFER = 'circuit counts differ'
SIMULATION_STOPPED = 'simulation stopped'
MALFORMED = 'malformed number'
INTERNAL_ERROR = 'internal error'
DENOTATION_DIFFERS = 'denotation differs from the matrix derived by hand'
KINDS = (ALPHA_BELOW, LOWER_ABOVE, CIRCUIT_DIFFERS, NOT_WRITTEN, SIMULATION_STOPPED, MALFORMED, INTERNAL_ERROR,
         DENOTATION_DIFFERS, MEMBER_NOT_WRITTEN, COUNTS_DIFFER)
# The kinds that belong to no member of the frontier: their Finding names no realization, and says what differs.
OF_NO_MEMBER = (INTERNAL_ERROR, DENOTATION_DIFFERS)

# What a whole program or size is, where it is not compiled and checked (Unchecked.what).
PROGRAM, SIZE = 'program', 'size'


@dataclass(frozen=True)
class Finding:
    """One wrong result: its kind (KINDS), the member's realization ('' for a kind of OF_NO_MEMBER) and what
    differs."""
    kind: str
    member: str
    detail: str

    def about(self) -> str:
        """What the ledger names it by: the member's realization, or for a kind of no member its message's first
        clause (`a lower bound on σ₁ above α at n = 2`), without the numbers after it."""
        return first_clause(self.detail) if self.kind in OF_NO_MEMBER else self.member


@dataclass(frozen=True)
class Unchecked:
    """A result not checked, and why: `what` is PROGRAM, SIZE or a member's realization; `why` a short stable text
    (`no denotation: too-large`, `alpha unknown; circuit refused: the lowering budget`)."""
    what: str
    why: str


@dataclass
class Observed:
    """A program at one size: its status (compiled, no denotation, another shape, refused, declined, internal error),
    its findings, what was left unchecked, and the members and circuits compared."""
    point: dict
    status: str
    findings: list[Finding] = field(default_factory=list)
    unchecked: list[Unchecked] = field(default_factory=list)
    members: int = 0
    compared: int = 0
    message: str = ''
    report: dict = field(default_factory=dict)
    counted: int = 0


def first_clause(text: str) -> str:
    """A message's first clause, as a ledger names it: its first line, without `internal error: ` and without what
    follows the first `: ` or `; ` (the numbers of the case)."""
    line = (text.strip().splitlines() or [''])[0]
    line = line.split(': error: ')[-1].removeprefix('internal error: ')
    return re.split(r': |; ', line, maxsplit=1)[0][:160]


def corpus_programs() -> list[Path]:
    """Every .mb of the corpora, sorted."""
    return sorted(p for top in CORPORA for p in (ROOT / top).rglob('*.mb'))


def sizes_text(point: dict) -> str:
    """A size as the ledgers write it: `L=2`, `Lx=1 Ly=1`, `-` for a program without parameters."""
    return ' '.join(f'{p}={v}' for p, v in sorted(point.items())) or '-'


def headers(text: str) -> tuple[list[dict], dict]:
    """The sizes of the `# @sizes` lines and the consts of the `# @consts` lines."""
    points, consts = [], {}
    for line in text.splitlines():
        if line.startswith('# @sizes'):
            for part in line[len('# @sizes'):].split(';'):
                pairs = [p.split('=', 1) for p in part.split() if '=' in p]
                if pairs and all(v.lstrip('-').isdigit() for _, v in pairs):
                    points.append({k: int(v) for k, v in pairs})
        elif line.startswith('# @consts'):
            consts.update(p.split('=', 1) for p in line[len('# @consts'):].split() if '=' in p)
    return points, consts


def hand_matrix(text: str) -> np.ndarray | None:
    """The matrix derived by hand that a `# @matrix` line gives, else None."""
    for line in text.splitlines():
        if line.startswith('# @matrix'):
            rows = line[len('# @matrix'):].split(';')
            return np.array([[complex(Fraction(x)) for x in row.split()] for row in rows], dtype=complex)
    return None


def program_sizes(prog, text: str) -> tuple[list[dict], dict]:
    """(the sizes, the consts' values) a program is checked at."""
    points, consts = headers(text)
    for k, c in enumerate(sorted(prog.constants)):
        consts.setdefault(c, C.CONST_VALUES[k % len(C.CONST_VALUES)])
    return points or C.points(prog), consts


DECLARATIONS = ('param', 'use', 'def', 'table', 'type', 'const', 'library', 'import')
COMPREHENSION_TYPE = re.compile(r'\|\s*\w+\s*,\s*\w+\s*:\s*((?:Range|Qubits)\s+[^|\]]+?)\s*\|\]')


def as_one_summand(text: str, scaled: bool = False) -> str | None:
    """The program `text` as ONE SUMMAND of a sum: its expression (what follows its declarations) in parentheses, plus
    a second term on the same register. A sum puts its parts under opposite controls, so each leaf of the program then
    runs with its outer control off too, where it must be the identity on everything it touches, its ancillas
    included. The second term: on a pauli register Z(0), or (`scaled`) 3 X(0), of another alpha, so that the outer
    state preparation is not uniform; else, on the type of the program's first comprehension (a product of types
    too), the identity, or (`scaled`) 3 times it. None where neither register is found."""
    lines = text.splitlines()
    start = next((k for k, line in enumerate(lines) if line.strip() and not line.lstrip().startswith('#')
                  and line.split()[0] not in DECLARATIONS), None)
    if start is None:
        return None
    expression = '\n'.join(lines[start:])
    if 'use pauli(' in text:
        other = '3 * X(0)' if scaled else 'Z(0)'
    else:
        found = COMPREHENSION_TYPE.search(expression)
        if found is None:
            return None
        kind = found.group(1)
        other = f'3 * [| [i == j] | i, j : {kind} |]' if scaled else f'[| [i == j] | i, j : {kind} |]'
    return '\n'.join(lines[:start]) + f'\n({expression})\n+ {other}\n'


def member_place(mark: str, frontier: list[dict]) -> int | None:
    """The frontier index a circuit's mark names: `frontier k`, else the member whose headline it is."""
    if mark.startswith('frontier '):
        return int(mark.split()[1])
    return next((k for k, f in enumerate(frontier) if f.get('headline') == mark), None)


def decimal(text) -> float | None | str:
    """A report's decimal as a float (inf past a double), None for "unknown", MALFORMED for anything else."""
    if text == 'unknown':
        return None
    if isinstance(text, str) and DECIMAL.fullmatch(text):
        return float(text)
    return MALFORMED


def alpha_for_circuit(member: dict, k: int) -> tuple[float, float]:
    """(alpha at the k-th size, its relative slack): from its exact text, else from its decimal (ALPHA_DIGITS)."""
    try:
        return float(settled(lambda: mpmath.re(value(member['alpha']['at'][k]))).real), 0.0
    except (QasmError, ValueError, KeyError, ZeroDivisionError):
        return float(member['alpha']['decimal'][k]), ALPHA_DIGITS


def least_entry(matrix) -> float:
    """The smallest modulus of a nonzero entry; inf for the zero matrix."""
    sizes = np.abs(matrix)
    nonzero = sizes[sizes > 0]
    return float(nonzero.min()) if nonzero.size else math.inf


def file_counts(text: str) -> dict:
    """The T, R, gates and qubits of an emitted circuit file, counted from its text alone (tests/qasm_count.py)."""
    t, r, _ = qasm_count.counts(text)
    gates, qubits, _ = qasm_count.layout_counts(text)
    return {'t': t, 'r': r, 'gates': gates, 'qubits': qubits}


def emitted_files(core: str, targets: dict, consts: dict, budget) -> dict:
    """Each emitted file, by its name: the same compile as the simulation's, written out. Every circuit's files have
    names of their own (its report entry names them), so a circuit's file is found by the name its entry gives."""
    _, files, _, _ = compiler.compile(core, targets, consts, budget=budget, frontier='⟨')
    texts = dict(files)
    assert len(texts) == len(files), 'two emitted files have one name'
    return texts


def count_differences(member: dict, k: int, circuit: dict, claim: str, counted: str | None = None) -> list[str]:
    """Where the circuit's counts disagree with the member's claim at this size; a written claim, and the written
    counts beside it, against the count of the emitted file `counted`, so that two equal wrong numbers do not pass."""
    lemma = {q: int(member[q]['at'][k]) for q in ('t', 'r', 'qubits', 'gates')}
    if claim == 'written':
        if counted is None:
            return ['no emitted file to count the written circuit from']
        found = file_counts(counted)
        return ([f'{q}: {circuit["afterPasses"][q]} written, {found[q]} in the file'
                 for q in lemma if circuit['afterPasses'][q] != found[q]] +
                [f'{q}: {lemma[q]} reported, {found[q]} in the file' for q in lemma if lemma[q] != found[q]])
    built = {q: circuit[q] for q in lemma}
    if claim == 'exact':
        return [f'{q}: {built[q]} built, {lemma[q]} marked exact' for q in lemma if built[q] != lemma[q]]
    out = [f'{q}: {built[q]} built, at most {lemma[q]} claimed' for q in ('qubits', 'gates') if built[q] > lemma[q]]
    if built['t'] + built['r'] > lemma['t'] + lemma['r']:
        out.append(f'T + R: {built["t"] + built["r"]} built, at most {lemma["t"] + lemma["r"]} claimed')
    return out


def written_count_differences(member: dict, k: int, circuit: dict, priced: dict, counted: str | None) -> list[str]:
    """Check both written counts against the emitted file, and the as-built selection claim."""
    claim = priced['countsAre'][k]
    if claim not in ('exact', 'upper bounds'):
        return [f'as-built count claim: {claim}']
    return count_differences(member, k, circuit, 'written', counted) + count_differences(priced, k, circuit, claim)


def check_at(prog, point: dict, consts: dict, hand: np.ndarray | None = None, *,
             budget=None, check_counts: bool = False) -> Observed:
    """Every member of the frontier at one size, its circuits simulated on every column: against `hand`, the matrix
    derived by hand, if given, else against the denotation."""
    try:
        den = marble.evaluate_with_doubles(prog, point, {c: Fraction(v) for c, v in consts.items()})
    except MarbleError as err:
        return without_matrix(prog, point, consts, Unchecked(SIZE, f'no denotation: {err.code}'), err.message[:200])
    want = np.asarray(den.matrix, dtype=complex)
    found = []  # the denotation's finding, whatever the compile does
    if hand is not None:
        detail = denotation_difference(want, hand)
        if detail:
            found.append(Finding(DENOTATION_DIFFERS, '', detail))
        if hand.shape != want.shape:
            return Observed(point, 'another shape', found, [Unchecked(SIZE, 'the matrix derived by hand has another '
                                                                             'shape')])
        want = hand
    if not np.isfinite(want).all():
        return Observed(point, 'no denotation', found, [Unchecked(SIZE, 'the matrix has an entry past a double')])
    sigma1 = float(np.linalg.svd(want, compute_uv=False)[0]) if want.size else 0.0
    # sigma1's own rounding: the largest singular value in doubles is within a few units of EPS per dimension
    sigma1_slack = EPS * 16 * max(want.shape + (1,)) * max(1.0, float(np.abs(want).max(initial=0.0)))
    out_extents = C.extents(prog.result_type.out, point)
    in_extents = C.extents(prog.result_type.inp, point)
    row_codes, col_codes = C.codes(den.rows, out_extents), C.codes(den.columns, in_extents)
    in_width = sum(C.width(m) for m in in_extents)
    out_width = sum(C.width(m) for m in out_extents)
    targets = {p: [str(v)] for p, v in point.items()}
    core = core_mlir.program(prog)
    try:
        text, runs, diagnostics = compiler.simulate_columns(core, targets, consts,
                                                            list(range(2 ** in_width)), budget=budget, frontier='⟨')
    except compiler.CompilerError as err:
        message = str(err)
        if C.is_compiler_fault(message):
            return Observed(point, 'internal error', found + [Finding(INTERNAL_ERROR, '', C.refusal(message))],
                            message=message)
        return Observed(point, 'refused', found, [Unchecked(SIZE, f'refused: {first_clause(C.refusal(message))}')],
                        message=C.refusal(message))
    report = json.loads(text)
    frontier = report.get('frontier') or []
    if check_counts and C.is_compiler_fault(diagnostics or ''):
        return Observed(point, 'internal error', found + [Finding(INTERNAL_ERROR, '', C.refusal(diagnostics))],
                        message=diagnostics, report=report)
    if not frontier:
        why = first_clause(C.refusal(diagnostics or 'no frontier'))
        return Observed(point, 'declined', found, [Unchecked(SIZE, f'declined: {why}')],
                        message=C.refusal(diagnostics or 'no frontier'), report=report)
    observed = Observed(point, 'compiled', found, members=len(frontier), report=report)
    circuits = report.get('circuits') or []
    if len(runs) != max(len(circuits), len(report.get('targets') or [None])):
        observed.findings.append(Finding(INTERNAL_ERROR, '', f'the simulator ran {len(runs)} circuits of '
                                                             f'{len(circuits)}: its runs and the report disagree'))
    why_unchecked: dict[int, list[str]] = {k: [] for k in range(len(frontier))}
    compared, disposed = set(), set()  # the members whose circuit was compared; those of a finding or a reason
    alphas = []
    for k, f in enumerate(frontier):
        realization = f.get('realization', '')
        alpha = decimal(f['alpha']['decimal'][0])
        lo = decimal(((f.get('lo') or {}).get('decimal') or ['unknown'])[0])
        for name, number in (('alpha', alpha), ('lo', lo)):
            if number == MALFORMED:
                observed.findings.append(Finding(MALFORMED, realization, f'{name} {f[name]["decimal"][0]!r}'))
        alpha = None if alpha == MALFORMED else alpha
        lo = None if lo == MALFORMED else lo
        alphas.append(alpha)
        if alpha is None:
            why_unchecked[k].append('alpha unknown')
        elif alpha < sigma1 * (1 - RELATIVE) - sigma1_slack:
            observed.findings.append(Finding(ALPHA_BELOW, realization, f'alpha {alpha:.9g}, sigma1 {sigma1:.9g}'))
        if lo is not None and lo > sigma1 * (1 + RELATIVE) + sigma1_slack:
            observed.findings.append(Finding(LOWER_ABOVE, realization, f'lo {lo:.9g}, sigma1 {sigma1:.9g}'))
    smallest = least_entry(want)
    priced_frontier = written_files = None
    for entry, run in zip(circuits, runs):
        place = member_place(entry['headline'], frontier)
        if place is None or not 0 <= place < len(frontier):
            observed.findings.append(Finding(INTERNAL_ERROR, '', f'a circuit marked {entry["headline"]!r} names no '
                                                                 f'member of the frontier'))
            continue
        disposed.add(place)
        realization = frontier[place].get('realization', '')
        if entry.get('refusal'):
            refusal = str(entry['refusal'])
            is_frontier = entry['headline'].startswith('frontier ')
            limit = (refusal.startswith('no circuit at ') and
                     any(name in refusal for name in ('circuit_gates', 'compilation_steps')))
            if (is_frontier and not check_counts) or refusal.startswith(STOPPED_BY_DESIGN) or limit or FIXED_LOADER_WIDTH in refusal:
                category = 'the lowering budget' if limit else first_clause(refusal)
                why_unchecked[place].append(f'circuit refused: {category}')
            else:
                kind = MEMBER_NOT_WRITTEN if is_frontier else NOT_WRITTEN
                observed.findings.append(Finding(kind, realization, refusal[:200]))
            continue
        instead = entry.get('writtenInstead')
        if instead:
            # lowering refused the headline's own result and the next on its ladder was written: the headline's
            # refusal is judged as one, and the circuit written is checked with its own alpha
            passed = entry.get('notWritten') or [{}]
            reason = str(passed[0].get('reason', ''))
            limit = any(name in reason for name in ('circuit_gates', 'compilation_steps'))
            if entry['headline'].startswith('frontier ') or reason.startswith(STOPPED_BY_DESIGN) or limit or FIXED_LOADER_WIDTH in reason:
                why_unchecked[place].append(f'circuit refused: {"the lowering budget" if limit else first_clause(reason)}')
            else:
                observed.findings.append(Finding(NOT_WRITTEN, realization, reason[:200]))
            realization = str(instead['realization'])
            if instead.get('alpha') in (None, 'unknown'):
                why_unchecked[place].append('the circuit written instead has no alpha to scale by')
                continue
        else:
            if check_counts:  # the member's own circuit: its counts against its claim
                member, size = frontier[place], entry['target']
                claim = member['countsAre'][size]
                if claim in ('exact', 'upper bounds', 'written'):
                    observed.counted += 1
                    if claim == 'written':
                        if priced_frontier is None:
                            priced, _, _, _ = compiler.compile(core, targets, consts, lower=False, budget=budget)
                            priced_frontier = json.loads(priced)['frontier']
                            written_files = emitted_files(core, targets, consts, budget)
                        priced_member = priced_frontier[place] if place < len(priced_frontier) else None
                        if priced_member is None or priced_member['realization'] != realization:
                            differences = ['no corresponding as-built price']
                        else:
                            counted = written_files.get(entry.get('file'))
                            differences = written_count_differences(member, size, entry, priced_member, counted)
                    else:
                        differences = count_differences(member, size, entry, claim)
                    if differences:
                        observed.findings.append(Finding(COUNTS_DIFFER, realization, ', '.join(differences)))
                else:
                    why_unchecked[place].append(f'circuit count claim: {claim}')
            if alphas[place] is None:
                continue  # its alpha unknown: recorded above, and nothing to scale the block by
        if run[3]:
            error = re.sub(r'^column \d+: ', '', str(run[3]))
            if error.startswith(SIMULATOR_LIMITS):
                why_unchecked[place].append(f'past the simulator: {first_clause(error)}')
            else:
                observed.findings.append(Finding(SIMULATION_STOPPED, realization, error[:200]))
            continue
        alpha, slack = (float(instead['alpha']), ALPHA_DIGITS) if instead else alpha_for_circuit(frontier[place], 0)
        if not math.isfinite(alpha):
            why_unchecked[place].append('alpha past a double')
            continue
        allowance = float(((entry.get('delta') or {}).get('doubles')) or 0.0) + slack * alpha + \
            alpha * (ROUNDING_UNITS * EPS * (int(entry.get('gates') or 0) + 2) + SIMULATOR_ZERO)
        compared.add(place)
        detail = circuit_difference(run[2], alpha, want, row_codes, col_codes, out_width, in_width, allowance)
        if detail:
            observed.findings.append(Finding(CIRCUIT_DIFFERS, realization, detail))
        if allowance >= smallest / 2:  # compared, but an entry this small could be lost unseen
            why_unchecked[place].append('ill-conditioned: an entry within twice the allowance')
    for k, f in enumerate(frontier):
        if k not in disposed and (check_counts or not why_unchecked[k]):
            realization = f.get('realization', '')
            if check_counts:
                kind = NOT_WRITTEN if f.get('headline') else MEMBER_NOT_WRITTEN
                observed.findings.append(Finding(kind, realization, 'no circuit or refusal reported'))
                continue
            why_unchecked[k].append('no circuit: its realization holds no ⟨, the circuits asked for' if '⟨' not in
                                    realization else 'no circuit written')
        if why_unchecked[k]:
            observed.unchecked.append(Unchecked(f.get('realization', ''), '; '.join(dict.fromkeys(why_unchecked[k]))))
    observed.compared = len(compared)
    return observed


def without_matrix(prog, point: dict, consts: dict, why: Unchecked, message: str) -> Observed:
    """A size whose matrix is not written out: compiled all the same, lowering off, for what needs no matrix (no
    internal error, every alpha and lo a decimal or unknown); the rest unchecked, with why."""
    observed = Observed(point, 'no denotation', unchecked=[why], message=message)
    try:
        text, _, _, _ = compiler.compile(core_mlir.program(prog), {p: [str(v)] for p, v in point.items()}, consts,
                                         False, False, False)
    except compiler.CompilerError as err:
        if C.is_compiler_fault(str(err)):
            observed.findings.append(Finding(INTERNAL_ERROR, '', C.refusal(str(err))))
        return observed
    observed.report = json.loads(text)
    for f in observed.report.get('frontier') or []:
        for name in ('alpha', 'lo'):
            number = ((f.get(name) or {}).get('decimal') or ['unknown'])[0]
            if decimal(number) == MALFORMED:
                observed.findings.append(Finding(MALFORMED, f.get('realization', ''), f'{name} {number!r}'))
    return observed


def circuit_difference(columns, alpha: float, want, row_codes, col_codes, out_width: int, in_width: int,
                       allowance: float) -> str:
    """'' if alpha times the simulated block is the matrix on the stored entries and 0 on padding, within
    `allowance`, else what differs. `columns` holds each input column's nonzero (row, amplitude) pairs."""
    full = np.zeros((2 ** out_width, 2 ** in_width), dtype=complex)
    leak = 0.0
    for col, nonzeros in enumerate(columns):
        for row, amplitude in nonzeros:
            if row < 2 ** out_width:
                full[row, col] = alpha * amplitude
            else:
                leak = max(leak, abs(alpha * amplitude))
    worst, pad, (r, c) = C.block_difference(full, want, row_codes, col_codes)
    pad = max(pad, leak)
    if worst <= allowance and pad <= allowance:
        return ''
    got = full[np.ix_(row_codes, col_codes)]
    return f'differs by {worst:.3g} (padding {pad:.2g}) at ({r}, {c}): circuit {got[r, c]:.6g}, program ' \
           f'{want[r, c]:.6g}'


def denotation_difference(denotation, hand) -> str:
    """'' if the front end's denotation is the matrix derived by hand (within RELATIVE of its largest entry), else
    what differs."""
    if denotation.shape != hand.shape:
        (rows, cols), (hand_rows, hand_cols) = denotation.shape, hand.shape
        return f'the front end is {rows} x {cols}, by hand {hand_rows} x {hand_cols}'
    bad = np.abs(denotation - hand)
    worst = float(bad.max(initial=0.0))
    if worst <= RELATIVE * max(1.0, float(np.abs(hand).max(initial=0.0))):
        return ''
    r, c = np.unravel_index(int(np.argmax(bad)), bad.shape)
    return f'differs at ({int(r)}, {int(c)}): the front end {denotation[r, c]:.6g}, by hand {hand[r, c]:.6g}'


def check_program(path: Path, only: list[dict] | None = None, *,
                  check_counts: bool = False) -> tuple[Unchecked | None, list[Observed]]:
    """(the program left unchecked as a whole, and why, else None; each size observed): at `only` if given, else at
    the program's sizes."""
    text = path.read_text()
    try:
        prog = marble.check_file(path)
        core_mlir.program(prog)
    except MarbleError as err:  # a library, or a program the front end refuses on purpose
        return Unchecked(PROGRAM, f'the front end refuses it: {err.code}'), []
    points, consts = program_sizes(prog, text)
    if not points and only is None:
        return Unchecked(PROGRAM, f'no size within {C.WALK} steps of the domain\'s minima'), []
    hand = hand_matrix(text)
    if hand is not None and len(points) != 1:
        raise ValueError(f'{path}: a matrix derived by hand is of one size, and this program is checked at {points}')
    return None, [check_at(prog, point, consts, hand, check_counts=check_counts)
                  for point in (only if only is not None else points)]
