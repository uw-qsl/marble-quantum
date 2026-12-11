"""The compile trace (`marble compile --trace`): the program at each stage, from its text to OpenQASM 3, with what the
compiler did at each in plain words (marble_quantum/trace.py's glossary). The stages: the program as written, expanded,
type checked, the typed core the compiler reads (the marble dialect), its obligations, its normal form, exploration's
alternative forms, selection's frontier, certification and the headlines, the circuits at each target size, and the
OpenQASM 3 of one of them. Stages 1 to 9 are symbolic in the parameters; 10 and 11 are per target size."""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from decimal import ROUND_CEILING, Context

from marble_quantum import trace
from marble_quantum.diagnostics import number_in_message, shorten_long_numbers
from marble_quantum.report_certificate import certificate_at, family_tight_claims

# The lines of an OpenQASM 3 file before its gates: the version, the include, the layout comments and the
# declarations.
_DECLARATIONS = ('OPENQASM', 'include', '//', 'qubit', 'bit')


@dataclass(frozen=True)
class Stages:
    """What the front end and the compiler made of one program, each as its command prints it."""
    name: str      # the program's file name
    written: str   # its text
    expanded: str  # marble parse
    typed: str     # marble check: its type and domain
    core: str      # marble core: the typed core the compiler reads
    cut: str       # the domain cut to the least target sizes ("N ≥ 8"); "" without parameters
    normal: str    # marble reduce on the cut domain, or the compiler's error
    report: dict   # the compile report
    qasm: tuple[str, str] | None  # the circuit shown: its file's name and text; None where none was written
    given: str = ''  # the sizes the program gives through definitions' arguments ("N = 8 by `Add(8)` at f:9:1")


def _block(text: str) -> list[str]:
    """`text` indented under its stage's title."""
    return ['    ' + line if line else '' for line in text.rstrip('\n').split('\n')]


def _sizes(report: dict) -> list[str]:
    return [', '.join(f'{k} = {number_in_message(int(v))}' for k, v in target.items()) or 'its one size'
            for target in report.get('targets') or [{}]]


def _obligations(report: dict) -> list[str]:
    found = (report.get('obligations') or {}).get('obligations') or []
    return [f'- {o["site"]}: {o["obligation"]} ({o["state"]}; by convention {o["convention"]})' for o in found] or \
        ['- none: no division, lookup or other partial operation to check.']


def _unfinished_attempts(attempts: list[dict], stage: str) -> list[str]:
    if not attempts:
        return []
    return ['', f'Unfinished {stage} attempts',
            *(f'- {entry["attempt"]}: {entry["reason"]}. {entry["advice"]}' for entry in attempts)]


def _exploration(report: dict) -> list[str]:
    traced = report.get('trace') or {}
    out = trace.exploration_rule_lines(traced)
    notices = []
    if stopped := report.get('explorationStopped'):
        from marble_quantum._native.math import budget_advice

        limit = stopped['limit']
        added = sum(traced.get('explorationRules', {}).values())
        advice = budget_advice(limit, added, None)
        notices += ['', f'Exploration stopped at the {limit} limit. {advice}']
    notices.extend(_unfinished_attempts(report.get('explorationNotFinished', []), 'exploration'))
    return out + notices


# What a member's counts at a size are of its circuit (the report's countsAre), as the trace says it after them.
_COUNTS_ARE = {'written': ': counted from the written circuit',
               'exact': ': the circuit\'s counts as built',
               'upper bounds': ': priced upper bounds (the circuit as built has at most this T + R and these qubits)',
               'unknown': ''}


def _frontier(report: dict) -> list[str]:
    sizes = _sizes(report)
    model = report.get('costModel')
    out = []
    for r in report.get('frontier') or []:
        mark = f'   [{trace.headline_name(report, r["headline"])}]' if r.get('headline') else ''
        out.append(f'- {r["realization"]}{mark}')
        out.append(f'    α = {shorten_long_numbers(r["alpha"]["expression"])}')
        if any(report.get('targets') or []):  # at one fixed size every circuit is efficient
            out += ['    certified efficient: its gates polylog in the parameters'] if r.get('efficient') else \
                [f'    not efficient: {b["piece"]} by a fallback, the {b["fallback"]}, with T + R at most '
                 f'{shorten_long_numbers(b["tPlusRUpperBound"])}'
                 for b in r.get('blockers') or []] or ['    not certified efficient']
        for k, size in enumerate(sizes):
            exclusions = r.get('excludedAtSize')
            if exclusions and exclusions[k]:
                out.append(f'    at {size}: does not apply at this size: {exclusions[k]}')
                continue
            cost = f', cost = {trace.value_at(r["model"]["cost"], k)}' if model and r.get('model') else ''
            out.append(f'    at {size}: α = {trace.value_at(r["alpha"], k)}, T = {trace.value_at(r["t"], k)}, '
                       f'R = {trace.value_at(r["r"], k)}, qubits = {trace.value_at(r["qubits"], k)}{cost}'
                       f'{_COUNTS_ARE[r["countsAre"][k]]}')
    if any(report.get('targets') or []):
        out += ['', 'The selection prices for T, R and qubits are given as formulas in the parameters in the '
                    'report.json frontier.']
    out.extend(report.get('sizeHints', []))
    out.extend(_unfinished_attempts(report.get('selectionNotFinished', []), 'selection'))
    return out


def _tight(tight: dict) -> str:
    """A headline's tight verdict: its α within a constant of σ₁ (equal to it at 1), from the sizes it holds at."""
    start = ', '.join(f'{k} ≥ {number_in_message(int(v))}' for k, v in (tight.get('from') or {}).items())
    bound = 'α = σ₁, the least α any block encoding has' if tight['constant'] == '1' else \
        f'α ≤ {tight["constant"]} · σ₁'
    return bound + (f', for {start}' if start else '')


def _certified(report: dict) -> list[str]:
    """The certificate of the first headline at each size (each size certified on its own: a rule per size, said once
    where every size has the same), and each headline's tight claims."""
    sizes = _sizes(report)
    headlines = [r for r in report.get('frontier') or [] if r.get('headline')]
    head = headlines[0] if headlines else None
    lower = head.get('lo') if head else None
    rules = lower['rule'] if lower else []
    out = []
    if lower and not any(rules):
        out += ['No lower bound on σ₁, its largest singular value, is certified, so how close its α is to the least '
                'possible is unknown.', '']
    elif lower:
        if len(set(rules)) == 1:
            out += [f'No block encoding of this matrix has α below σ₁, its largest singular value; σ₁ ≥ lo, by '
                    f'{rules[0]}:',
                    '    ' + '; '.join(f'at {size}: lo = {value}' for size, value in zip(sizes, lower['decimal']))]
        else:
            out += ['No block encoding of this matrix has α below σ₁, its largest singular value; σ₁ ≥ lo, by the rule '
                    'the certificate finds at each size:',
                    '    ' + '; '.join(f'at {size}: lo = {value}' + (f' (by {rule})' if rule else '')
                                       for size, value, rule in zip(sizes, lower['decimal'], rules))]
        for r in headlines:
            name = trace.headline_name(report, r['headline'])
            family = family_tight_claims(r)
            if len(family) > 1:
                out.append(f'    {name}, across the family: ' + '; '.join(_tight(proof) for proof in family))
                continue
            claims = [certificate_at(r, k, family_claims=family)['verdicts']['tight'] for k in range(len(sizes))]
            if all(claim == claims[0] for claim in claims):
                if claims and claims[0]['verdict'] == 'yes':
                    out.append(f'    {name}: {_tight(claims[0])}')
                continue
            for size, claim in zip(sizes, claims):
                if claim['verdict'] == 'yes':
                    out.append(f'    {name}, at {size}: {_tight(claim)}')
        out.append('')
    for warning in report.get('warnings', []):
        if warning['code'] == 'certificate':
            out.append(warning['message'])
    cost = (report.get('costModel') or {}).get('headline') or 'least α·(T + R)'
    return out + [f'The selected block encodings, the least α and the {cost} among the candidates certified '
                  'efficient (or among all where none is), and how each is built:'] + trace.chosen_lines(report)


def _angle_error(circuit: dict) -> str:
    """Display the certified bounds for the printed literals, rounding their decimal text outward."""
    rounding = Context(prec=trace.ERROR_DIGITS, rounding=ROUND_CEILING)

    def bound(value: str) -> str:
        return 'unknown' if value == 'unknown' else f'≤ {rounding.create_decimal(value):g}'

    normalized = circuit['normalizedError']['printed']
    scaled = circuit['delta']['printed']
    line = (f'    Certified distance from the ideal block (M/α for α > 0) {bound(normalized)} '
            f'(‖α·block − M‖ {bound(scaled)})')
    if 'unknown' in (normalized, scaled):
        line += ' — compare the exact and written angles in report.json at higher precision.'
    return line


def _circuits(report: dict) -> list[str]:
    sizes = _sizes(report)
    out = []
    for c in report.get('circuits') or []:
        at = f'at {sizes[c["target"]]}, {trace.headline_name(report, c["headline"])}'
        if not c.get('file'):
            out.append(f'- {at}: no circuit: {c.get("refusal")}')
            continue
        p = c['afterPasses']
        out += [f'- {at}: {c["file"]}',
                f'    as built: T = {c["t"]}, R = {c["r"]}, qubits = {c["qubits"]}, gates = {c["gates"]}, '
                f'depth = {c["depth"]}',
                f'    after the circuit passes (the file): T = {p["t"]}, R = {p["r"]}, qubits = {p["qubits"]}, '
                f'gates = {p["gates"]}, depth = {p["depth"]}',
                _angle_error(c)]
    return out or ['- none: lowering was off (--no-lower), or no circuit was found.']


def _qasm(name: str, text: str) -> list[str]:
    """A circuit file's declarations, and where its gates are."""
    lines = text.rstrip('\n').split('\n')
    head = list(itertools.takewhile(lambda line: line.startswith(_DECLARATIONS), lines))
    return _block('\n'.join(head)) + ['', f'and then its {len(lines) - len(head)} lines of gates: the whole circuit '
                                          f'is {name}, beside this trace.']


def shown(report: dict) -> dict | None:
    """The circuit whose OpenQASM 3 the trace shows: the least α's at the first target size it is written at, else the
    first written."""
    written = [c for c in report.get('circuits') or [] if c.get('file')]
    least = [c for c in written if c['headline'] in ('least α', 'both')]
    return (least or written or [None])[0]


def explain(s: Stages) -> str:
    """The trace, stage by stage."""
    tr = s.report.get('trace') or {}
    sections = [
        ('The program, as written', _block(s.written)),
        ('Expanded: definitions, libraries and notation inlined (marble parse)', _block(s.expanded)),
        ('Type checked: its type and domain (marble check)', _block(s.typed)),
        ('The typed core the compiler reads, in the marble dialect (marble core)', _block(s.core)),
        ('Obligations: the side conditions of its partial operations', _obligations(s.report)),
        (f'Reduction: {f"the domain cut to the least target sizes ({s.cut}), " if s.cut else ""}adjoints '
         'unfolded, and the rewrite rules applied until none applies: the reduced form (marble reduce)',
         _block(s.normal) + ['', 'The rewrite rules applied, and how often (counting their applications to the pieces '
                                 'exploration adds in stage 7):'] + trace.rule_lines(tr)),
        ('Exploration: the program as written and its reduced form held together in the IR, and the alternative forms '
         'each exploration rule added', _exploration(s.report)),
        ('Selection: the frontier and its costs at the requested sizes', _frontier(s.report)),
        ('Certification and the selected block encodings', _certified(s.report)),
        ('Lowering and the circuit passes: each selected block encoding at each target size', _circuits(s.report)),
        (f'Emission: OpenQASM 3, {s.qasm[0]}' if s.qasm else 'Emission: OpenQASM 3',
         _qasm(*s.qasm) if s.qasm else ['- none written.']),
    ]
    sizes = ' and '.join(_sizes(s.report))
    parametric = any(s.report.get('targets') or [])
    out = [f'The compilation of {s.name}{f" at {sizes}" if parametric else ""}, stage by stage', '']
    if parametric:
        source = f'given by the program ({s.given}) or by -p' if s.given else 'given by -p'
        out += [f'Stages 1 to 9 are symbolic in the parameters: one result for every size in the cut domain ({s.cut}). '
                f'Stages 10 and 11 build a circuit at each target size, {source}: {sizes}.', '']
    for k, (title, body) in enumerate(sections, 1):
        out += [f'{k}. {title}', '', *body, '']
    out.append(trace.MEASURES)
    return '\n'.join(out) + '\n'
