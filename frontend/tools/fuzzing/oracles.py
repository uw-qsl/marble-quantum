"""The fuzzer's oracles: every check run on one program, in order. A failed check raises Finding,
naming its oracle; any other exception that is not a MarbleError is a crash. Every random choice is a field of
Choices, which a finding records, so a run can be repeated from the program and its choices alone.

    printing, ranges, never      the printer, range soundness, and warning[never] against the denotation
    obligations                  the compiler's obligations pass against the evaluator (obligation_checks.py)
    normal                       the compiler's normal form: sound, irreducible, pieces, idempotent (normal_checks.py)
    slow                         the check of the program, or its normalization, over SLOW_SECONDS
    determinism                  (a 1% sample) the typed core term's text and the normal form, again in another worker
`timeout` and `memory` are raised by the worker and the supervisor. Slowness is an error: every program must be fast.
The threshold is SLOW_SECONDS, 1 s by default (`--slow-seconds`; 1 s was set on
9 October).

The oracles on the old normal form were retired with it; `normal` checks the compiler's
normal form.
"""
from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass, field, fields

import marble_quantum as marble
from marble_quantum.analysis.warnings import find_warnings
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax.core_text import text
from marble_quantum.syntax.parser import parse_program

ORACLES = ('crash', 'printing', 'ranges', 'never', 'obligations', 'normal', 'slow', 'determinism', 'timeout', 'memory')
SLOW_SECONDS = 1.0         # set by the worker from --slow-seconds, and by replay from the finding


class Finding(Exception):
    """A check that failed. `head` names what failed and is the same for every occurrence of one fault; `detail`
    holds what differs between occurrences (values, texts)."""

    def __init__(self, oracle: str, head: str, detail: str = ''):
        super().__init__(f'{head}: {detail}' if detail else head)
        self.oracle, self.head, self.detail = oracle, head, detail


@dataclass
class Choices:
    """The random choices of one run."""
    bump: int = 0                       # small parameter values: the minima, the first one raised by `bump`
    determinism: bool = False

    @classmethod
    def draw(cls, rng: random.Random, determinism_rate: float = 0.01) -> 'Choices':
        return cls(bump=rng.choice([0, 1]), determinism=rng.random() < determinism_rate)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> 'Choices':
        """The choices a finding recorded; those of retired oracles (derived, cut_offset, cut_large) are dropped."""
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


@dataclass
class Report:
    """What a run reached: its outcome, the checks made by oracle, coverage counts, and the values it used."""
    outcome: str = 'started'
    stage: str = 'parse'                # where the run is, for a timeout's signature
    reached: dict = field(default_factory=dict)
    coverage: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)
    text: str | None = None             # determinism_text of the program, for the determinism check
    seconds: dict = field(default_factory=dict)

    def hit(self, oracle: str, n: int = 1) -> None:
        self.reached[oracle] = self.reached.get(oracle, 0) + n

    def count(self, what: str, n: int = 1) -> None:
        if n:
            self.coverage[what] = self.coverage.get(what, 0) + n


def small_params(prog, bump: int):
    """The least parameter values in the domain, the first raised by `bump` (or not, when that leaves the domain);
    None when neither choice is in the domain."""
    dom = prog.domain()
    for b in (bump, 1 - bump):
        params = {p: max(dom.minima.get(p, 0) + (b if k == 0 else 0), 1) for k, p in enumerate(prog.parameters)}
        try:
            dom.check(params)
            return params
        except MarbleError:
            continue
    return None


def determinism_text(prog, normal: str | None = None) -> str:
    """The text the determinism oracle compares across hash seeds and processes: the typed core term, then the
    compiler's normal form or its refusal (7.5.5); `normal` when the run has it already."""
    from fuzzing.normal_checks import normal_form
    return f'{text(prog.result)}\n{normal if normal is not None else normal_form(prog)}'


# The stages of run(), in its order (Report.stage); `read back` is the front end reading and evaluating the normal form.
STAGES = ('parse', 'check', 'ranges', 'obligations', 'normal', 'read back')


def run(src: str, choices: Choices, report: Report) -> None:
    """Every oracle on one program. Raises Finding or a crash; MarbleErrors end the run quietly."""
    from fuzzing import coverage
    from fuzzing.normal_checks import normal
    from fuzzing.obligation_checks import obligations
    from fuzzing.program_checks import never, printing, ranges
    try:
        ast = parse_program(src, '<fuzz>')
    except MarbleError:
        report.outcome = 'syntax error'
        return
    printing(ast, report)
    report.stage = 'check'
    t = time.perf_counter()
    try:
        prog = marble.check_source(src)
    except MarbleError:
        report.outcome = 'type error'
        return
    warnings = find_warnings(prog, frozenset({'never'}))  # the only ones read
    slow(report, 'check', time.perf_counter() - t)
    report.outcome = 'checked'
    coverage.of_program(prog, report)
    params = small_params(prog, choices.bump)
    consts = {c: 0.5 + 0.25j for c in prog.constants}
    report.values = {'params': params, 'consts': {c: [0.5, 0.25] for c in prog.constants}}
    if params is not None:
        report.stage = 'ranges'
        ranges(prog, params, consts, report)
        never(prog, params, consts, [w for w in warnings if w.code == 'never'], report)
    report.stage = 'obligations'
    obligations(prog, report)
    report.stage = 'normal'
    report.text = determinism_text(prog, normal(prog, params, report))


def slow(report: Report, what: str, seconds: float) -> None:
    report.seconds[what] = round(seconds, 3)
    report.hit('slow')
    if seconds > SLOW_SECONDS:
        raise Finding('slow', f'{what} over {SLOW_SECONDS:g} s', f'{seconds:.2f} s')
