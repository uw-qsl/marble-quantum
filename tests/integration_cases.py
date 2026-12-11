"""The integration corpus, tests/integration_cases: one .mb file per case (one .mlir for the dialect case), a header
comment saying what it tests, and its settings as `# @key value` lines:

    @sizes N=3 M=2; N=5 M=2    the target sizes, points apart by `;` (default: integration_contexts.sizes)
    @consts t=1 u=4            the consts' values (default: distinct fractions)
    @refuses text              the case is refused, with this in the reason (the refusal is the expected outcome)
    @forbid alphaPolylog:yes   claims the report must not make (integration.check_forbidden)
    @normal-form               the normal form (marble-opt) has the denotation as well
    @xfail finding             a bug not fixed when the case was written: the case is expected to fail, and runs in
                               a process of its own (some of them crash the compiler)

`sample_*` files are programs of the eval and the corpus whose contexts the slice also runs."""
from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import corpus_compile as C
import integration
import integration_contexts
import marble_quantum as marble
from boundary import MARBLE_OPT, opt, same_denotation
from marble_quantum.syntax import core_mlir, core_mlir_read

DIR = C.ROOT / 'tests' / 'integration_cases'  # apart from tests/programs, which the corpus suites sweep
SETTING = re.compile(r'^(?:#|//) @([\w-]+)\s*(.*)$')
CASE_SECONDS = 600  # a case's hard limit when it runs in a process of its own


@dataclass(frozen=True)
class Case:
    path: Path
    settings: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def source(self) -> str:
        return self.path.read_text()

    @property
    def xfail(self) -> str | None:
        return self.settings.get('xfail')

    def sizes(self) -> list[dict]:
        if 'sizes' not in self.settings:
            return integration_contexts.sizes(self.source)
        return [dict(pair.split('=') for pair in point.split()) for point in self.settings['sizes'].split(';')]

    def consts(self) -> dict | None:
        return dict(pair.split('=') for pair in self.settings['consts'].split()) if 'consts' in self.settings else None


def load(path: Path) -> Case:
    settings = {m[1]: m[2].strip() for line in path.read_text().splitlines() if (m := SETTING.match(line))}
    return Case(path, settings)


def cases(prefix: str = '') -> list[Case]:
    return [load(p) for p in sorted(DIR.iterdir()) if p.suffix in ('.mb', '.mlir') and p.name.startswith(prefix)]


def regressions() -> list[Case]:
    return [c for c in cases() if not c.name.startswith('sample_')]


def sizes_of(case: Case) -> list[dict]:
    return [{p: int(v) for p, v in point.items()} for point in case.sizes()]


def normal_form_has_the_denotation(source: str) -> None:
    """marble-opt's unfolded and normalized program, read back, has the program's denotation (3 smallest sizes)."""
    prog = marble.check_source(source)
    (normal,) = opt([('case', core_mlir.program(prog))], '--marble-unfold', '--marble-normalize=fork-check=true')
    assert same_denotation(prog, core_mlir_read.read(normal, 'case'), 'case', wider=True), 'no size compared'


def verifier_rejects(case: Case) -> None:
    """The dialect case: marble-opt's parser and verifier refuse the text."""
    run = subprocess.run([str(MARBLE_OPT), '-'], input=case.source, capture_output=True, text=True, timeout=CASE_SECONDS)
    assert run.returncode != 0, 'marble-opt accepted the program'


def run(case: Case) -> integration.Result | None:
    """The case's checks, in this process; raises on a failure."""
    if case.path.suffix == '.mlir':
        return verifier_rejects(case)
    forbid = tuple(case.settings.get('forbid', '').split())
    result = integration.check(case.source, sizes_of(case), case.consts(), case.settings.get('refuses'), forbid)
    if 'normal-form' in case.settings:
        normal_form_has_the_denotation(case.source)
    return result


def run_apart(case: Case) -> None:
    """The case in a process of its own (a crash of the compiler is then a failure, not the test run's end)."""
    done = subprocess.run([sys.executable, str(Path(__file__).with_name('integration.py')), '--case', str(case.path)],
                          capture_output=True, text=True, timeout=CASE_SECONDS)
    assert done.returncode == 0, f'exit {done.returncode}: {(done.stdout + done.stderr)[-1500:]}'
