"""Replaying saved findings (task section 4): each finding's repro.mb runs again through the oracles with its
recorded choices, and is reported as still failing (the same signature), passing, or failing otherwise.

A directory may be one finding, a run (its findings/ are replayed), or a folder of findings such as
tests/programs/fuzz-regressions/. Timeouts, memory and dead workers are compared by oracle only, since where a program is
interrupted varies. A timeout or memory finding is replayed under the run's time limit, with `slow` off: the replay
asks whether the program finishes within that limit and passes every other check, since a program slower than
SLOW_SECONDS is the `slow` oracle's own finding. A determinism finding is replayed by checking under two hash seeds in
two processes.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

from fuzzing.findings import signature
from fuzzing import oracles
from fuzzing.oracles import STAGES, Choices
from fuzzing.runone import execute

DETERMINISM_TEXT = r'''
import sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + '/tools']
import marble_quantum as marble
from fuzzing.oracles import determinism_text
sys.stdout.write(determinism_text(marble.check_source(open(sys.argv[2]).read())))
'''


def finding_dirs(path: Path) -> list[Path]:
    if (path / 'finding.json').exists():
        return [path]
    if (path / 'findings').is_dir():
        path = path / 'findings'
    return sorted(p for p in path.iterdir() if (p / 'finding.json').exists())


def replay_one(fd: Path, timeout: float = 60.0) -> tuple[str, str]:
    """('fails', detail) while the finding still fails with its signature, ('passes', '') once it passes, or
    ('differs', the new signature) when it fails some other way."""
    return outcome(fd, timeout)[:2]


def verdict(fd: Path) -> dict:
    """For a fault run's verification, one replay in this process (MARBLE_FAULT as the caller set it): `again`, whether
    the finding fails again, with its signature and at its stage; `past`, whether the program gets past the stage where
    the finding was raised: it passes, or its first finding comes at a later stage. A later finding is not this one:
    since slowness is an error, many programs have a `slow` finding of their own, which would hide a fault's earlier
    finding. A finding with no stage (the supervisor's memory and kill findings, determinism) gets past by passing."""
    raised = json.loads((fd / 'finding.json').read_text()).get('stage')
    status, _, stage = outcome(fd)
    later = raised in STAGES and stage in STAGES and STAGES.index(stage) > STAGES.index(raised)
    return {'again': status == 'fails' and (raised is None or stage == raised), 'past': status == 'passes' or later}


def outcome(fd: Path, timeout: float = 60.0) -> tuple[str, str, str | None]:
    """replay_one's status and detail, and the stage of the replay's finding (None when it passes)."""
    rec = json.loads((fd / 'finding.json').read_text())
    repro = fd / 'repro.mb'
    if rec['oracle'] == 'determinism':
        root = Path(__file__).resolve().parent.parent.parent
        texts = [subprocess.run([sys.executable, '-c', DETERMINISM_TEXT, str(root), str(repro)], capture_output=True,
                                env={**os.environ, 'PYTHONHASHSEED': seed}, timeout=timeout).stdout
                 for seed in ('11', '4242')]
        return ('fails', 'the texts differ', None) if texts[0] != texts[1] else ('passes', '', None)
    if rec['oracle'] in ('timeout', 'memory'):
        timeout, oracles.SLOW_SECONDS = rec.get('time_limit', 30.0), math.inf
    else:
        oracles.SLOW_SECONDS = rec.get('slow_seconds', 1.0)
    _, d = execute(repro.read_text(), Choices.from_json(rec.get('choices') or {}), timeout)
    if d is None:
        return 'passes', '', None
    by_oracle = rec['oracle'] in ('timeout', 'memory') or rec.get('type') == 'Crash'
    if (by_oracle and d['oracle'] == rec['oracle']) or signature(d) == rec['signature']:
        return 'fails', d['head'][:200], d['stage']
    return 'differs', signature(d), d['stage']


def replay(path: Path) -> int:
    dirs = finding_dirs(path)
    counts = {'fails': 0, 'passes': 0, 'differs': 0}
    for fd in dirs:
        status, detail = replay_one(fd)
        counts[status] += 1
        rec = json.loads((fd / 'finding.json').read_text())
        print(f'{status:8s} {fd.name}  {rec["oracle"]}: {rec["head"][:100]}' + (f'  [{detail}]' if detail else ''),
              flush=True)
    print(f'{len(dirs)} findings: {counts["fails"]} still fail, {counts["passes"]} pass, {counts["differs"]} fail '
          f'differently')
    return 1 if counts['fails'] or counts['differs'] else 0
