"""The front end's fuzzer; tools/fuzz.py is its command line and its manual.

    programs.py, families.py, source.py    where programs come from: (seed, worker, k) -> generator, program, choices
    oracles.py, program_checks.py          the checks run on each program
    runone.py, coverage.py                 one program under a time limit; coverage counters
    worker.py, supervisor.py, stats.py     the processes of a run, its statistics, checkpoints and resume
    findings.py, shrink.py, replay.py      signatures and saved files; minimization; replaying reproducers
"""
import os
import sys
from pathlib import Path

if os.environ.get('MARBLE_NATIVE'):  # another build's extension, in every process of a run (tests/native_override.py):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tests'))  # a worker loaded the installed one
    import native_override  # noqa: F401,E402
