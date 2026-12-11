"""The work a cost test reads from a compile's report.

In every build but one it is the meter's steps (`work.steps`), the same on every build and machine. In the measure
build (CMake preset `measure`, marble/math/Measure.h) it is the compiler's count of the whole compile (the report's
`measure.count`): every piece of MARBLE's own code that ran, counted by clang, so that no loop the meter does not
charge escapes it, and the same tests assert the cost promise on it. A growth test reads its work here,
never `work.steps` itself; a test about the meter's own steps (a budget, a refusal, the same steps twice) reads
`work.steps`.
"""
from marble_quantum._native import measure as _measure

COMPILER_COUNTS = _measure.counts()  # whether this is the measure build


def work(report: dict) -> int:
    """The compile's work: its compiler's count in the measure build, else its steps."""
    if COMPILER_COUNTS:
        return report['measure']['count']
    return report['work']['steps']


def stage_work(report: dict, stage: str) -> int:
    """One stage's work (the report's `measure.stages`): its compiler's count in the measure build, else the compile's
    steps, which no other build divides by stage."""
    if COMPILER_COUNTS:
        return next(s['count'] for s in report['measure']['stages'] if s['stage'] == stage)
    return report['work']['steps']


def without_count(report: dict) -> dict:
    """The report without the measure build's count (its `measure` block, which that build alone writes): a count of
    the code that ran, which memos an earlier compile of the process warmed make smaller, so it is no result, and two
    reports of one program compare equal without it."""
    return {key: value for key, value in report.items() if key != 'measure'}
