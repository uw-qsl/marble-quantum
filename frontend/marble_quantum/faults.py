"""Fault injection: switches that break one rule each, to show that the tests and the fuzzer see them.

    MARBLE_FAULT=axis-as-written,refusal-no-kind python -m pytest      # run with two faults on

The variable is read once, at import; an unknown name is an error then. Each fault is one guarded branch, at the place
where its rule is implemented, so with MARBLE_FAULT unset the code path is the one without the switch.
"""
from __future__ import annotations

import os

FAULTS = {
    'axis-as-written': 'whether an axis is fixed is read off its size as written, not its canonical size',
    'refusal-no-kind': 'a refusal is emitted without its kind and its amounts (diagnostics.refusal)',
    'oracle-no-hits': 'the evaluator counts no convention it applies (semantics/denotation.py)',
}


def _read(value: str) -> frozenset:
    names = frozenset(x.strip() for x in value.split(',') if x.strip())
    unknown = sorted(names - FAULTS.keys())
    if unknown:
        raise RuntimeError(f'MARBLE_FAULT names unknown faults: {", ".join(unknown)}; the faults are '
                           f'{", ".join(FAULTS)}')
    return names


ACTIVE = _read(os.environ.get('MARBLE_FAULT', ''))


def on(name: str) -> bool:
    """Whether the fault `name` is switched on in this process."""
    assert name in FAULTS, name
    return name in ACTIVE
