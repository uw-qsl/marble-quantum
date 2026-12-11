"""The ledgers of tests/ledger: reading one, and comparing what a test observes with what its rows expect.

A ledger is a TSV file whose first lines starting with `#` say what it holds; then a header and one row per expected
observation (a wrong result, naming its fault, or a result left unchecked, naming why). A test reduces each
observation to an identity (a tuple of stable texts: the size, the kind, the member, the field) and each row to the
same, and compares the two as multisets: an observation no row names is unlisted (a new wrong result, or one more of
a kind already listed), and a row no observation matches is gone (fixed: its row goes). So one row stands for exactly
one observation, and a partly fixed group shows.

Read by the safety net's tests (each names the ledger it reads) and by tools/int64_limits.py."""
from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

LEDGERS = Path(__file__).resolve().parent.parent / 'tests' / 'ledger'


def read_rows(path: Path) -> list[dict]:
    """A ledger's rows, each a dict by its header; the comment lines (`#`) skipped."""
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader((line for line in f if not line.startswith('#')), delimiter='\t'))


def differences(expected: Iterable[tuple], observed: Iterable[tuple]) -> tuple[list[tuple], list[tuple]]:
    """(unlisted, gone): the observations beyond the rows, and the rows beyond the observations, each as often as it
    is in excess, sorted."""
    want, got = Counter(expected), Counter(observed)
    return sorted((got - want).elements()), sorted((want - got).elements())


def described(unlisted: list[tuple], gone: list[tuple], ledger: str) -> str:
    """The message of a failed comparison: '' when both are empty."""
    parts = []
    if unlisted:
        parts.append(f'observed today and named by no row of {ledger}:\n  ' + '\n  '.join(map(shown, unlisted)))
    if gone:
        parts.append(f'rows of {ledger} that no longer show (fixed? remove them):\n  ' + '\n  '.join(map(shown, gone)))
    return '\n'.join(parts)


def shown(identity: tuple) -> str:
    return ' | '.join(str(part) for part in identity)
