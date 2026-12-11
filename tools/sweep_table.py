"""The sweep's table (logs/sweep-2e100.md) and its expected file (tests/programs/sweep/expected-2e100.json): the
criteria of each program's run, and for each criterion that is not `ok` (an `unchecked` carries its own reason) the
reason it was recorded with."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = ROOT / 'tests' / 'programs' / 'sweep' / 'expected-2e100.json'
ORDER = ('compiles', 'flat', 'alpha', 'costs', 'depth', 'readback', 'columns')
UNRECORDED = 'UNRECORDED'


def key_of(result: dict) -> str:
    return f"{result['program']} [{result['mode']}]"


# Each file's comment, prose for whoever finds it: the loaders drop it, the dumps write it.
EXPECTED_COMMENT = ("Do not delete: each program's expected criteria in the 2^100 sweep, with the reason recorded for each "
                    'break. Read by tests/test_sweep_2e100.py and tools/sweep_2e100.py; '
                    'rewritten by tools/sweep_2e100.py --update, which keeps each reason and this comment.')
RECORD_COMMENT = ('Do not delete: the record of the 2^100 sweep, every program with every field. tools/sweep_2e100.py '
                  'writes it, and logs/sweep-2e100.md from it.')


def load_expected() -> dict:
    expected = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
    expected.pop('comment', None)
    return expected


def dump_expected(expected: dict) -> str:
    return json.dumps({'comment': EXPECTED_COMMENT, **expected}, ensure_ascii=False, indent=1, sort_keys=True) + '\n'


def load_record(text: str) -> list[dict]:
    """A sweep's results from its record (logs/sweep-2e100.json, or a run's --out)."""
    return json.loads(text)['programs']


def dump_record(results: list[dict]) -> str:
    return json.dumps({'comment': RECORD_COMMENT, 'programs': results}, ensure_ascii=False, indent=1) + '\n'


def needs_reason(value: str) -> bool:
    return not value.startswith(('ok', 'unchecked'))


def merged(results: list[dict], old: dict, partial: bool) -> dict:
    """The expected file for `results`: their criteria, each reason kept from `old` while the criterion's result is the
    same, UNRECORDED for a break new or changed. A partial run keeps the programs it did not run."""
    new = dict(old) if partial else {}
    for r in results:
        key = key_of(r)
        before = old.get(key, {})
        reasons = {c: before.get('reasons', {}).get(c, UNRECORDED) if before.get('criteria', {}).get(c) == v
                   else UNRECORDED for c, v in r['criteria'].items() if needs_reason(v)}
        new[key] = {'criteria': r['criteria'], 'reasons': reasons}
    return new


def merged_record(old: list[dict], results: list[dict]) -> list[dict]:
    """The record after a partial run (--only): `old` with each program the run did replaced in place, a new one last."""
    fresh = {key_of(r): r for r in results}
    out = [fresh.pop(key_of(r), r) for r in old]
    return out + list(fresh.values())


def cell(value: str | None, width: int = 70) -> str:
    return '' if value is None else value.replace('|', '/').replace('\n', ' ')[:width]


def markdown(results: list[dict], expected: dict) -> str:
    lines = ['# The N = 2^100 sweep', '',
             'Each program at its 2^100 size (the register has 2^100 values, or the parameter that counts bits is 2^100 in '
             'a report-only run). `ok` passes; anything else is the result '
             'and, below the table, the reason it was recorded with.', '',
             '| program | mode | size | seconds | steps | bits | ' + ' | '.join(ORDER) + ' |', '|' + '---|' * (6 + len(ORDER))]
    for r in results:
        top = r['rungs'][-1] if r['rungs'] else {}
        size = ', '.join(f'{p}={v}' if v < 10 ** 6 else f'{p}=2^{v.bit_length() - 1}' if v == 1 << (v.bit_length() - 1)
                         else f'{p}~2^{v.bit_length() - 1}' for p, v in top.get('size', {}).items())
        work = top.get('work', {})
        row = [r['program'], r['mode'], size, str(top.get('seconds', '')), str(work.get('steps', '')), str(work.get('bits', ''))]
        row += [cell(r['criteria'].get(c)) for c in ORDER]
        lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', '## Reasons', '']
    for r in results:
        why = expected.get(key_of(r), {}).get('reasons', {})
        for c, v in r['criteria'].items():
            if needs_reason(v):
                lines.append(f'- **{key_of(r)}**, {c}: {v[:200]} -- {why.get(c, UNRECORDED)}')
    return '\n'.join(lines) + '\n'
