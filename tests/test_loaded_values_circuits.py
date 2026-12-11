"""The four constructions of loaded values (the per-value loader, the table, the interval product, the predicate
diagonal) write the circuits and counts they wrote before they were stated in the circuit vocabulary.

Each family has a generated set of programs; each program is compiled at its sizes and every circuit the compiler
writes is recorded: its headline, its realization, its counts after the passes, and the SHA-256 of its counted file.
`loaded_values_circuits.json` holds the record the test compares the build under test with, entry by entry. It was
captured on the build that first wrote these constructions in the vocabulary, after that build was set beside the
base build's record (before the rewrite), which it equals in every field but two: 14 files of 7 programs (six
of the per-value loader's and the table of 300) hold the same gates in the same order with the terms of one
angle's printed sum in another order (its value the same), and 6 programs carry the note of an attempt the base did
not have yet ('assembly maps'). To capture the record:

    MARBLE_CAPTURE_LOADED_VALUES=tests/loaded_values_circuits.json python3 -m pytest tests/test_loaded_values_circuits.py
"""
import hashlib
import itertools
import json
import os
from pathlib import Path

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

RECORD = Path(__file__).with_name('loaded_values_circuits.json')


def table_cases():
    """A table of stored values read as a diagonal: signs, zeros, repeats, one value, a padded size, a width of 0."""
    sets = [
        (1, [3]), (1, [-2]), (2, [1, -1]), (3, [1, 2, 3]), (3, [0, 5, 0]), (4, [3, -2, 5, 7]),
        (5, [1, 1, 1, 1, 1]), (5, [4, -4, 2, -2, 1]), (6, [1, 2, 4, 8, 16, 32]), (7, [0, 0, 0, 1, 0, 0, 0]),
        (8, [1, -1, 1, -1, 1, -1, 1, -1]), (4, [1, 2, 3, 4]),
    ]
    for count, values in sets:
        literals = ', '.join(str(v) for v in values)
        yield (f'table-{count}-{"_".join(str(v) for v in values)}',
               f'table values : Range {count} -> Value = ({literals})\n'
               f'[| [i == j] * values[i] | i, j : Range {count} |]', {})


def table_limit_cases():
    """Closed tables past the table-size limit and past the register width: the not-finished notes (the report's
    selectionNotFinished) are part of the record, so a declined candidate keeps the note a larger budget could use."""
    for count in (300, 600):
        literals = ', '.join(str(1 + (k * k) % 7) for k in range(count))
        yield (f'table-{count}', f'table values : Range {count} -> Value = ({literals})\n'
               f'[| [i == j] * values[i] | i, j : Range {count} |]', {})
    for count in (300, 4096, 65536, 1 << 22):
        yield (f'per-value-{count}', f'[| [i == j] * (((j * j) mod 7) + 1) | i, j : Range {count} |]', {})


def interval_product_cases():
    """Products of interval partitions of one axis: every cut order, coincident cuts, cuts at 0 and at the extent."""
    template = ('param A >= 0\nparam B >= 0\nparam N >= 3\n[| [i == j] * ({a} * [j < A] + {b} * [A <= j]) * '
                '({c} * [j < B] + {d} * [B <= j]) | i, j : Range N |]')
    for (a, b, c, d), (left, right) in itertools.product([(3, -2, 5, 7), (1, -1, -1, 1), (2, 3, 3, 2)],
                                                          [(0, 5), (5, 0), (5, 5), (16, 3), (3, 16), (20, 2), (15, 1)]):
        yield (f'interval-{a}_{b}_{c}_{d}-{left}-{right}', template.format(a=a, b=b, c=c, d=d),
               {'A': left, 'B': right, 'N': 16})


def predicate_cases():
    """Boolean predicates of the coordinate: or, not, equality, two predicates, a closed coefficient."""
    forms = [
        '[j < A or j >= B]', '[not (j < A)]', '[j == A or j == B]', '2 * [j < A or j >= B]',
        '[j < A or j >= B] * [j != 3]', '[j < A or j >= B] * [j < B or j >= A]', '3 * [j == A or j == B or j == 7]',
    ]
    # At N = 16 the per-value loader is cheaper; at N = 2^20 the predicate diagonal is the one written.
    for number, form in enumerate(forms):
        for left, right, n in [(0, 5, 16), (5, 0, 16), (4, 9, 16), (9, 4, 16), (16, 16, 16), (3, 3, 16),
                               (1000, 700000, 1 << 20), (700000, 1000, 1 << 20)]:
            yield (f'predicate-{number}-{left}-{right}-{n}',
                   f'param A >= 0\nparam B >= 0\nparam N >= 3\n[| [i == j] * {form} | i, j : Range N |]',
                   {'A': left, 'B': right, 'N': n})


def predicate_on_row_cases():
    """The same predicates read on the row (i): the predicate diagonal's own route cases."""
    for n in (4, 5, 6, 1000):
        yield (f'predicate-row-route-{n}', 'param n >= 4\n[| [i == j] * [i < n - 1 or i == 1] | i : Range n, j : Range n |]',
               {'n': n})
    forms = ['[i < A or i >= B]', '[i == A or i == B]', '(-1 + im) * [i < A or i >= B]', '3 * [i == A or i == B or i == 7]',
             '[i < A or i >= B] * [i != 3]']
    for number, form in enumerate(forms):
        for left, right, n in [(4, 9, 16), (9, 4, 16), (1000, 700000, 1 << 20)]:
            yield (f'predicate-row-{number}-{left}-{right}-{n}',
                   f'param A >= 0\nparam B >= 0\nparam N >= 3\n[| [i == j] * {form} | i, j : Range N |]',
                   {'A': left, 'B': right, 'N': n})


def per_value_cases():
    """Weights no cheaper construction builds: values of an arithmetic expression of the index."""
    forms = ['(j * j + 1)', '(((j * j) mod 7) + 1)', '(1 + ((j * (j + 1)) mod 5))', '(3 - (j mod 3)) * (1 + (j mod 2))']
    for number, form in enumerate(forms):
        for n in (1, 2, 3, 5, 8, 11):
            yield (f'per-value-{number}-{n}', f'param n >= 1\n[| [i == j] * {form} | i, j : Range n |]', {'n': n})


def several_coordinate_cases():
    """Values read through several coordinates: a row of two axes (a table, a per-value weight), the index of an enclosing
    family beside the row: the multiplexer's code holds one value per axis, the last lowest."""
    sources = [
        ('table-axes-2x3', '[| [i == j] * (i.1 + 2 * i.2 + 1) | i, j : Range 2 * Range 3 |]', {}),
        ('table-axes-3x3', '[| [i == j] * (3 * i.1 - i.2 + 1) | i, j : Range 3 * Range 3 |]', {}),
        ('family-table', 'dsum t : Range 3. [| [i == j] * (t + 2 * i + 1) | i, j : Range 4 |]', {}),
    ]
    for n in (2, 3, 5):
        sources += [
            (f'per-value-axes-{n}',
             'param n >= 1\n[| [i == j] * (((i.1 * i.2) mod 3) + 1 + i.1 * i.1) | i, j : Range n * Range 3 |]', {'n': n}),
            (f'per-value-family-{n}',
             'param n >= 1\ndsum t : Range 3. [| [i == j] * (((i * i + t) mod 5) + 1) | i, j : Range n |]', {'n': n}),
            (f'per-value-family-axes-{n}',
             'param n >= 1\ndsum t : Range 2. [| [i == j] * (((i.1 + t * i.2) mod 3) + 1) | i, j : Range n * Range 2 |]',
             {'n': n}),
        ]
    yield from sources


def found_bound_cases():
    """Weights that have no bound by their form (a log of a value near 0): the bound is found when the circuit is
    written, the largest |v| over the values it loads. Real, imaginary and polynomial weights, one coordinate, an axis
    pair and an enclosing family beside the row; the record is the base's (frontier alpha included)."""
    weights = {
        'log-third': 'log((j + 1) / 3)',
        'log-inverse': 'log(1 / (j + 1))',
        'log-fifth': 'log((j + 2) / 5)',
        'imaginary': 'im * log((j + 1) / 3)',
        'polynomial': '(1 + j) * log((j + 1) / 4)',
    }
    for name, weight in weights.items():
        for n in (1, 2, 3, 5, 8):
            yield f'{name}-{n}', f'param n >= 1\n[| [i == j] * ({weight}) | i, j : Range n |]', {'n': n}
    for n in (2, 3, 5):
        yield (f'axes-{n}', f'param n >= 1\n[| [i == j] * log((i.1 + 2 * i.2 + 1) / 4) | i, j : Range n * Range 3 |]',
               {'n': n})
        yield (f'family-{n}', f'param n >= 1\ndsum t : Range 3. [| [i == j] * log((i + t + 1) / 3) | i, j : Range n |]',
               {'n': n})


def loaded_in_loader_cases():
    """A loaded diagonal (the entry loader's child) under one and under two sums, with real, imaginary, plus or minus
    `im` and polynomial times `im` weights. The record is the base's, point by point on the frontier: a child is offered
    to an entry loader as it is, never with a constant factor taken out (class-level dominance of such a child is not
    sound where the combined exact counts are not additive)."""
    weights = {
        'real': '(-1) ^ ((j >> p) & 1)',
        'imaginary': 'im * ((-1) ^ ((j >> p) & 1))',
        'plus-im': '(-1) ^ ((j >> p) & 1) * im',
        'minus-im': '(-1) ^ ((j >> p) & 1) * (-im)',
        'constant-im': 'im',
        'polynomial-im': '(j + 1) * im',
        'polynomial-real': '(j + 1) * ((-1) ^ ((j >> p) & 1))',
    }
    for name, weight in weights.items():
        for n in (2, 3):
            body = f'[| {weight} * [i == j xor (1 << p)] | i, j : Range (2 ^ n) |]'
            yield f'one-sum-{name}-{n}', f'param n >= 2\nsum p : Range n. {body}', {'n': n}
            yield (f'two-sums-{name}-{n}', f'param n >= 2\nsum p : Range n. sum q : Range n. (1 + q) * {body}', {'n': n})


FAMILIES = {
    'table': table_cases,
    'table-limits': table_limit_cases,
    'interval-product': interval_product_cases,
    'predicate': predicate_cases,
    'predicate-row': predicate_on_row_cases,
    'per-value': per_value_cases,
    'several-coordinates': several_coordinate_cases,
    'loaded-in-loader': loaded_in_loader_cases,
    'found-bound': found_bound_cases,
}


def written(source, sizes):
    core = core_mlir.program(marble.check_source(source))
    raw, files, _, failed = compiler.compile(core, {k: [str(v)] for k, v in sizes.items()}, {})
    report = json.loads(raw)
    texts = dict(files)
    circuits = []
    for entry in report['circuits']:
        if entry.get('refusal') or not entry.get('file'):
            circuits.append({'headline': entry['headline'], 'refusal': str(entry.get('refusal'))})
            continue
        circuits.append({
            'headline': entry['headline'],
            'realization': entry.get('realization'),
            'after': {k: entry['afterPasses'][k] for k in ('t', 'r', 'gates', 'qubits', 'depth')},
            'counted': hashlib.sha256(texts[entry['file']].encode()).hexdigest(),
            'unitary': hashlib.sha256(texts[entry['unitaryFile']].encode()).hexdigest(),
        })
    at = lambda point, key: str((point.get(key) or {}).get('at'))
    frontier = [[at(point, key) for key in ('alpha', 't', 'r', 'qubits')] for point in report.get('frontier') or []]
    notes = json.loads(json.dumps(report.get('selectionNotFinished') or []))
    return {'failed': bool(failed), 'frontier': frontier, 'notes': notes, 'circuits': circuits}


def generated():
    for family, cases in FAMILIES.items():
        for name, source, sizes in cases():
            yield family, name, source, sizes


def test_every_family_has_its_generated_set():
    counts = {family: len(list(cases())) for family, cases in FAMILIES.items()}
    assert all(counts.values()), counts


def test_the_loaded_values_circuits_and_counts_equal_the_base_records():
    capture = os.environ.get('MARBLE_CAPTURE_LOADED_VALUES')
    records = {f'{family}/{name}': written(source, sizes) for family, name, source, sizes in generated()}
    if capture:
        Path(capture).write_text(json.dumps(records, indent=1, sort_keys=True, ensure_ascii=False) + '\n')
        return
    if not RECORD.exists():
        pytest.fail(f'{RECORD.name} is the base build\'s record: capture it first (see the module docstring)')
    base = json.loads(RECORD.read_text())
    assert sorted(base) == sorted(records)
    differing = [name for name in sorted(base) if records[name] != base[name]]
    assert not differing, differing
