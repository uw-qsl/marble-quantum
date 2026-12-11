"""tests/ledger/faults.tsv against the ledgers that name its faults: each fault once, of a known class, and named by at
least one expected failure (tests/ledger/frontier_faults.tsv, sizes_faults.tsv, size_dependent_values.tsv,
growth_orders.tsv, int64_limits.tsv, claims_faults.tsv, interface_faults.tsv, complication_faults.tsv,
complication_size_faults.tsv, complication_growth.tsv, summand_faults.tsv, exploration_rule_work_growth.tsv,
sum_count_work_growth.tsv), so that a fault whose last expected failure a fix removed leaves the table too."""

import re

import expected_failures as E

CLASSES = ('wrong circuit of a route', 'alpha below the norm', 'wrong lower bound across sizes', 'request order',
           'failed compile of a valid small program', 'undefined integer operation', 'hang at a large size',
           'work growing with a value', 'wrong reference', 'claim not earned', 'wrong result of a test tool',
           'misuse accepted by an interface', 'abort instead of a diagnostic', 'printed text that does not parse back',
           'wrong program from the front end', 'route lost where it is right', 'work growing faster than the program',
           'printed text that names two results alike')
NAMING = ('frontier_faults.tsv', 'sizes_faults.tsv', 'size_dependent_values.tsv', 'growth_orders.tsv',
          'int64_limits.tsv', 'claims_faults.tsv', 'interface_faults.tsv', 'complication_faults.tsv',
          'complication_size_faults.tsv', 'complication_growth.tsv', 'summand_faults.tsv',
          'exploration_rule_work_growth.tsv', 'sum_count_work_growth.tsv')


def rows(name: str) -> list[dict]:
    return E.read_rows(E.LEDGERS / name)


def test_each_fault_is_listed_once_with_a_known_class():
    faults = rows('faults.tsv')
    assert len({row['fault'] for row in faults}) == len(faults)
    for row in faults:
        assert row['class'] in CLASSES and row['where'] and row['what goes wrong'], row


def test_each_fault_is_named_by_an_expected_failure_and_each_name_is_a_fault():
    faults = {row['fault'] for row in rows('faults.tsv')}
    named = {row['fault'] for name in NAMING for row in rows(name)} - {'-'}
    assert named <= faults, f'faults the ledgers name that faults.tsv does not list: {sorted(named - faults)}'
    assert faults <= named, f'faults no expected failure names (fixed? remove them): {sorted(faults - named)}'


def test_each_place_a_fault_names_exists():
    # A fault's place is where a reader goes to fix it: a file it names (with a directory, from the repository root)
    # must exist, or the ledger has gone stale.
    root = E.LEDGERS.parent.parent
    missing = [(row['fault'], path) for row in rows('faults.tsv')
               for path in re.findall(r'[\w.-]+(?:/[\w.-]+)+\.(?:cpp|h|py|td|def|lean|mb)\b', row['where'])
               if not (root / path).exists()]
    assert not missing, missing
