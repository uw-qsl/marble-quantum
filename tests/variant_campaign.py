"""The coverage plan and observations shared by pytest and tools/check_variants.py."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import expected_failures as E
import frontier_soundness as F
import variant_soundness as S

PLAN = E.LEDGERS / 'variant_coverage.tsv'
UNIVERSE = E.LEDGERS / 'variant_constructions.tsv'
FAULTS = E.LEDGERS / 'variant_faults.tsv'


def construction_universe() -> list[str]:
    return [row['name'] for row in E.read_rows(UNIVERSE)]


@dataclass(frozen=True)
class Witness:
    scope: str
    name: str
    kind: str
    base: Path
    edit: str
    isolated: bool
    reason: str

    @property
    def cell(self) -> tuple[str, str, str]:
        return self.scope, self.name, self.kind


def plan(path: Path = PLAN) -> dict[Path, list[Witness]]:
    by_base = defaultdict(list)
    for row in E.read_rows(path):
        base = Path(row['base'])
        by_base[base].append(Witness(row['scope'], row['name'], row['kind'], base, row['edit'],
                                     row['isolated'] == 'yes', row.get('reason', '')))
    return dict(by_base)


def planned_results(base: Path, witnesses: list[Witness], long: bool):
    points, variants, consts = S.base_family(base)
    variants_by_edit = {(v.kind, v.edit): v for v in variants}
    selected = {(w.kind, w.edit) for w in witnesses}
    missing = selected - variants_by_edit.keys()
    if missing:
        raise ValueError(f'{base}: the generator offers no {sorted(missing)}')
    isolated = {w.name for w in witnesses if w.isolated}
    for key, variant in variants_by_edit.items():
        if long or key in selected:
            for point in points if long else points[:1]:
                yield S.check_variant(base, variant, point, consts, isolated)


def finding_id(base: Path, result: S.Result, finding: F.Finding) -> tuple:
    return (str(base), result.variant.kind, result.variant.edit, F.sizes_text(result.observed.point),
            finding.kind, finding.about())


def fault_id(row: dict) -> tuple:
    return tuple(row[k] for k in ('base', 'kind', 'edit', 'sizes', 'finding', 'about'))


def coverage(results: list[S.Result]) -> Counter:
    return Counter((scope, name, r.variant.kind) for r in results for scope, names in r.covered.items() for name in names)


def witness_failures(witnesses: list[Witness], results: list[S.Result]) -> list[str]:
    """Check the named example at the least size, including negative examples with a recorded side condition."""
    first = {}
    for result in results:
        first.setdefault((result.variant.kind, result.variant.edit), result)
    errors = []
    for w in witnesses:
        r = first[w.kind, w.edit]
        present = w.name in r.covered.get(w.scope, ())
        if w.reason:
            absent_from_report = (w.name not in (S.constructions(r.observed.report) if w.scope == S.CONSTRUCTION else
                                  S.fired(r.observed.report, 'rules' if w.scope == S.REDUCTION else 'explorationRules')))
            if present or not absent_from_report or r.observed.status != 'compiled':
                errors.append(f'{w.cell}: {w.reason}. Expected a compiled variant without {w.name}, '
                              f'got {r.observed.status}: {r.observed.message}')
        elif not present:
            errors.append(f'{w.cell}: {w.edit} at {F.sizes_text(r.observed.point)} did not cover {w.name}: '
                          f'{r.observed.status} {r.observed.message}; {r.observed.unchecked}')
    return errors


def fault_differences(base: Path, results: list[S.Result], long: bool) -> str:
    observed = [finding_id(base, r, finding) for r in results for finding in r.observed.findings]
    instances = {(r.variant.kind, r.variant.edit, F.sizes_text(r.observed.point)) for r in results}
    expected = [fault_id(row) for row in E.read_rows(FAULTS)
                if row['base'] == str(base) and (long or (row['kind'], row['edit'], row['sizes']) in instances)]
    return E.described(*E.differences(expected, observed), FAULTS.name)
