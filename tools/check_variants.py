"""Check a base program or write the campaign'"'"'s coverage TSV. Detailed observations can be saved separately.

    PYTHONPATH=tests:tools .venv/bin/python tools/check_variants.py --coverage tests/ledger/variant_coverage.tsv
    PYTHONPATH=tests:tools .venv/bin/python tools/check_variants.py --base tests/route_cases/fused_orthogonal/complex_small.mb
    PYTHONPATH=tests:tools .venv/bin/python tools/check_variants.py --construction "fused sum"

A selected base or construction always runs its full family. Use MARBLE_LONG=1 or --long to run every base'"'"'s
full family in the campaign. Counts describe observations from this run. Pytest checks coverage afresh.
"""
from __future__ import annotations

import argparse
import csv
import os
import resource
import sys
from collections import Counter
from pathlib import Path

import expected_failures as E
import frontier_soundness as F
import variant_campaign as C
import variant_soundness as S


def tsv(path: Path, columns: list[str], rows, comment: str = '') -> None:
    with path.open('w', newline='', encoding='utf-8') as stream:
        if comment:
            stream.write(f'# {comment}\n')
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(columns)
        writer.writerows(rows)


def observations(base, results):
    for r in results:
        o = r.observed
        key = str(base), r.variant.kind, r.variant.edit, F.sizes_text(o.point)
        yield (*key, o.status, '', o.message, o.members, o.compared, o.counted)
        for finding in o.findings:
            yield (*key, finding.kind, finding.about(), finding.detail, '', '', '')
        for unchecked in o.unchecked:
            yield (*key, 'unchecked', unchecked.what, unchecked.why, '', '', '')


def cpu_time() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    select = parser.add_mutually_exclusive_group()
    select.add_argument('--base', type=Path)
    select.add_argument('--construction', choices=sorted(set(C.construction_universe()) |
                                                         set(F.compiler.construction_names())))
    parser.add_argument('--seed', type=int, default=S.SEED)
    parser.add_argument('--long', action='store_true', default=os.environ.get('MARBLE_LONG') == '1')
    parser.add_argument('--plan', type=Path, default=C.PLAN)
    parser.add_argument('--coverage', type=Path)
    parser.add_argument('--observations', type=Path)
    args = parser.parse_args()
    if args.seed != S.SEED and not args.base:
        parser.error('--seed requires --base')
    start = cpu_time()
    try:
        plans = C.plan(args.plan) if not args.base else {args.base: []}
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.construction:
        plans = {base: rows for base, rows in plans.items()
                 if any(w.scope == S.CONSTRUCTION and (w.name == args.construction or
                        w.name.startswith(f'{args.construction}⟨')) for w in rows)}
        if not plans:
            parser.error(f'no base programs for {args.construction}')
    checked, refused, totals = Counter(), Counter(), Counter()
    faults, details, witnesses, errors = [], [], [], []
    for base, rows in sorted(plans.items()):
        try:
            if args.base:
                results = S.check_family(base, args.seed)
            else:
                results = list(C.planned_results(base, rows, args.long or bool(args.construction)))
        except (OSError, ValueError, F.MarbleError) as error:
            parser.error(str(error))
        if args.long:
            print(f'{base}: {len(results)} instances', file=sys.stderr, flush=True)
        if not args.base:
            errors.extend(f'{base}: {text}' for text in C.witness_failures(rows, results))
            if difference := C.fault_differences(base, results, args.long or bool(args.construction)):
                errors.append(f'{base}: {difference}')
        checked.update(C.coverage(results))
        witnesses.extend(rows)
        refused.update(w.cell for w in rows for r in results if r.variant.kind == w.kind
                       and r.observed.status in ('refused', 'declined'))
        faults.extend(C.finding_id(base, r, f) for r in results for f in r.observed.findings)
        details.extend(observations(base, results))
        totals.update({'variants': len({(r.variant.kind, r.variant.edit) for r in results}),
                       'instances': len(results), 'compiled': sum(r.observed.status == 'compiled' for r in results),
                       'members': sum(r.observed.members for r in results), 'circuits': sum(r.observed.compared for r in results),
                       'count checks': sum(r.observed.counted for r in results),
                       'normal forms': sum(r.normal_forms for r in results),
                       'isolated forms': sum(r.isolated_forms for r in results)})
    if args.coverage:
        columns = ['scope', 'name', 'kind', 'checked', 'refused', 'isolated', 'reason', 'base', 'edit']
        tsv(args.coverage, columns, ((*w.cell, checked[w.cell], refused[w.cell], 'yes' if w.isolated else '',
                                      w.reason, str(w.base), w.edit)
                                   for w in sorted(witnesses, key=lambda w: w.cell)),
            'One witness per coverage cell. Checked and refused describe this run. The tests recompute coverage.')
    if args.observations:
        columns = ['base', 'kind', 'edit', 'sizes', 'outcome', 'about', 'detail', 'members', 'circuits', 'counted']
        tsv(args.observations, columns, details)
    elif args.base or args.construction:
        for detail in details:
            print(E.shown(detail))
    for error in errors:
        print(error, file=sys.stderr)
    print(', '.join(f'{value} {key}' for key, value in totals.items()) +
          f', {len(faults)} findings, {cpu_time() - start:.2f} CPU seconds')
    return int(bool(errors or (args.base and faults)))


if __name__ == '__main__':
    raise SystemExit(main())
