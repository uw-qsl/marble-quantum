"""Run the independent variant checks with the faults preset, one fault per process.

    PYTHONPATH=tests:tools .venv/bin/python tools/check_variant_faults.py tests/ledger/variant_planted_faults.tsv
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import expected_failures as E
import frontier_soundness as F
import variant_soundness as S

BASES = E.LEDGERS / 'variant_fault_bases.tsv'
SWITCHES = {
    'MARBLE_COMPILER_FAULT': 'compiler/include/marble/Transforms/Faults.def',
    'MARBLE_MATH_FAULT': 'math/include/marble/math/Faults.def',
}


def switches():
    return {name: variable for variable, path in SWITCHES.items()
            for name in re.findall(r'^MARBLE_FAULT_POINT\(\w+,\s*"([^"]+)"', (F.ROOT / path).read_text(), re.M)}


def measure(base, isolated):
    results = [result for result in S.check_family(base, isolated=isolated) if result.variant.kind != 'base']
    findings = sorted((result.variant.kind, result.variant.edit, F.sizes_text(result.observed.point),
                       finding.kind, finding.about(), finding.detail)
                      for result in results for finding in result.observed.findings)
    return len(results), sum(r.observed.status == 'compiled' for r in results), findings


def run(native, base, isolated, fault='', variable=''):
    env = os.environ.copy()
    env.update(dict.fromkeys(SWITCHES, ''))
    env.update(MARBLE_NATIVE=str(native), PYTHONPATH='tests:tools')
    if fault:
        env[variable] = fault
    cmd = ['perl', '-e', 'alarm 120; exec @ARGV', '--', sys.executable, __file__, '--measure', str(base), *isolated]
    child = subprocess.run(cmd, cwd=F.ROOT, env=env, text=True, capture_output=True, check=False)
    if child.returncode:
        last = child.stderr.strip().splitlines()
        return 0, 0, [], f'exit {child.returncode}: {last[-1] if last else "process interrupted"}'
    try:
        instances, compiled, findings = json.loads(child.stdout)
    except (ValueError, TypeError):
        return 0, 0, [], 'the worker did not produce an observation'
    return instances, compiled, list(map(tuple, findings)), ''


def row(native, case, variable, clean):
    name = case['fault']
    checked = instances = 0
    faults, errors = [], []
    for text in case['bases'].split():
        base = Path(text)
        rules = tuple(case['isolated'].split('|')) if case['isolated'] else ()
        key = base, rules
        if key not in clean:
            clean[key] = run(native, base, rules)
        _, _, expected, clean_error = clean[key]
        total, compiled, seen, error = run(native, base, rules, name, variable)
        checked += compiled
        instances += total
        if clean_error or error:
            errors.append(f'{base}: {clean_error or error}')
            continue
        known = Counter(finding[:-1] for finding in expected)
        for finding in seen:
            if known[finding[:-1]]:
                known[finding[:-1]] -= 1
            else:
                faults.append((base, *finding))
    evidence = ' | '.join(sorted({finding[4] for finding in faults}))
    numeric_kinds = ' | '.join(sorted({finding[1] for finding in faults}))
    example = ' | '.join(map(str, faults[0])) if faults else '-'
    status = 'caught' if faults else 'interrupted' if errors else 'missed'
    return (name, status, instances, checked, numeric_kinds or '-', evidence or '-', example,
            ' | '.join(errors) or '-', case['would show it'] if not faults else '-')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('--bases', type=Path, default=BASES)
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--measure', nargs='+', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure:
        base, *isolated = args.measure
        print(json.dumps(measure(Path(base), isolated)))
        return
    if not args.output:
        parser.error('provide the output TSV')
    native = sorted((F.ROOT / 'build/faults/bindings').glob('_native*.so'))
    if len(native) != 1:
        parser.error('build the faults preset with its native extension first')
    cases = E.read_rows(args.bases)
    variables = switches()
    if args.only and set(args.only) - variables.keys():
        parser.error(f'unknown planted faults: {", ".join(sorted(set(args.only) - variables.keys()))}')
    if Counter(case['fault'] for case in cases) != Counter(variables.keys()):
        parser.error('the bases must name each planted fault once')
    clean = {}
    with args.output.open('w', newline='', encoding='utf-8') as stream:
        stream.write('# One fault enabled at a time. Findings also present in the clean build are subtracted.\n')
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(('fault', 'outcome', 'instances', 'compiled', 'kinds', 'findings', 'first finding',
                         'interrupted bases', 'would show it'))
        for case in cases:
            name = case['fault']
            if args.only and name not in args.only:
                continue
            result = row(native[0], case, variables[name], clean)
            writer.writerow(result)
            stream.flush()
            print(f'{name}: {result[1]}, {result[3]} compiled', flush=True)


if __name__ == '__main__':
    main()
