#!/usr/bin/env python3
"""tools/fuzz_certificate.py --rounds N [--seed K] [--dump FILE]: fuzz the soundness of the σ₁ certificate.

Each round generates programs from certificates, families and mixed_shapes. Each program is compiled at three
small sizes. Where there is a result, compare its σ₁ bounds and α (tools/certificate_check.py). Refusals consume
their place in the workload. A violated bound or internal error is a finding, printed with the source and
optionally appended to --dump. Exit 0 with no findings and 1 with any.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parent / 'tests'))
import native_override  # noqa: E402,F401  (the extension of the tree under test)

import marble_quantum as marble  # noqa: E402
from certificate_check import check  # noqa: E402
from generators import certificates, families, mixed_shapes  # noqa: E402
from marble_quantum.diagnostics import MarbleError  # noqa: E402

SIZES = (1, 2, 3)          # each program's parameter values (a matrix of at most a few hundred rows)
BATCH = 50                 # programs a generator gives per round before the next one's turn
SOURCES = ((certificates, 4), (families, 1), (mixed_shapes, 1))  # a generator and its share of the rounds


def streams(seed: int, rounds: int):
    """(name, program) pairs, with each generator's fixed share in every round."""
    sources = []
    for module, share in SOURCES:
        name = module.__name__.rsplit('.', 1)[-1]
        per_round = share * BATCH
        programs = module.programs(SimpleNamespace(seed=seed, count=rounds * per_round))
        sources.append((name, programs, per_round))
    for _ in range(rounds):
        for name, programs, per_round in sources:
            for _ in range(per_round):
                yield name, next(programs)


def parameter(source: str) -> str | None:
    found = re.match(r'param (\w+) ', source)
    return found.group(1) if found else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rounds', type=int, required=True, help='positive number of batches from every generator')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--dump', help='append each finding to this file')
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('--rounds must be positive')
    visited = programs_compared = skipped = compared = findings = 0
    for name, source in streams(args.seed, args.rounds):
        visited += 1
        name_of_parameter = parameter(source)
        if name_of_parameter is None:
            skipped += 1
            continue
        try:
            prog = marble.check_source(source)
        except MarbleError:
            skipped += 1
            continue
        try:
            bounds = check(prog, [{name_of_parameter: n} for n in SIZES], {})
            compared += bounds
            if bounds:
                programs_compared += 1
            else:
                skipped += 1
        except AssertionError as e:
            findings += 1
            print(f'FINDING ({name}): {e}\n{source}', flush=True)
            if args.dump:
                with open(args.dump, 'a') as out:
                    out.write(f'# {name}: {e}\n{source}\n')
        except (MarbleError, ValueError):
            skipped += 1  # no denotation at a size, or a program the checker cannot read
    print(f'fuzz_certificate: {visited} programs visited, {programs_compared} programs compared, '
          f'{compared} bounds compared, {skipped} skipped, {findings} findings')
    return int(findings != 0)


if __name__ == '__main__':
    sys.exit(main())
