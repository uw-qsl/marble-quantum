#!/usr/bin/env python3
"""tools/scale_census.py [--only WORD ...]: scans the normal forms of the eval and language corpora (cut to the least
sizes, as tools/overlap_census.py does) for a sum whose summands are scales by one factor, c·A + c·B (|σ|·(A + B) is
the other side of a Σ over a sum that does not read its index, and of a constant extracted before distribution).
Prints each program with such a sum: how many, with the common factor and the number of summands."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'eval'))
import native_override  # noqa: E402,F401
import overlap_census as O  # noqa: E402
from marble_quantum._native import compiler  # noqa: E402

SCALE = re.compile(r'^\s*(%[\w.]+) = marble\.scale \((#\w+)\) (%[\w.]+)')
ADD = re.compile(r'^\s*(%[\w.]+) = marble\.add (.*?) :')
FORMULA = re.compile(r'^(#\w+) = #marble\.scalar<"(.*)">')


def common_scales(text: str) -> list[tuple[str, int]]:
    """Each add whose summands include two or more scales by one factor: (the factor, how many)."""
    scales, adds, formulas = {}, [], {}
    for line in text.splitlines():
        if m := FORMULA.match(line):
            formulas[m[1]] = m[2]
        elif m := SCALE.match(line):
            scales[m[1]] = formulas.get(m[2], m[2])
        elif m := ADD.match(line):
            adds.append([x.strip() for x in m[2].split(',')])
    out = []
    for operands in adds:
        counts: dict[str, int] = {}
        for o in operands:
            if o in scales:
                counts[scales[o]] = counts.get(scales[o], 0) + 1
        out += [(f, n) for f, n in counts.items() if n >= 2]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', action='append', default=[], metavar='WORD')
    args = parser.parse_args()
    units = O.eval_programs() + O.language_programs()
    found = 0
    for unit, name, cut in units:
        if args.only and not any(w in unit or w in name for w in args.only):
            continue
        minima = {}
        for part in cut.split(', '):
            if part:
                p, _, v = part.partition(' >= ')
                minima[p] = v
        try:
            text = compiler.normalize(O.text_of(unit), minima)
        except compiler.CompilerError as err:
            from marble_quantum.compiler_errors import is_compiler_fault  # the one predicate: a fault is never a
            # refusal
            print(f'{name}: {"fault" if is_compiler_fault(str(err)) else "refused"}: {str(err)[:80]}')
            continue
        hits = common_scales(text)
        if hits:
            found += 1
            print(f'{name}: {len(hits)} sums with a common scale: {hits[:4]}')
    print(f'{found} programs')
    return 0


if __name__ == '__main__':
    sys.exit(main())
