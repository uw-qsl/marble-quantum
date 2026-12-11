"""Write the construction universe seen in the corpora and the planned variants.

    PYTHONPATH=tests:tools .venv/bin/python tools/discover_variant_constructions.py tests/ledger/variant_constructions.tsv
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import frontier_soundness as F
import variant_campaign as C
import variant_soundness as S
from check_variants import tsv


def reported(prog, consts, point):
    text, _, diagnostics, failed = F.compiler.compile(F.core_mlir.program(prog), S.targets(point), consts, lower=False)
    if not text or (failed and F.C.is_compiler_fault(diagnostics or '')):
        return {}
    return json.loads(text)


def corpus_reports(base):
    source = base.read_text()
    prog = F.marble.check_source(source, str(base), path=base)
    points, consts = F.program_sizes(prog, source)
    for point in points:
        try:
            yield point, reported(prog, consts, point)
        except F.compiler.CompilerError:
            continue


def variant_reports(base):
    points, variants, consts = S.base_family(base)
    for variant in variants:
        try:
            prog = F.marble.check_source(variant.source, str(base), path=base)
        except F.MarbleError:
            continue
        for point in points:
            try:
                yield point, variant, reported(prog, consts, point)
            except F.compiler.CompilerError:
                continue


def discover(corpus, bases):
    origins = {}
    skipped = Counter()
    for base in corpus:
        try:
            for point, report in corpus_reports(base):
                for name in S.constructions(report):
                    origins.setdefault(name, (str(base), F.sizes_text(point), '-', '-'))
        except (F.MarbleError, F.compiler.CompilerError) as error:
            skipped[F.first_clause(str(error))] += 1
    for base in bases:
        for point, variant, report in variant_reports(base):
            for name in S.constructions(report):
                origins.setdefault(name, (str(base), F.sizes_text(point), variant.kind, variant.edit))
    return origins, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--plan', type=Path, default=C.PLAN)
    args = parser.parse_args()
    corpus = [p.relative_to(F.ROOT) for p in F.corpus_programs()]
    origins, skipped = discover(corpus, sorted(C.plan(args.plan)))
    tsv(args.output, ['name', 'base', 'sizes', 'kind', 'edit'],
        ((name, *origin) for name, origin in sorted(origins.items())),
        'Construction keys seen in corpus reports and the full families in variant_coverage.tsv.')
    print(f'{len(origins)} constructions, {len(corpus)} corpus programs, {sum(skipped.values())} refused programs')
    for reason, count in skipped.most_common():
        print(f'{count} | {reason}')


if __name__ == '__main__':
    main()
