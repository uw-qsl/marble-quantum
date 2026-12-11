"""`tools/corpus_verdicts.py [--update]`: compiles and simulates the corpus at its three smallest target sizes
(tests/corpus_compile.py) and compares each program's verdict with tests/programs/corpus/compile-expected.json.
Without --update it prints each program that differs from the file and exits 1; with --update it rewrites the file
(sorted keys, so a diff shows only what changed) and prints what changed. A mismatch of alpha * B with the denotation
is recorded as status "mismatch": a finding, listed with its details."""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tests'))
import corpus_compile as C  # noqa: E402


def observe(name: str) -> tuple[str, dict, list[str]]:
    observed, details = C.observed_program(name)
    return name, observed, details


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--update', action='store_true', help='rewrite compile-expected.json')
    parser.add_argument('programs', nargs='*', help='only these programs (default: all)')
    args = parser.parse_args()
    names = args.programs or C.names()
    with ProcessPoolExecutor() as pool:
        results = {name: (observed, details) for name, observed, details in pool.map(observe, names)}
    old = C.load_expected() if C.EXPECTED.exists() else {}
    new = {**old, **{name: observed for name, (observed, _) in results.items()}} if args.programs else \
        {name: observed for name, (observed, _) in results.items()}
    changed = [name for name in sorted(set(old) | set(new)) if old.get(name) != new.get(name)]
    for name in sorted(results):
        for detail in results[name][1]:
            print(detail[:400])
    print(f'{len(names)} programs, {len(changed)} differ from {C.EXPECTED.name}: {" ".join(changed)}')
    if args.update:
        C.EXPECTED.write_text(C.dump(new))
        return 0
    return 1 if changed else 0


if __name__ == '__main__':
    sys.exit(main())
