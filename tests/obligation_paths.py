"""Each obligation's path condition, read back from the obligations report's guards table. The report
lists each guard once, `{"guard": "[N != 7]", "within": null}`, with the index of the guard it sits within (an earlier
entry), and an obligation's `path` is the index of its innermost guard (null where no guard holds the site); its path
condition is that guard and every guard it sits within, outermost first. The rows here (program, location, code, site,
path) are those of every obligation with a path condition, on the corpus (tests/programs and eval/programs, as `check`
runs the pass) and on generated nestings. tests/ledger/obligation_paths.tsv holds them: first written from the build
before the table, whose report listed each path in full, and written again byte for byte from the table. Rewrite it,
when a path is meant to change, with `.venv/bin/python tests/obligation_paths.py` from the repository root
(MARBLE_NATIVE names another build's extension)."""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import native_override  # noqa: E402,F401  (MARBLE_NATIVE first)
import marble_quantum as marble  # noqa: E402
from marble_quantum._native import compiler  # noqa: E402
from marble_quantum.diagnostics import MarbleError  # noqa: E402
from marble_quantum.syntax import core_mlir  # noqa: E402

LEDGER = ROOT / 'tests' / 'ledger' / 'obligation_paths.tsv'
HEADER = 'program\tlocation\tcode\tsite\tpath'
COMMENT = ('# Do not delete: every obligation with a path condition, on the corpus (tests/programs, eval/programs, as '
           'check runs the pass) and on generated nestings, its path as a JSON list of brackets, outermost first; first '
           'written from the build before the guards table, whose report listed each path in full. Read '
           'by tests/test_obligations_guard_table.py; written by tests/obligation_paths.py.')
CORPUS = ('tests/programs', 'eval/programs')
SIZES = (1, 2, 3, 5)
_LOCATION = re.compile(r'"([^"]*)":(\d+):(\d+)')


def path_condition(guards: list[dict], innermost: int | None) -> list[str]:
    """The test's own reading of the table: the brackets from the innermost guard out, each guard's `within` an earlier
    entry, returned outermost first."""
    out = []
    at = innermost
    while at is not None:
        assert isinstance(at, int) and 0 <= at < len(guards), (at, len(guards))
        within = guards[at]['within']
        assert within is None or (isinstance(within, int) and within < at), (at, guards[at])
        out.append(guards[at]['guard'])
        at = within
    return out[::-1]


def place(location: str) -> str:
    """An obligation's comprehension as file:line:col, the file relative to the repository where it lies in it."""
    file, line, col = _LOCATION.search(location).groups()
    path = Path(file)
    if path.is_absolute() and path.resolve().is_relative_to(ROOT):
        file = str(path.resolve().relative_to(ROOT))
    return f'{file}:{line}:{col}'


# Generated nestings, as marble source, each family at the sizes SIZES.
def scales(k: int) -> str:
    """k guarded scales nested, each holding a site."""
    body = '[| [i == j] | i, j : Range N |]'
    for level in range(k):
        body = f'([N != {level + 3}] * (1 / N)) * ({body})'
    return f'param N >= 2\n{body}\n'


def repeated(k: int) -> str:
    """k scales nested under the same guard: the guard repeats in a path."""
    body = '[| 1 / (i - j + 1) | i, j : Range N |]'
    for _ in range(k):
        body = f'([N != 5] * (1 / N)) * ({body})'
    return f'param N >= 2\n{body}\n'


def brackets(k: int) -> str:
    """k brackets nested in one formula around its site."""
    body = '1 / (i - j + 1)'
    for level in range(k, 0, -1):
        body = f'[i != {level}] * ({body})'
    return f'param N >= 2\n[| {body} | i, j : Range N |]\n'


def sums(k: int) -> str:
    """k sums nested, each guarded by its binder, around a matrix defined outside them: each binder renamed."""
    body = 'A'
    for level in range(k):
        body = f'(sum s{level} : Range N. [s{level} != {level + 1}] * ({body}))'
    return f'param N >= 2\ndef A = [| 1 / (i - j + 1) | i, j : Range N |]\n{body}\n'


def joins(k: int) -> str:
    """One matrix used under k + 1 guards: its path is their or, under the guard of the whole."""
    uses = ' + '.join(f'[N != {level + 3}] * A' for level in range(k + 1))
    return f'param N >= 2\ndef A = [| 1 / (i - j + 1) | i, j : Range N |]\n[N != 2] * ({uses})\n'


def unknown(k: int) -> str:
    """Scales by an unknown const between written guards: the conditions no one wrote are not listed."""
    body = '[| 1 / (i - j + 1) | i, j : Range N |]'
    for level in range(k):
        body = f'[N != {level + 3}] * (c * ({body}))'
    return f'param N >= 2\nconst c\n{body}\n'


def branches(k: int) -> str:
    """A tree of guarded sums k deep, a site at each leaf: paths that share their outer guards and part."""
    def tree(depth: int, at: int) -> str:
        if depth == k:
            return f'[| 1 / (i - j + {at}) | i, j : Range N |]'
        return f'[N != {at + 3}] * ({tree(depth + 1, 2 * at)} + {tree(depth + 1, 2 * at + 1)})'
    return f'param N >= 2\n{tree(0, 1)}\n'


FAMILIES = (scales, repeated, brackets, sums, joins, unknown, branches)


def corpus_programs() -> Iterator[tuple[str, str]]:
    """(name, the program as the compiler reads it) for each program of the corpus that checks."""
    for base in CORPUS:
        for path in sorted((ROOT / base).rglob('*.mb')):
            try:
                yield str(path.relative_to(ROOT)), core_mlir.program(marble.check_file(path))
            except MarbleError:
                continue


def generated_programs() -> Iterator[tuple[str, str]]:
    for family in FAMILIES:
        for k in SIZES:
            name = f'generated/{family.__name__}-{k}'
            yield name, core_mlir.program(marble.check_source(family(k), name))


def report(text: str) -> dict:
    """The obligations report of a program, as `check` runs the pass (its errors as warnings)."""
    return json.loads(compiler.obligations(text, {}, False, False, True)[0])


def rows_of(name: str, found: dict) -> list[tuple[str, str, str, str, str]]:
    out = []
    for o in found['obligations']:
        path = path_condition(found['guards'], o['path'])
        if path:
            out.append((name, place(o['location']), o['code'], o['site'], json.dumps(path, ensure_ascii=False)))
    return out


def reports() -> Iterator[tuple[str, dict]]:
    for name, text in (*corpus_programs(), *generated_programs()):
        yield name, report(text)


def rows() -> list[tuple[str, str, str, str, str]]:
    return sorted(row for name, found in reports() for row in rows_of(name, found))


def recorded() -> list[tuple[str, ...]]:
    lines = [line for line in LEDGER.read_text(encoding='utf-8').splitlines() if not line.startswith('#')]
    assert lines[0] == HEADER, lines[0]
    return [tuple(line.split('\t')) for line in lines[1:]]


def write(found: list[tuple[str, ...]]) -> None:
    assert all('\t' not in field and '\n' not in field for row in found for field in row)
    LEDGER.write_text('\n'.join([COMMENT, HEADER, *('\t'.join(row) for row in found)]) + '\n', encoding='utf-8')


if __name__ == '__main__':
    written = rows()
    write(written)
    print(f'wrote {LEDGER}: {len(written)} rows')
