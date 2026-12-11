"""The program sets of tools/compare_builds.py (tools/compare_builds/*.json), made into jobs. A set lists programs
(each a file of the repository or an inline source, its sizes and consts, and what it covers) and parts, each read
from the repository's own records where it lives, so that a set never holds a stale copy of them:

- corpus: every corpus program (L, W) at its three smallest target sizes (tests/corpus_compile.py);
- eval: every evaluation program at each of its consts and sizes (eval/expected.json, tools/eval_one.py);
- paper: what the paper quotes, as the paper guard compiles it: each row of the evaluation's table at its instance
  (eval/results/eval-table.json: its headlines' α and verdicts are quoted), and the RQ3 families, the RQ4 benchmarks
  and the paper's two walkthrough programs at every quoted size (eval/results/alpha-cost.json, time-breakdown.json;
  F1 and the matrix of entries i + j: their circuits are quoted);
- sweep: the 2^100 sweep's programs at the rungs of its ladder, 2^8 to 2^100 (tools/sweep_2e100.py's jobs,
  tools/sweep_sizes.py), lowering off where the sweep reports only;
- growth: the gate battery's members of the growth families (tools/growth_families.py): each family's first member and
  its members 16 and 1024 (else its second and third), lowering off as the battery compiles them.

A job: its name, the program (file, relative to the repository, or source), its sizes (each compiled alone), its
consts, lowering on or off, and what the paper quotes of it (None, 'alpha and verdicts' or 'circuits')."""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETS = ROOT / 'tools' / 'compare_builds'
PARTS = ('corpus', 'eval', 'paper', 'sweep', 'growth')
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'tools'))


def load(name: str) -> dict:
    """A set by its name (tools/compare_builds/NAME.json) or its path."""
    path = Path(name) if name.endswith('.json') else SETS / f'{name}.json'
    return json.loads(path.read_text(encoding='utf-8'))


def text_sizes(size: dict) -> dict[str, str]:
    return {k: str(v) for k, v in size.items()}


@functools.cache
def program(file: str | None, source: str | None = None):
    import marble_quantum as marble
    return marble.check_source(source) if source is not None else marble.check_file(ROOT / file)


def job(name: str, sizes: list[dict], file: str | None = None, source: str | None = None, consts: dict | None = None,
        lower: bool = True, quoted: str | None = None) -> dict:
    return {'name': name, 'file': file, 'source': source, 'sizes': [text_sizes(s) for s in sizes],
            'consts': {k: str(v) for k, v in (consts or {}).items()}, 'lower': lower, 'quoted': quoted}


def corpus() -> list[dict]:
    import corpus_compile as C
    return [job(f'corpus:{n}', C.target_points(n), f'tests/programs/corpus/{n}.mb', consts=C.consts(n))
            for n in C.names()]


def eval_runs() -> list[dict]:
    import eval_one as E
    out = []
    for run in json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs']:
        for index, entry in enumerate(run['programs']):
            file = f"eval/{entry['file']}"
            for variant, sizes in E.variants_of(entry):
                tag = ''.join(f' {k}={v}' for k, v in variant.items()) if variant != entry.get('consts', {}) else ''
                out.append(job(f"eval:{run['id']}:{index}:{Path(file).stem}{tag}", sizes, file, consts=variant))
    return out


def paper() -> list[dict]:
    results = ROOT / 'eval' / 'results'
    out = []
    for row in json.loads((results / 'eval-table.json').read_text())['rows']:
        out.append(job(f"paper:row{row['row']:02d}:{row['program']}", [row.get('size') or {}],
                       f"eval/programs/{row['program']}.mb", consts=row.get('consts'), quoted='alpha and verdicts'))
    for fam, f in json.loads((results / 'alpha-cost.json').read_text())['families'].items():
        out.append(job(f'paper:rq3-{fam}', [{f['param']: p[f['param']]} for p in f['points']],
                       f"eval/programs/{f['program']}.mb", consts=f.get('consts'), quoted='circuits'))
    for f in json.loads((results / 'time-breakdown.json').read_text())['programs']:
        out.append(job(f"paper:rq4-{f['program']}", [{f['param']: p[f['param']]} for p in f['points']],
                       f"eval/programs/{f['program']}.mb", consts=f.get('consts'), quoted='circuits'))
    out += [job('paper:f1', [{}], 'eval/programs/lbm_d3q27_moment_collision.mb', quoted='circuits'),
            job('paper:simpleadd8', [{}], 'tests/given_sizes_cases/simpleadd8.mb', quoted='circuits'),
            job('paper:simpleadd', [{'N': 8}, {'N': 2 ** 100}], 'tests/programs/corpus/L04.mb', quoted='circuits')]
    return out


def sweep() -> list[dict]:
    import corpus_compile as C
    import sweep_sizes as S
    out = []
    for n in C.names():
        file = f'tests/programs/corpus/{n}.mb'
        out.append(job(f'sweep:corpus:{n}', [size for _, size in S.ladder(program(file), None)], file,
                       consts=C.consts(n)))
    for run in json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs']:
        for index, entry in enumerate(run['programs']):
            file = f"eval/{entry['file']}"
            if entry.get('sweep_2e100'):
                sizes = [size for _, size in S.ladder(program(file), entry['sweep_2e100'])]
                out.append(job(f"sweep:eval:{run['id']}:{index}", sizes, file, consts=entry.get('consts')))
            if entry.get('report_only_2e100'):
                size = {p: S.expand(v) for p, v in entry['report_only_2e100'].items()}
                out.append(job(f"sweep:eval:{run['id']}:{index}:report", [size], file, consts=entry.get('consts'),
                               lower=False))
    return out


def growth() -> list[dict]:
    import growth_families as G
    out = []
    for fam, family in G.families().items():
        members = family['members']
        chosen = [m for m in members if m[0] in (16, 1024)] or members[1:3]
        for x, source in dict([members[0], *chosen]).items():
            out.append(job(f'growth:{fam}:{x}', [G.point_of(family, x)], source=source, lower=False))
    return out


RESOLVERS = {'corpus': corpus, 'eval': eval_runs, 'paper': paper, 'sweep': sweep, 'growth': growth}


def resolve(data: dict, only: str = '') -> list[dict]:
    """A set's jobs: its programs, then its parts; with `only`, the jobs whose name holds it."""
    out = [job(p['name'], p['sizes'], p.get('file'), p.get('source'), p.get('consts'), p.get('lower', True),
               p.get('quoted')) for p in data.get('programs', [])]
    for part in data.get('parts', []):
        if part not in RESOLVERS:
            raise ValueError(f'{part} is not a part of a set; the parts are {", ".join(PARTS)}')
        out += RESOLVERS[part]()
    out = [j for j in out if only in j['name']]
    names = [j['name'] for j in out]
    if len(set(names)) != len(names):
        raise ValueError(f'two jobs of one name: {sorted({n for n in names if names.count(n) > 1})}')
    return out
