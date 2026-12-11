#!/usr/bin/env python3
"""The generated program set of the arithmetic constructions (gather, tight gather, exclusive shifts, map with fibres,
map): tools/compare_builds/arithmetic_maps.json, for `tools/compare_builds.py diff`, which compiles every program of
it at each of its sizes with two builds and compares them by value (circuits written, counts, records). The rewrite of
these constructions into the circuit vocabulary (Construct/StepFormsArithmeticMaps.cpp) must change none of them: the
written circuits are byte for byte those of the base and the counts equal by value.

The set is made of every program of the five families' route cases and of the lookup maps (the repository's own
programs, at their `# @sizes` and `# @consts`, else their three smallest sizes), and of generated programs that vary
what the families' writers vary: a gather's dimensions, orientation, modulus, offset form (z itself, a table) and a
range that is not a power of 2; the tight gather's box; an exclusive shift's width and weights; the fibres' three
forms in both orientations; the map's steps (xor, shift, reflect, modular, odd product, a register or a table added,
a pinned column).

    python3 tools/generate_arithmetic_maps_set.py            # writes tools/compare_builds/arithmetic_maps.json
    python3 tools/generate_arithmetic_maps_set.py --check    # fails where the file is not what this makes

The gate of the rewrite (on the machines that build both trees):

    python3 tools/compare_builds.py diff arithmetic_maps --old BASE_NATIVE --old-tree BASE --new NEW_NATIVE
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'tools' / 'compare_builds' / 'arithmetic_maps.json'
FAMILIES = ('gather', 'tight_gather', 'exclusive_shifts', 'fibres', 'map')
CONSTS = ('1/2', '1/3', '3/4', '2/5', '3/7', '5/8', '2/9', '4/11')  # tests/corpus_compile.py's CONST_VALUES


def headers(text: str) -> tuple[list[dict], dict]:
    """The sizes of the `# @sizes` lines and the consts of the `# @consts` lines (tests/frontier_soundness.py)."""
    points, consts = [], {}
    for line in text.splitlines():
        if line.startswith('# @sizes'):
            for part in line[len('# @sizes'):].split(';'):
                pairs = [p.split('=', 1) for p in part.split() if '=' in p]
                if pairs and all(v.lstrip('-').isdigit() for _, v in pairs):
                    points.append({k: int(v) for k, v in pairs})
        elif line.startswith('# @consts'):
            consts.update(p.split('=', 1) for p in line[len('# @consts'):].split() if '=' in p)
    return points, consts


def smallest_sizes(text: str) -> list[dict]:
    """Three sizes for a program that names none: every parameter at its lower bound, then one and two above."""
    bounds = {}
    for name, bound in re.findall(r'^param\s+(\w+)(?:\s*>=\s*(\d+))?', text, re.MULTILINE):
        bounds[name] = int(bound) if bound else 1
    return [{name: low + step for name, low in bounds.items()} for step in range(3)] if bounds else [{}]


def constants(text: str) -> list[str]:
    names = []
    for line in re.findall(r'^const\s+([\w ,]+)$', text, re.MULTILINE):
        names += [n.strip() for n in line.split(',') if n.strip()]
    return sorted(set(names))


def job(name: str, text: str, covers: str, file: str | None = None) -> dict:
    sizes, consts = headers(text)
    for k, c in enumerate(constants(text)):
        consts.setdefault(c, CONSTS[k % len(CONSTS)])
    entry = {'name': name}
    if file:
        entry['file'] = file
    else:
        entry['source'] = text
    entry.update({'sizes': [{k: str(v) for k, v in s.items()} for s in (sizes or smallest_sizes(text))],
                  'consts': {k: str(v) for k, v in consts.items()}, 'covers': [covers], 'lower': True})
    return entry


# ---- generated programs: each family's writer varies these --------------------------------------------------------

def gathers() -> dict[str, str]:
    out = {}
    # one dimension: z itself and a table; plain and modular; forward and mirror; a range that is not a power of 2
    for count in (2, 3, 4):
        out[f'plain-z-{count}'] = (f'param n >= 1\n[| [i == j.1 + j.2] | i : Range (n + {count - 1}), '
                                   f'j : Range n * Range {count} |]\n')
        out[f'plain-z-{count}-mirror'] = out[f'plain-z-{count}'].replace('[|', "([|", 1).rstrip('\n') + ")'\n"
        out[f'modular-z-{count}'] = (f'param n >= {count}\n[| [i == (j.1 + j.2) mod n] | i : Range n, '
                                     f'j : Range n * Range {count} |]\n')
        out[f'modular-z-{count}-mirror'] = out[f'modular-z-{count}'].replace('[|', "([|", 1).rstrip('\n') + ")'\n"
    for name, offsets, extra in (('table-01', '(0, 1)', 2), ('table-02', '(0, 2)', 3), ('table-1010', '(1, 0, 1, 0)', 2),
                                 ('table-0112', '(0, 1, 1, 2)', 3), ('table-same', '(2, 2, 2, 2)', 3),
                                 ('table-three', '(0, 1, 2)', 3)):
        count = offsets.count(',') + 1
        out[f'plain-{name}'] = (f'param n >= {extra}\ntable offset : Range {count} -> Index = {offsets}\n'
                                f'[| [i == j.1 + offset[j.2]] | i : Range (n + {extra}), j : Range n * Range {count} |]\n')
        out[f'plain-{name}-mirror'] = (f'param n >= {extra}\ntable offset : Range {count} -> Index = {offsets}\n'
                                       f"([| [i == j.1 + offset[j.2]] | i : Range (n + {extra}), "
                                       f"j : Range n * Range {count} |])'\n")
        out[f'modular-{name}'] = (f'param n >= {extra + 1}\ntable offset : Range {count} -> Index = {offsets}\n'
                                  f'[| [i == (j.1 + offset[j.2]) mod n] | i : Range n, j : Range n * Range {count} |]\n')
    # two dimensions, each with its own table
    out['plain-two-dimensions'] = ('param n >= 2\ntable ox : Range 4 -> Index = (0, 1, 0, 1)\n'
                                   'table oy : Range 4 -> Index = (0, 0, 1, 1)\n'
                                   '[| [i.1 == j.1 + ox[j.3] and i.2 == j.2 + oy[j.3]] | '
                                   'i : Range (n + 1) * Range (n + 1), j : Range n * Range n * Range 4 |]\n')
    out['modular-two-dimensions'] = ('param n >= 2\ntable ox : Range 4 -> Index = (0, 1, 0, 1)\n'
                                     'table oy : Range 4 -> Index = (0, 0, 1, 1)\n'
                                     '[| [i.1 == (j.1 + ox[j.3]) mod n and i.2 == (j.2 + oy[j.3]) mod n] | '
                                     'i : Range n * Range n, j : Range n * Range n * Range 4 |]\n')
    return out


def tight_gathers() -> dict[str, str]:
    kel2 = 'table kel : Range 2 * Range 2 -> Value = (1, -1, -1, 1)'
    return {
        'bar': f'param m\n{kel2}\ndef G = [| [x == e.1 + e.2] | x : Range (m + 1), e : Range m * Range 2 |]\n'
               'def D = [| [e.1 == f.1] * kel[e.2, f.2] | e, f : Range m * Range 2 |]\nG @ D @ G\'\n',
        'bar-adjoint': f'param m\n{kel2}\ndef G = [| [x == e.1 + e.2] | x : Range (m + 1), e : Range m * Range 2 |]\n'
                       'def D = [| [e.1 == f.1] * kel[e.2, f.2] | e, f : Range m * Range 2 |]\n(G @ D @ G\')\'\n',
        'box': 'param m\ntable kel : Range 4 * Range 4 -> Value = (1, 0, 0, -1, 0, 1, -1, 0, 0, -1, 1, 0, -1, 0, 0, 1)\n'
               'table ox : Range 4 -> Index = (0, 1, 0, 1)\ntable oy : Range 4 -> Index = (0, 0, 1, 1)\n'
               'def G = [| [x.1 == e.1 + ox[e.3] and x.2 == e.2 + oy[e.3]] | x : Range (m + 1) * Range (m + 1), '
               'e : Range m * Range m * Range 4 |]\n'
               'def D = [| [e.1 == f.1 and e.2 == f.2] * kel[e.3, f.3] | e, f : Range m * Range m * Range 4 |]\n'
               'G @ D @ G\'\n'}


def exclusive_shifts() -> dict[str, str]:
    out = {}
    for bits in (1, 2, 3):
        pieces = 2 ** bits
        out[f'xor-{bits}'] = f'param n >= {bits}\n[| [i == j xor {pieces - 1}] | i, j : Qubits n |]\n'
        out[f'ssh-{bits}'] = (f'param n >= {bits}\nconst v\nconst w\n[| v * [i == j xor 1] + w * ([j mod 2 == 1] * '
                              f'[i == (j + {bits}) mod 2^n] + [j mod 2 == 0] * [i == (j - {bits}) mod 2^n]) '
                              f'| i, j : Qubits n |]\n')
    return out


def fibres() -> dict[str, str]:
    out = {}
    for k in (1, 2, 3):
        pieces = 2 ** k
        out[f'shift-{k}'] = f'param n >= 1\n[| [i == j >> {k}] | i : Range n, j : Range (n * {pieces}) |]\n'
        out[f'shift-{k}-adjoint'] = f'param n >= 1\n[| [i >> {k} == j] | i : Range (n * {pieces}), j : Range n |]\n'
        out[f'low-{k}'] = f'param n >= 1\n[| [i mod {pieces} == j] | i : Range (n * {pieces}), j : Range {pieces} |]\n'
        out[f'low-{k}-adjoint'] = f'param n >= 1\n[| [i == j mod {pieces}] | i : Range {pieces}, j : Range (n * {pieces}) |]\n'
    out['shift-padded'] = 'param n >= 1\n[| [i >> 1 == j] | i : Range 8, j : Range (n + 2) |]\n'
    out['low-partial'] = 'param n >= 1\n[| [i mod 4 == j] | i : Range (n + 5), j : Range 4 |]\n'
    out['projection-first'] = 'param a >= 1\nparam b >= 1\n[| [i.1 == j] | i : Range a * Range b, j : Range a |]\n'
    out['projection-second'] = 'param a >= 1\nparam b >= 1\n[| [i.2 == j] | i : Range a * Range b, j : Range b |]\n'
    out['projection-adjoint'] = 'param a >= 1\nparam b >= 1\n[| [i == j.1] | i : Range a, j : Range a * Range b |]\n'
    return out


def maps() -> dict[str, str]:
    out = {}
    steps = {'xor': '[i == j xor 5]', 'plus': '[i == j + 3]', 'minus': '[i == j - 3]', 'reflect': '[i == 7 - j]',
             'shift': '[i == 4 * j]', 'odd': '[i == 3 * j]', 'modular': '[i == (j + 3) mod 11]',
             'modular-product': '[i == (3 * j + 1) mod 16]'}
    for name, equation in steps.items():
        out[f'step-{name}'] = f'param n >= 5\n[| {equation} | i : Qubits n, j : Qubits n |]\n'
        out[f'step-{name}-mirror'] = f"param n >= 5\n([| {equation} | i : Qubits n, j : Qubits n |])'\n"
    out['tracks-equated'] = 'param n >= 1\n[| [i.1 == j.1 and i.2 == j.1] | i : Range n * Range n, j : Range n * Range n |]\n'
    out['pinned-column'] = 'param n >= 1\n[| [i == j.1 and j.2 == 3] | i : Range n, j : Range n * Range 5 |]\n'
    out['constant-row'] = 'param n >= 1\n[| [i.1 == j and i.2 == 2] | i : Range n * Range 4, j : Range n |]\n'
    out['register-added'] = 'param n >= 1\n[| [i.1 == (j.1 + j.2) mod n and i.2 == j.2] | i : Range n * Range 3, j : Range n * Range 3 |]\n'
    out['table-added'] = ('param n >= 2\ntable d : Range 4 -> Index = (1, -1, 0, 2)\n'
                          '[| [i == ((j.1 + d[j.2]) mod n, j.2)] | i, j : Range n * Range 4 |]\n')
    return out


def corpus() -> list[tuple[str, str, str]]:
    found = []
    for family in FAMILIES:
        for path in sorted((ROOT / 'tests' / 'route_cases' / family).glob('*.mb')):
            found.append((f'route:{family}/{path.stem}', path.relative_to(ROOT).as_posix(), family))
    for path in sorted((ROOT / 'tests' / 'programs' / 'lookup_map').glob('*.mb')):
        found.append((f'lookup_map:{path.stem}', path.relative_to(ROOT).as_posix(), 'map'))
    return found


def build() -> dict:
    programs = []
    for name, file, family in corpus():
        programs.append(job(name, (ROOT / file).read_text(), f'the {family} family: a program of the repository', file))
    for family, made in (('gather', gathers()), ('tight_gather', tight_gathers()),
                         ('exclusive_shifts', exclusive_shifts()), ('fibres', fibres()), ('map', maps())):
        for name, text in made.items():
            programs.append(job(f'generated:{family}/{name}', text, f'the {family} family: generated'))
    return {'comment': __doc__.split('\n\n')[0], 'programs': programs}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='fail where the file is not what this makes')
    text = json.dumps(build(), indent=1, ensure_ascii=False) + '\n'
    if parser.parse_args().check:
        if not OUT.is_file() or OUT.read_text() != text:
            print(f'{OUT.relative_to(ROOT)} is not what tools/generate_arithmetic_maps_set.py makes', file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
