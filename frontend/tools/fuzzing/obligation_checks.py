"""The obligations oracle: the compiler's pass `--marble-obligations` on a program the front end
checked, against the evaluator. Four checks, each a finding of its own signature (its `head`):

  - the pass does not fail, and gives the same report bytes twice;
  - a site the evaluator hits at the program's three smallest sizes, with its path holding, is never `proved`;
  - a `witnessed` site's witness is a point of the domain at which the evaluator hits that site;
  - a `refused` site names a budget in the refusal shape (docs/REFUSALS.md).

The sites are compared at the comprehension that holds them: the compiler reports an obligation at its comprehension,
the evaluator counts a hit at a node, so a hit is placed in the smallest comprehension that contains it (a hit in a
definition, at its use). The checks read the report's JSON and the hit counts only, so each can be run on a report made
by hand (tests/test_fuzz_obligations.py). The hits are counted by marble.semantics.hits."""
from __future__ import annotations

import json
import os
import re

from fuzzing.normal_checks import diagnostic, refused
from fuzzing.oracles import Finding, Report
from marble_quantum._native import compiler
from marble_quantum.diagnostics import MarbleError
from marble_quantum.semantics.hits import COVERS, exact_consts, hits_at, program_hits
from marble_quantum.syntax import core as C
from marble_quantum.syntax import core_mlir

_LOCATION = re.compile(r'"([^"]*)":(\d+):(\d+)')
Place = tuple[str, int]  # a comprehension: its file's name and its line


def place_of(location: str) -> Place:
    """The comprehension an obligation is reported at: the first location of its (call-site) location."""
    file, line, _ = _LOCATION.search(location).groups()
    return os.path.basename(file), int(line)


def comprehension_places(prog) -> list[tuple[tuple, Place]]:
    """Each comprehension and scale of the result, as ((start line, col), (end line, col)) and its place."""
    out = []
    for n in C.walk(prog.result):
        if isinstance(n, (C.Comp, C.Scale)) and n.span is not None:
            s = n.span
            out.append((((s.line, s.col), (s.end_line, s.end_col), s.file), (os.path.basename(s.file), s.line)))
    return out


def hit_place(where: str, places) -> Place | None:
    """The place of the smallest comprehension containing the hit at `where` (file:line:col), None if there is none."""
    file, line, col = where.rsplit(':', 2)
    at = (int(line), int(col))
    best = None
    for (start, end, f), place in places:
        if f == file and start <= at <= end and (best is None or (start, end) >= best[0]):
            best = ((start, end), place)
    return best[1] if best else None


def determinism(first: str, second: str) -> None:
    if first != second:
        raise Finding('obligations', 'the report is not the same bytes in two runs')


def proved_with_hits(obligations: list[dict], hits, places) -> None:
    """4.9: where the evaluator reaches a convention, some obligation of a covering code at that comprehension (or, for
    a hit in no comprehension, in the program) is not proved."""
    unproved = {(place_of(o['location']), o['code']) for o in obligations if o['state'] != 'proved'}
    unproved_codes = {code for _, code in unproved}
    for (where, convention), count in hits.items():
        if not count:
            continue
        place = hit_place(where, places)
        covered = COVERS[convention]
        ok = any((place, c) in unproved for c in covered) if place is not None else bool(covered & unproved_codes)
        if not ok:
            raise Finding('obligations', f'a site the evaluator hits is proved: {convention}',
                          f'at {where}; the pass has {sorted(unproved)}')


def witness_point(prog, witness: dict) -> dict:
    """The parameter values of a witness, the rest at their minima. A witness names its indices as well, without `$`:
    only the program's parameters are taken (an index read as a parameter made the evaluator refuse, and the check was
    skipped for every witness that named an index)."""
    dom = prog.domain()
    params = {p: dom.minima.get(p, 0) for p in prog.parameters}
    params.update({k: int(v) for k, v in witness.items() if k in prog.parameters})
    return params


def witnesses_are_hit(prog, obligations: list[dict], places, report: Report | None = None) -> None:
    """A witnessed site: its parameter values are in the domain and the evaluator, there, hits that comprehension with
    a covering convention."""
    for o in obligations:
        if o['state'] != 'witnessed':
            continue
        params = witness_point(prog, o['witness'])
        try:
            prog.domain().check(params)
        except MarbleError as err:
            raise Finding('obligations', 'a witness is outside the domain', f'{o["site"]} at {params}: {err}') from None
        try:
            got = hits_at(prog, params, swallow=False)
        except MarbleError:
            continue  # too large to evaluate: nothing to compare
        if report is not None:
            report.hit('obligations')
        place = place_of(o['location'])
        if not any(n and o['code'] in COVERS[conv] and hit_place(where, places) in (place, None)
                   for (where, conv), n in got.items()):
            raise Finding('obligations', 'a witnessed site is not hit by the evaluator at its witness',
                          f'{o["code"]} `{o["site"]}` at {params}')


def refusals_name_a_budget(obligations: list[dict]) -> None:
    for o in obligations:
        if o['state'] != 'refused':
            continue
        r = o.get('refusal') or {}
        if r.get('kind') != 'out of a resource' or not r.get('resource') or 'allowed' not in r:
            raise Finding('obligations', 'a refused site does not name a budget', f'{o["code"]} `{o["site"]}`: {r}')


def obligations(prog, report: Report) -> None:
    """The four checks on one program the front end checked, as `check` runs the pass and as `eval` does (the scalar
    tables' entries and the consts the evaluator is run at: 4.5)."""
    try:
        text = core_mlir.program(prog)
    except MarbleError:
        return
    hits = program_hits(prog)
    places = comprehension_places(prog)
    for consts, data in (({}, False), (exact_consts(prog), True)):
        reports = []
        for _ in range(2):
            try:
                reports.append(compiler.obligations(text, consts, data)[0])
            except compiler.CompilerError as err:
                if refused(str(err)):
                    return
                raise Finding('obligations', f'the obligations pass fails on a checked program: {diagnostic(str(err))}',
                              str(err)[:2000]) from None
        report.hit('obligations')
        determinism(*reports)
        found = json.loads(reports[0])['obligations']
        refusals_name_a_budget(found)
        proved_with_hits(found, hits, places)
        witnesses_are_hit(prog, found, places, report)
