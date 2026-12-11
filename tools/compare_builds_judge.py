"""Two runs of tools/compare_builds.py compared by value: every record of one run against the record of the same
program, size and consts in the other, field by field (compare_builds_rules.py's FIELDS), into entries that are worse,
better, neither (a change that is neither: text, bytes, counters, names) or not judged.

A record's report is compared as its parts: the record's own fields and the report's scalars; each headline (the
least α and the least α·(T + R), once when one member is both on both sides); the other frontier members paired by
realization and numbers (or by numbers alone, where that pairs one with one: a construction renamed); each written
circuit, by target and headline; each obligation; and the frontier as a whole, in the order the published frontier is
judged in (tools/frontier_order.py: α, α times the cost and qubits, an efficient point by an efficient one; T, R,
gates and the count claim are each member's own fields): a point of the old frontier that no new point matches or
beats is lost, and the reverse is a point gained. Where the two outcomes differ (compiled, refused, fault, failed), the
outcome alone is compared.

Layouts: a field that no record of one run has (a field the report gained or lost between the two builds) is reported
once as neither, and not compared record by record; the old layout is read as the new one where the meaning is the same
(a verdict given once rather than per size, the Boolean `exact` for countsAre). Not judged: a field FIELDS does not
name (always reported, equal or not), and a record only one run has."""
from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction

from compare_builds_reports import (exclusion_at, location_pattern, normal_member, pairs, point, record_target,
                                    relative_locations, route_pairs, same_family, shared_targets, targets_correspond,
                                    value_at, with_path_condition)
from exact_prices import order
from frontier_order import Point, covers
import report_work_cuts
from compare_builds_rules import (CIRCUIT_FILES, COUNTS, FIELDS, IGNORED, LAYOUT_BY_NAME, NAMED, OPTIONAL_FIELDS,
                                  PARENTS, PRICE_CELLS, QUOTED_HEADLINE, Claim, bound_strength, certificate_problem,
                                  circuit_presence, counts_are, exact_sigma, exceeds, matrix_bounds, number,
                                  symbolic_count_claims, written_files)

IDENTITY = ('program', 'size', 'consts', 'quoted', 'ladder')
MARKS = ('least α', 'least α·(T + R)')
ORDER = {'worse': 0, 'better': 1, 'explained': 2, 'neither': 3, 'not judged': 4}
PAPER = 'the paper quotes it: it must not change (the paper guard)'
# When the headline changes realization, its α·(T + R) still compares the two choices in the cost order.
COST_PART = 'a part of the least α·(T + R) headline\'s α·(T + R), which is judged'
UNKNOWN = 'a field this tool does not know: give it its rule in tools/compare_builds_rules.py (FIELDS)'
R, M, C, O = 'report.', 'report.frontier[].', 'report.circuits[].', 'report.obligations.obligations[].'
# Historical field names accepted only when reading recordings.
LEGACY_EXPLORATION_RULES = 'moves'
LEGACY_EXPLORATION_STOP = 'saturationStopped'
SOUNDNESS = R + 'soundness'
PRICE_CELL_PATHS = frozenset(f'{count}.{cell}' for count in COUNTS for cell in PRICE_CELLS)
PRICE_PATTERNS = frozenset(M + path for path in PRICE_CELL_PATHS)
PRICING_PATHS = PRICE_CELL_PATHS | {'countsAre'}
FORMULA_PATHS = frozenset(f'{count}.expression' for count in COUNTS)


@dataclass(frozen=True)
class Entry:
    verdict: str  # worse, better, explained, neither or not judged
    program: str
    size: str
    field: str
    old: str
    new: str
    why: str


def show(value) -> str:
    if value is None:
        return 'none'
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def key_of(rec: dict) -> tuple:
    return rec['program'], json.dumps(rec['size'], sort_keys=True), json.dumps(rec.get('consts') or {}, sort_keys=True)


def size_text(rec: dict) -> str:
    text = ', '.join(f'{k} = {v}' for k, v in rec['size'].items()) or 'no size'
    if rec.get('consts'):
        text += ' (' + ', '.join(f'{k} = {v}' for k, v in rec['consts'].items()) + ')'
    return text


def flatten(value, path: str, pattern: str, out: dict) -> dict:
    """{path: (FIELDS's pattern, layout key, value)}: dictionaries opened, lists and scalars kept whole; a key of a
    NAMED dictionary is `*` in the pattern."""
    if isinstance(value, dict) and value:
        for k, v in value.items():
            sub = f'{pattern}.*' if pattern in NAMED else f'{pattern}.{k}' if pattern else k
            flatten(v, f'{path}.{k}' if path else k, sub, out)
    else:
        layout = path if any(pattern.startswith(p + '.') for p in LAYOUT_BY_NAME) else pattern
        out[path] = (pattern, layout, value)
    return out


def view(rec: dict, locations, legacy_exploration_stop: bool) -> dict:
    """A record as its parts, each flattened: top, members at its target, circuits, obligations."""
    top = {k: v for k, v in rec.items() if k not in IDENTITY and k not in IGNORED}
    if 'message' in top:
        top['message'] = relative_locations(top['message'], locations)
    index, at = record_target(rec)
    out = {'top': None, 'members': [], 'frontier': [], 'circuits': [], 'obligations': [],
           'record': rec, 'index': index, 'at': at}
    report = top.get('report')
    if isinstance(report, dict):
        report = dict(report)
        trace = report.get('trace') or {}
        if LEGACY_EXPLORATION_RULES in trace:
            report['trace'] = {('explorationRules' if k == LEGACY_EXPLORATION_RULES else k): v
                               for k, v in trace.items()}
        stopped = report.pop(LEGACY_EXPLORATION_STOP, None)
        if isinstance(stopped, dict):
            report['explorationStopped'] = stopped
        if legacy_exploration_stop:
            unfinished = report.pop('explorationNotFinished', [])
            # The oldest reports used one Boolean for both outcomes.
            report['explorationStopped'] = stopped is True or bool(report.get('explorationStopped') or unfinished)
        elif not report.get('explorationNotFinished'):
            report.pop('explorationNotFinished', None)
        frontier, circuits = report.pop('frontier', []), report.pop('circuits', [])
        obligations = dict(report.pop('obligations', {}) or {})
        listed = [with_path_condition(o, obligations.get('guards')) for o in obligations.pop('obligations', [])]
        if obligations:
            report['obligations'] = obligations
        if isinstance(report.get('warnings'), list):
            report['warnings'] = [relative_field(warning, 'message', locations) for warning in report['warnings']]
        if isinstance(report.get('refusals'), list):
            report['refusals'] = [relative_locations(refusal, locations) for refusal in report['refusals']]
        top['report'] = report
        out['frontier'] = frontier
        out['members'] = members_at(frontier, index)
        out['circuits'] = [(c, flatten(relative_field(c, 'refusal', locations), '', C[:-1], {})) for c in circuits]
        out['obligations'] = [(o, flatten(relative_field(o, 'location', locations), '', O[:-1], {})) for o in listed]
    out['top'] = flatten(top, '', '', {})
    return out


def members_at(frontier: list, index: int | None) -> list:
    members = [normal_member(m, index) for m in frontier]
    return [(m, flatten({k: v for k, v in m.items() if k != 'exact'}, '', M[:-1], {})) for m in members]


def available_members(members: list, index: int | None) -> list:
    return [(m, f) for m, f in members if not exclusion_at(m, index)]


def relative_field(obj: dict, key: str, locations) -> dict:
    if not isinstance(obj, dict) or key not in obj:
        return obj
    return {**obj, key: relative_locations(obj[key], locations)}


def fields_of(v: dict):
    yield from v['top'].values()
    for part in ('members', 'circuits', 'obligations'):
        for _, flat in v[part]:
            yield from flat.values()


def describe(m: dict | None) -> str:
    if m is None:
        return 'none'
    numbers = ' '.join(f'{k} {(m.get(k) or {}).get("decimal" if k == "alpha" else "at")}' for k in ('alpha', *COUNTS))
    return f"{m['realization'][:100]}: {numbers}{'' if m.get('efficient') else ' (not efficient)'}"


# An α a member shows only as a decimal: no exact value to order, so a comparison with it is undecided.
UNORDERED = object()


@dataclass(frozen=True)
class CostUnder:
    """An α·cost and the cost model it is priced under (`model`, model_of's: None for the default, α·(T + R)): two
    α·costs are ordered only under one model."""
    model: str | None
    value: object  # an exact text, or UNORDERED


def model_of(report: dict) -> str | None:
    """The cost model a report prices its α·costs under: None for the default (t+r, whose report names none), else the
    model's name (its whole entry, where it has no name)."""
    model = report.get('costModel')
    if not model:
        return None
    return model.get('name') or json.dumps(model, sort_keys=True)


def exact_order(left, right) -> int | None:
    if isinstance(left, CostUnder) or isinstance(right, CostUnder):
        if not (isinstance(left, CostUnder) and isinstance(right, CostUnder)) or left.model != right.model:
            return None
        left, right = left.value, right.value
    return None if UNORDERED in (left, right) else order(left, right)


def frontier_point(m: dict, model: str | None = None) -> Point:
    """A member at one size as the frontier's order reads it, its α·cost priced under its report's cost model
    (`model`, model_of's)."""
    def exact(field: str):
        value = value_at(m, field)
        if value is None and number((m.get(field) or {}).get('decimal')) is not None:
            return UNORDERED
        return value
    alpha = exact('alpha')
    cost = exact('alphaCost') if 'alphaCost' in m else rebuilt_alpha_cost(m, alpha, model)
    return Point(efficient=m.get('efficient') is True, alpha=alpha,
                 alpha_cost=None if cost is None else CostUnder(model, cost), qubits=number(value_at(m, 'qubits')))


def rebuilt_alpha_cost(m: dict, alpha, model: str | None):
    """The α·cost of a member recorded before members carried one, rebuilt exactly under its report's cost model
    (`model`): α times the member's own cost under that model (`model.cost`), or α·(T + R) where neither the report
    nor the member names a model (the default's); unknown where a value it needs is unknown. Where α is only a decimal,
    or the member's cost under its report's model is not recorded (a report that names a model with a member that
    names none, or the reverse), it cannot be rebuilt, and a comparison with it is undecided."""
    if alpha is UNORDERED or (model is None) != ('model' not in m):
        return UNORDERED
    if model is None:
        t, r = number(value_at(m, 't')), number(value_at(m, 'r'))
        if alpha is None or t is None or r is None:
            return None
        return f'({alpha}) * ({Fraction(t) + Fraction(r)})'  # exact: a Decimal sum rounds past 28 digits
    cost = value_at(m['model'] or {}, 'cost')
    if cost is None:
        return UNORDERED if number(((m['model'] or {}).get('cost') or {}).get('decimal')) is not None else None
    return None if alpha is None else f'({alpha}) * ({cost})'


def priced(alpha, t, r, qubits, efficient: bool = True, alpha_cost=None) -> dict:
    """A price given by hand or recorded (α, and α·cost if given, as exact texts; counts as integers) as a member at one
    size, for beats: without an α·cost it is α·(T + R), the default cost model's."""
    m = {'alpha': {'at': str(alpha)}, 't': {'at': str(t)}, 'r': {'at': str(r)}, 'qubits': {'at': str(qubits)},
         'efficient': efficient}
    if alpha_cost is not None:
        m['alphaCost'] = {'at': str(alpha_cost)}
    return m


def beats(q: dict, p: dict, models: tuple[str | None, str | None] = (None, None)) -> bool | None:
    """q matches or beats p in the published frontier's order (an unknown is beaten by a number, matched by an
    unknown), each priced under its report's cost model (`models`: q's, then p's; model_of's); None where an exact
    comparison is undecided."""
    return covers(frontier_point(q, models[0]), frontier_point(p, models[1]), exact_order)


def coverage(candidates: list, point_to_cover: dict,
             models: tuple[str | None, str | None] = (None, None)) -> bool | None:
    undecided = False
    for candidate in candidates:
        answer = beats(candidate, point_to_cover, models)
        if answer is True:
            return True
        undecided |= answer is None
    return None if undecided else False


def at_mark(members: list, mark: str):
    return next(((m, f) for m, f in members if m.get('headline') in (mark, 'both')), (None, None))


def exploration_fields(run: dict) -> tuple[set[str], bool, set[tuple]]:
    trace_fields = set()
    legacy_stop = False
    combined_stop_keys = set()
    for record in run['records']:
        report = record.get('report') or {}
        trace_fields.update(report.get('trace') or {})
        legacy_stop |= LEGACY_EXPLORATION_STOP in report
        # An archived true flag records a stop without its scope.
        if report.get(LEGACY_EXPLORATION_STOP) is True:
            combined_stop_keys.add(key_of(record))
    return trace_fields, legacy_stop, combined_stop_keys


class Comparison:
    def __init__(self, old: dict, new: dict):
        self.entries: list[Entry] = []
        self.unknown: dict[str, list] = {}  # pattern -> [old count, new count, example]
        (old_trace, old_stop, old_combined), (new_trace, new_stop, new_combined) = map(exploration_fields, (old, new))
        combined_stop_keys = old_combined | new_combined
        self.views = []
        for run in (old, new):
            locations = location_pattern(run.get('build') or {})
            self.views.append([view(record, locations, key_of(record) in combined_stop_keys)
                               for record in run['records']])
        if old_trace != new_trace:
            for a, b in ((LEGACY_EXPLORATION_RULES, 'explorationRules'), ('explorationRules', LEGACY_EXPLORATION_RULES)):
                if a in old_trace and b in new_trace:
                    self.add('neither', '-', '-', R + 'trace.explorationRules',
                             R + 'trace.' + a, R + 'trace.' + b, 'field renamed')
        if old_stop != new_stop and {LEGACY_EXPLORATION_RULES, 'explorationRules'} <= (old_trace | new_trace):
            a, b = R + LEGACY_EXPLORATION_STOP, R + 'explorationStopped'
            self.add('neither', '-', '-', b, a if old_stop else b, b if old_stop else a, 'field renamed')
        layouts = []
        for side, views in enumerate(self.views):
            layout = set()
            for v in views:
                for pattern, key, _ in fields_of(v):
                    layout.add(key)
                    if pattern not in FIELDS:
                        self.unknown.setdefault(pattern, [0, 0, None])[side] += 1
            layouts.append(layout)
        self.both = (layouts[0] & layouts[1]) | OPTIONAL_FIELDS
        for key in sorted((layouts[0] ^ layouts[1]) - OPTIONAL_FIELDS):
            # an unknown field is reported below; a dictionary given null or empty somewhere is no layout's
            if key not in self.unknown and key not in PARENTS:
                side = 'old' if key in layouts[0] else 'new'
                self.add('neither', '-', '-', key, 'present' if side == 'old' else 'absent',
                         'present' if side == 'new' else 'absent', f'only the {side} build\'s reports have this field')
        olds = {key_of(v['record']): v for v in self.views[0]}
        news = {key_of(v['record']): v for v in self.views[1]}
        for key in olds.keys() | news.keys():
            if key not in olds or key not in news:
                rec = (olds.get(key) or news[key])['record']
                self.add('not judged', rec['program'], size_text(rec), 'record', 'present' if key in olds else 'absent',
                         'present' if key in news else 'absent', 'only one run has this program at this size')
        for v in self.views[0]:
            if key_of(v['record']) in news:
                self.record(v, news[key_of(v['record'])])
        for pattern, (n_old, n_new, example) in sorted(self.unknown.items()):
            program, size, change = example or ('-', '-', 'equal wherever both have it')
            self.add('not judged', program, size, pattern, f'in {n_old} fields of the old run',
                     f'in {n_new} of the new; {change}', UNKNOWN)

    def add(self, verdict, program, size, field, old, new, why):
        self.entries.append(Entry(verdict, program, size, field, show(old), show(new), why))

    def fields(self, old: dict, new: dict, display, ctx: dict, quoted=lambda path: False, parts=frozenset()):
        rec = ctx['record']
        for path in sorted(old.keys() | new.keys()):
            pattern, layout, _ = old.get(path) or new.get(path)
            a, b = (old.get(path) or (0, 0, None))[2], (new.get(path) or (0, 0, None))[2]
            if layout not in self.both and pattern not in PRICE_PATTERNS:
                continue  # other layout-only changes are reported once
            if pattern not in FIELDS:
                if a != b and self.unknown[pattern][2] is None:
                    self.unknown[pattern][2] = (rec['program'], size_text(rec), f'{show(a)} -> {show(b)}')
                continue
            if quoted(path) and a != b:
                self.add('worse', rec['program'], size_text(rec), display(path), a, b,
                         PAPER + (unsound(a, ctx) if pattern == M + 'alpha.decimal' else ''))
                continue
            if path in parts and a != b:
                self.add('neither', rec['program'], size_text(rec), display(path), a, b, COST_PART)
                continue
            found = FIELDS[pattern](a, b, ctx)
            if found:
                why = found[1] + (unsound(a, ctx) if pattern == M + 'alpha.decimal' and found[0] == 'worse' else '')
                self.add(found[0], rec['program'], size_text(rec), display(path), a, b, why)

    def record(self, old: dict, new: dict):
        rec, other = old['record'], new['record']
        quoted = rec.get('quoted')
        old_at, new_at = old['at'], new['at']
        indices = old['index'], new['index']
        corresponding = None not in indices and targets_correspond(old_at, new_at)
        active = [available_members(v['members'], v['index']) if v['index'] is not None else [] for v in (old, new)]
        bounds = [matrix_bounds((m for m, _ in members), at) for members, at in zip(active, (old_at, new_at))]
        reports = [v['record'].get('report') or {} for v in (old, new)]
        ctx = {'record': rec, 'points': [(old_at, new_at)] if corresponding else [],
               'models': tuple(model_of(report) for report in reports)}
        self.certificates(bounds, corresponding, ctx)
        if rec.get('outcome') != other.get('outcome'):
            a, b = rec.get('outcome'), other.get('outcome')
            found = ('worse', PAPER) if quoted else FIELDS['outcome'](a, b, ctx)
            messages = [(v['top'].get('message') or (None, None, None))[2] for v in (new, old)]
            detail = next((message for message in messages if message), '')
            self.add(found[0], rec['program'], size_text(rec), 'outcome', a, b, found[1] + f": {detail}"[:300])
            return
        circuits_quoted = quoted == 'circuits'
        self.fields(old['top'], new['top'], lambda p: p, ctx,
                    lambda p: circuits_quoted and p.startswith('files.') and p in old['top'])
        if rec.get('outcome') != 'compiled':
            return
        routes = route_pairs(old['members'], new['members'])
        if corresponding:
            if ctx['sound_certificate']:
                self.bound_strengths(bounds, ctx)
            self.routes_at(old['members'], new['members'], routes, indices, ctx)
            same_route = {(id(old['members'][a][0]), id(new['members'][b][0])) for a, b in routes.items()}
            compared = self.headlines(*active, ctx, quoted, same_route)
            self.route_fields(old['members'], new['members'], routes, indices, ctx, PRICING_PATHS, compared)
            self.frontier(*active, ctx)
        else:
            self.add('not judged', rec['program'], size_text(rec), R + 'targets',
                     *(report.get('targets') for report in reports),
                     'cannot match the requested target between reports')
        compare_formulas = same_family(*reports)
        for at, a, b in shared_targets(*reports, indices):
            self.shared_target(old, new, routes, at, a, b, compare_formulas, ctx['models'])
        self.circuits(old, new, ctx, circuits_quoted)
        self.obligations(old, new, ctx)

    def certificates(self, bounds: list, corresponding: bool, ctx: dict):
        rec = ctx['record']
        exact = [exact_sigma(bound) for bound in bounds]
        problems = [f'{side} report: {problem}' for i, side in enumerate(('old', 'new'))
                    if (problem := certificate_problem(bounds[i], exact[1 - i] if corresponding else None))]
        if problems:
            self.add('worse', rec['program'], size_text(rec), SOUNDNESS,
                     *(f'lo = {show(bound.lo)}, hi = {show(bound.hi)}' for bound in bounds),
                     'contradictory σ₁ certificate (' + ', '.join(problems) + ')')
        ctx['sound_certificate'] = not problems
        ctx['lo'] = bounds[1].los if corresponding and not problems else ()

    def bound_strengths(self, bounds: list, ctx: dict):
        rec = ctx['record']
        old, new = bounds
        for side, before, after in (('lo', old.los, new.los), ('hi', old.his, new.his)):
            if (found := bound_strength(before, after, lower=side == 'lo')) is not None:
                verdict, old_value, new_value, why = found
                self.add(verdict, rec['program'], size_text(rec), R + f'{side}.at', old_value, new_value, why)

    def member_fields(self, old, new, display, ctx, quoted=lambda path: False, parts=frozenset(), paths=None):
        a, fa = old
        b, fb = new
        if paths is not None:
            fa, fb = ({path: value for path, value in flat.items() if path in paths} for flat in (fa, fb))
        exact_paths = {'alpha.at', 'alphaCost.at'}
        text_fields = ({path: value for path, value in flat.items()
                        if path not in exact_paths or quoted(path) or path.replace('.at', '.decimal') in parts}
                       for flat in (fa, fb))
        self.fields(*text_fields, display, ctx, quoted, parts)
        rec = ctx['record']
        for coordinate in ('alpha', 'alphaCost'):
            path = f'{coordinate}.at'
            preview = f'{coordinate}.decimal'
            if (path not in fa and path not in fb and preview not in fa and preview not in fb
                    or quoted(path) or preview in parts):
                continue
            before, after = value_at(a, coordinate), value_at(b, coordinate)
            has_preview_only = any(value is None and number((member.get(coordinate) or {}).get('decimal')) is not None
                                   for value, member in ((before, a), (after, b)))
            if has_preview_only:
                old_preview = (a.get(coordinate) or {}).get('decimal')
                new_preview = (b.get(coordinate) or {}).get('decimal')
                if before != after or old_preview != new_preview:
                    self.add('not judged', rec['program'], size_text(rec), display(path), before, after,
                             'an exact value is unavailable')
                continue
            if before is after is None:
                continue
            if coordinate == 'alphaCost' and ctx['models'][0] != ctx['models'][1]:
                if before != after:
                    self.add('not judged', rec['program'], size_text(rec), display(path), before, after,
                             'priced under another cost model in each run')
                continue
            if before is None or after is None:
                found = ('worse', 'a value turned unknown') if after is None else ('better', 'a value became known')
            else:
                compared = order(after, before)
                found = {None: ('not judged', 'exact order undecided'),
                         -1: ('better', 'down'), 1: ('worse', 'up')}.get(compared)
                if compared == 0 and before != after:
                    found = ('neither', 'the same exact value written another way')
            if found:
                why = found[1] + (unsound(before, ctx) if coordinate == 'alpha' and found[0] == 'worse' else '')
                self.add(found[0], rec['program'], size_text(rec), display(path), before, after, why)
        for count in COUNTS:
            claims = symbolic_count_claims(a, b, count)
            if claims and (found := counts_are(*claims, ctx)):
                self.add(found[0], rec['program'], size_text(rec), display(f'{count}.symbolicExactness'), *claims,
                         'symbolic exactness: ' + found[1])

    def routes_at(self, old: list, new: list, routes: dict, indices: tuple, ctx: dict):
        rec = ctx['record']
        for a, b in routes.items():
            before, after = old[a][0], new[b][0]
            was_excluded, is_excluded = exclusion_at(before, indices[0]), exclusion_at(after, indices[1])
            if bool(was_excluded) != bool(is_excluded):
                self.add('worse' if is_excluded else 'better', rec['program'], size_text(rec),
                         f"member {before['realization'][:60]}: availability", was_excluded or 'available',
                         is_excluded or 'available', 'a route lost' if is_excluded else 'a route gained')

    def shared_target(self, old, new, routes, at, old_index, new_index, compare_formulas, models):
        rec = {**old['record'], 'size': at}
        before, after = (members_at(v['frontier'], index) for v, index in ((old, old_index), (new, new_index)))
        active = available_members(before, old_index), available_members(after, new_index)
        bounds = [matrix_bounds((m for m, _ in members), at) for members in active]
        ctx = {'record': rec, 'points': [(at, at)], 'models': models}
        self.certificates(bounds, True, ctx)
        if ctx['sound_certificate']:
            self.bound_strengths(bounds, ctx)
        self.routes_at(before, after, routes, (old_index, new_index), ctx)
        unmatched = [[m['realization'] for i, (m, _) in enumerate(members)
                      if i not in matched and not exclusion_at(m, index)]
                     for members, matched, index in ((before, routes, old_index), (after, set(routes.values()), new_index))]
        if any(unmatched):
            self.add('not judged', rec['program'], size_text(rec), 'frontier: route identity', *unmatched,
                     'cannot match routes at this compiled target')
        paths = PRICING_PATHS | {'alphaCost.decimal'}
        if compare_formulas:
            paths |= FORMULA_PATHS
        self.route_fields(before, after, routes, (old_index, new_index), ctx, paths)
        self.frontier(*active, ctx)

    def route_fields(self, old, new, routes, indices, ctx, paths, compared=frozenset()):
        for a, b in routes.items():
            left, right = old[a], new[b]
            if ((id(left[0]), id(right[0])) in compared
                    or exclusion_at(left[0], indices[0]) or exclusion_at(right[0], indices[1])):
                continue
            self.member_fields(left, right, lambda p, m=left[0]: f"member {m['realization'][:60]}: {p}",
                               ctx, paths=paths)

    def headlines(self, old, new, ctx, quoted, same_route):
        rec = ctx['record']
        compared = set()
        marks = [(mark, at_mark(old, mark), at_mark(new, mark)) for mark in MARKS]
        if marks[0][1][0] is marks[1][1][0] and marks[0][2][0] is marks[1][2][0]:
            marks = [('both', marks[0][1], marks[0][2])]
        for mark, (a, fa), (b, fb) in marks:
            if a is None or b is None:
                if a is not b:
                    paper = bool(quoted) and mark != MARKS[1]
                    verdict = 'worse' if paper or b is None else 'better'
                    self.add(verdict, rec['program'], size_text(rec), f'{mark}: the headline', describe(a),
                             describe(b), PAPER if paper else 'a headline lost' if b is None else 'a headline gained')
                continue
            compared.add((id(a), id(b)))
            compare_alpha = mark != MARKS[1] or (id(a), id(b)) in same_route
            self.member_fields((a, fa), (b, fb), lambda p, mark=mark: f'{mark}: {p}', ctx,
                               lambda p, mark=mark: bool(quoted) and mark != MARKS[1] and p in QUOTED_HEADLINE,
                               frozenset() if compare_alpha else frozenset({'alpha.decimal'}))
        olds = [(m, f) for m, f in old if m.get('headline') not in (*MARKS, 'both')]
        news = [(m, f) for m, f in new if m.get('headline') not in (*MARKS, 'both')]
        for left, right in pairs(olds, news):
            self.member_fields(left, right, lambda p, m=left[0]: f"member {m['realization'][:60]}: {p}", ctx)
            compared.add((id(left[0]), id(right[0])))
        return compared

    def frontier(self, old, new, ctx):
        rec = ctx['record']
        olds, news = [m for m, _ in old], [m for m, _ in new]
        old_model, new_model = ctx['models']
        for p in olds:
            covered = coverage(news, p, (new_model, old_model))
            if covered is None:
                self.add('not judged', rec['program'], size_text(rec), 'frontier: coverage undecided', describe(p),
                         'none proved', 'the exact order of α or α times the cost is undecided')
            elif not covered:
                at_its_alpha = {**p, 'alphaCost': {}, 'qubits': {}}
                nearest = min((q for q in news if beats(q, at_its_alpha, (new_model, old_model))),
                              key=lambda q: point(q)[4] if point(q)[4] is not None else float('inf'), default=None)
                self.add('worse', rec['program'], size_text(rec), 'frontier: a point lost', describe(p),
                         'nearest at its α: ' + describe(nearest),
                         'no new point matches or beats it' + unsound(value_at(p, 'alpha'), ctx))
        for q in news:
            covered = coverage(olds, q, (old_model, new_model))
            if covered is None:
                self.add('not judged', rec['program'], size_text(rec), 'frontier: coverage undecided',
                         'none proved', describe(q), 'the exact order of α or α times the cost is undecided')
            elif not covered:
                self.add('better', rec['program'], size_text(rec), 'frontier: a point gained', 'none', describe(q),
                         'no old point matched or beat it')

    def circuits(self, old, new, ctx, quoted):
        rec = ctx['record']
        old_files, new_files = ((v['record'].get('files') or {}) for v in (old, new))
        targets = sorted({c['target'] for v in (old, new) for c, _ in v['circuits']})
        for t in targets:
            def of(v, mark):
                return next(((c, f) for c, f in v['circuits'] if c['target'] == t and c['headline'] in (mark, 'both')),
                            (None, None))
            marks = [(mark, of(old, mark), of(new, mark)) for mark in MARKS]
            if marks[0][1][0] is marks[1][1][0] and marks[0][2][0] is marks[1][2][0]:
                marks = [('both', marks[0][1], marks[0][2])]
            for mark, (a, fa), (b, fb) in marks:
                display = lambda p: f'circuit {mark}@{t}: {p}'  # noqa: E731
                before, after = written_files(a, old_files), written_files(b, new_files)
                presence = circuit_presence(before, after)
                if presence:
                    verdict, why = presence
                    old_refusal, new_refusal = (f.get('refusal', (None, None, None))[2] if f else None
                                               for f in (fa, fb))
                    if quoted and verdict == 'worse':
                        why = PAPER
                    if a is not None and b is not None and old_refusal != new_refusal:
                        field, past, now = 'refusal', old_refusal, new_refusal
                    else:
                        field, past, now = 'written', 'written' if before else None, 'written' if after else None
                    self.add(verdict, rec['program'], size_text(rec), display(field), past, now, why)
                    continue
                fa, fb = fa or {}, fb or {}
                if not before:
                    self.fields({k: v for k, v in fa.items() if k == 'refusal'},
                                {k: v for k, v in fb.items() if k == 'refusal'}, display, ctx)
                    continue
                omitted = before ^ after
                for key in CIRCUIT_FILES:
                    if key not in omitted:
                        continue
                    verdict, _ = circuit_presence(before & {key}, after & {key})
                    gained = verdict == 'better'
                    self.add(verdict, rec['program'], size_text(rec), display(key),
                             a[key] if key in before else None, b[key] if gained else None,
                             'a circuit file gained' if gained else PAPER if quoted else 'a circuit file lost')
                if 'unitaryFile' not in before & after:
                    omitted.add('unitaryT')
                fa, fb = ({k: v for k, v in f.items() if k not in omitted} for f in (fa, fb))
                self.fields(fa, fb, display, ctx, lambda p: quoted)

    def obligations(self, old, new, ctx):
        def keyed(v):  # by what is obliged where in the program's text; a location's spelling is a build's
            out, seen = {}, {}
            for o, f in v:
                key = (o.get('code'), o.get('site'), o.get('obligation'))
                seen[key] = seen.get(key, 0) + 1
                out[key + (seen[key],)] = f
            return out
        a, b = keyed(old['obligations']), keyed(new['obligations'])
        for key in sorted(a.keys() | b.keys(), key=str):
            display = lambda p, key=key: f'obligation {key[0]} {key[1]}: {p}'  # noqa: E731
            if key in a and key in b:
                self.fields(a[key], b[key], display, ctx)
            else:  # asked by one build only: its state against "proved" (nothing to prove)
                only = a.get(key) or b.get(key)
                state = {p: v for p, v in only.items() if p == 'state'}
                self.fields(state if key in a else {}, state if key in b else {}, display, ctx)


def unsound(old_alpha, ctx: dict) -> str:
    """Where an old α lies below a certified lower bound on σ₁ the new report states (each `lo` of its members, all
    bounds on the same matrix, read exactly), the old α was impossible: no block encoding has α below σ₁. Said in the
    entry, which stays worse: the new bound could be the wrong one."""
    if old_alpha in (None, '', 'unknown'):
        return ''
    alpha = Claim(str(old_alpha))
    lo = next((lo for lo in ctx.get('lo') or () if exceeds(lo, alpha) is True), None)
    if lo is None:
        return ''
    return f'; the old α is below the new certified lower bound on σ₁, lo = {lo.text}: evidence that the old α was unsound'


def explained(entries: list[Entry], rows: list[dict], commit: str | None) -> list[Entry]:
    """The entries a row of the explained ledger names, as `explained` with the row's reason; and each row that
    applies to this comparison (its base is the old build's commit, or `*`) but names no entry, as not judged: a
    listed difference that no longer shows. A row names one entry at its size, or every entry at `*`."""
    active = [r for r in rows if r['base'] == '*' or (commit and commit.startswith(r['base']))]
    used = [0] * len(active)
    out = []
    for e in entries:
        k = next((k for k, r in enumerate(active) if e.verdict in ('worse', 'better', 'neither') and e.field != SOUNDNESS
                  and (r['program'], r['field'], r['old'], r['new']) == (e.program, e.field, e.old, e.new)
                  and (r['size'] == e.size or r['size'] == '*') and (r['size'] == '*' or not used[k])), None)
        if k is None:
            out.append(e)
            continue
        used[k] += 1
        out.append(Entry('explained', e.program, e.size, e.field, e.old, e.new,
                         f"{active[k]['reason']} (was {e.verdict}: {e.why})"))
    for r, n in zip(active, used):
        if not n:
            out.append(Entry('not judged', r['program'], r['size'], r['field'], r['old'], r['new'],
                             'a row of the explained ledger that no longer shows: remove it, or correct it'))
    return out


def merged(entries: list[Entry]) -> list[Entry]:
    """The same change at several sizes as one entry (its sizes joined), worse first."""
    groups: dict[tuple, list[Entry]] = {}
    for e in entries:
        groups.setdefault((e.verdict, e.program, e.field, e.old, e.new, e.why), []).append(e)
    out = [Entry(k[0], k[1], '; '.join(dict.fromkeys(e.size for e in group)), k[2], k[3], k[4], k[5])
           for k, group in groups.items()]
    return sorted(out, key=lambda e: (ORDER[e.verdict], e.field != SOUNDNESS, e.program, e.field))


def judge(old: dict, new: dict, rows: list[dict] = ()) -> list[Entry]:
    """Every difference between two runs, by value; those the rows of an explained ledger name, explained."""
    entries = explained(Comparison(old, new).entries, list(rows), old.get("build", {}).get("commit"))
    cuts = report_work_cuts.record_counts(new)
    known = report_work_cuts.expected_counts(report_work_cuts.record_suite(new), only=new.get("only", ""))
    for cut in sorted(cuts.keys() | known.keys()):
        observed, expected = cuts[cut], known[cut]
        entries.append(Entry("explained" if observed == expected else "worse", cut.program,
                             f"{cut.size} ({cut.consts})", f"default-budget work cut: {cut.stage}, {cut.setting}",
                             str(expected), str(observed),
                             f"{cut.stage} owns this cut in tests/ledger/default_work_cuts.tsv"))
    return merged(entries)


def status(entries: list[Entry]) -> int:
    """1 when anything is worse; else 3 when anything is not judged; else 0."""
    verdicts = {e.verdict for e in entries}
    return 1 if 'worse' in verdicts else 3 if 'not judged' in verdicts else 0
