"""tools/compare_builds.py, two builds compared by value: two fake runs that differ in one kind of change at a time,
each sorted into worse, better or changed-neither-way; a run against itself gives no entry at all; a field the tool does
not know, or a record only one run has, is reported (not judged), never ignored; a field one build's reports lack
is reported once; the exit status; the count formulas read and evaluated exactly; the program sets; and one real run
through the build under test."""
from __future__ import annotations

import copy
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

import pytest

import compare_builds
import compare_builds_formula as formula
import compare_builds_judge as judge
import compare_builds_reports as reports
import compare_builds_rules
import compare_builds_sets as sets

ROOT = Path(__file__).resolve().parent.parent

LADDER = [{'N': '256'}, {'N': '65536'}, {'N': str(2 ** 100)}]
T_FORMULA = '4 * w(N) + 4 * max(0, -1 + w(N) - tz(N))'
EXPLORATION_ATTEMPT = {'attempt': 'side cut', 'reason': 'attempt_steps', 'advice': 'Raise attempt_steps.'}


def member(realization: str, headline: str | None, alpha: str, t: str, r: str, qubits: str, gates: str,
           efficient: bool = True) -> dict:
    """A frontier member as a report gives it at one target size (the per-size fields are lists of one)."""
    def count(value: str, expression: str) -> dict:
        return {'expression': expression, 'at': [value], 'decimal': []}
    cost = str(float(alpha) * (int(t) + int(r)))
    return {'realization': realization, 'parts': [realization.split('⟨')[0]], 'headline': headline,
            'alpha': {'expression': alpha, 'at': [alpha], 'decimal': [alpha]}, 'alphaFoundByLowering': False,
            't': count(t, T_FORMULA), 'r': count(r, '2 * w(N)'), 'qubits': count(qubits, 'w(N) + 1'),
            'gates': count(gates, '9 * w(N)'),
            'alphaCost': {'expression': f'{alpha} * ({t} + {r})', 'at': [cost], 'decimal': [cost]},
            'efficient': efficient, 'countsAre': ['exact'], 'blockers': [],
            'alphaPolylog': {'verdict': 'yes', 'cause': None},
            'lo': {'expression': ['1'], 'rule': ['its entry at the first row and the first column'],
                   'validFrom': [{'N': '4'}], 'at': ['1'], 'decimal': ['1.000000000'], 'ball': ['[1, 1]'],
                   'also': [[]]},
            'hi': {'expression': [alpha], 'rule': ["a result's α"], 'validFrom': [{'N': '4'}], 'at': [alpha],
                   'decimal': [alpha], 'ball': [f'[{alpha}, {alpha}]'], 'also': [[]]},
            'ratio': {'low': ['1.000000000'], 'high': [alpha]},
            'verdicts': {'tight': {'verdict': ['yes'], 'constant': [alpha], 'witness': [None]},
                         'bounded': {'verdict': ['yes'], 'witness': [None]}, 'tried': [[]]}}


def circuit(headline: str) -> dict:
    """A written circuit as the record keeps it: the angles and the exact expressions as their digests."""
    counts = {'t': 4, 'r': 4, 'qubits': 5, 'gates': 9, 'depth': 6}
    return {'target': 0, 'headline': headline, 'file': 'N=4.qasm', 'unitaryFile': 'N=4.unitary.qasm', **counts,
            'afterPasses': dict(counts), 'unitaryT': 8, 'refusal': None, 'notWritten': [], 'writtenInstead': None,
            'layout': {'columns': ['data[0]'], 'rows': ['data[0]'], 'columnShape': ['4'], 'rowShape': ['4'],
                       'postselectedColumns': [],
                       'ancillas': {'start': '0', 'postselectedOn': '0', 'qubits': ['a0[0]']}},
            'angles': {'count': 3, 'sha256': 'a1'}, 'expressions': {'count': 1, 'sha256': 'e1'},
            'delta': {'printed': '4e-16', 'doubles': '2e-16'},
            'normalizedError': {'printed': '1e-16', 'doubles': '1e-16'}}


def report() -> dict:
    """A compile's report at N = 4: a cheap headline (least α·(T + R)), a smaller α at more cost (least α), and a
    per-value point with the least α of all, not efficient."""
    return {'targets': [{'N': '4'}], 'leastRequestedSizes': {'N': '4'},
            'frontier': [member('diagonal⟨constant⟩', 'least α·(T + R)', '2.000000000', '4', '4', '5', '9'),
                         member('stars⟨2 members⟩', 'least α', '1.500000000', '40', '8', '9', '60'),
                         member('per-value loader⟨diagonal⟩', None, '1.000000000', '100', '50', '12', '300', False)],
            'circuits': [circuit('least α·(T + R)'), circuit('least α')],
            'warnings': [], 'refusals': [],
            'obligations': {'guards': [{'guard': '[N >= 2]', 'within': None}, {'guard': '[i != j]', 'within': 0},
                                       {'guard': '[N >= 3]', 'within': None}],
                            'obligations': [{'location': 'loc("p.mb":3:1)', 'code': 'modulus',
                                             'convention': 'e mod 0 = e', 'site': '(i - j) mod N',
                                             'obligation': 'N != 0', 'state': 'proved', 'path': 1},
                                            {'location': 'loc("p.mb":4:1)', 'code': 'zero',
                                             'convention': 's / 0 = 0', 'site': '1 / N', 'obligation': 'N != 0',
                                             'state': 'proved', 'path': 2}]},
            'selectionNotFinished': [],
            'work': {'classes': 4, 'nodes': 5, 'steps': 1000, 'held': 1117, 'expressions': 282, 'matrixEntries': 0,
                     'passes': 0, 'bits': 7, 'labels': 6, 'joinPairs': 3, 'formulaSize': 40},
            'trace': {'rules': {'constant extraction': 2}, 'explorationRules': {'offsets': 3, 'side cut': 0}}}


def compiled(program: str = 'corpus:A', quoted: str | None = None) -> dict:
    return {'program': program, 'size': {'N': '4'}, 'consts': {}, 'quoted': quoted, 'ladder': LADDER,
            'outcome': 'compiled', 'failed': False, 'report': report(),
            'files': {'N=4.qasm': 'q1', 'N=4.unitary.qasm': 'u1'}}


def refused(program: str = 'corpus:B') -> dict:
    return {'program': program, 'size': {'N': str(2 ** 40)}, 'consts': {}, 'quoted': None, 'ladder': [],
            'outcome': 'refused', 'kind': 'out of a resource: work',
            'message': 'cannot normalize: the work would pass 10000000 steps [out of a resource: work: used 10000000, '
                       'allowed 10000000]'}


def run(*records: dict) -> dict:
    return {'format': compare_builds.FORMAT, 'set': 'test', 'build': {'native': 'x.so', 'tree': '.'},
            'records': list(records)}


def base() -> dict:
    return run(compiled(), refused())


def by_verdict(old: dict, new: dict) -> dict[str, list]:
    out = {'worse': [], 'better': [], 'neither': [], 'not judged': []}
    for e in judge.judge(old, new):
        out[e.verdict].append(e)
    return out


def changed(change) -> dict:
    """The base run with `change` applied to its first record."""
    new = copy.deepcopy(base())
    change(new['records'][0])
    return new


def become(rec: dict, other: dict) -> None:
    """The record of the same program and size with another outcome: `other`'s fields, no report."""
    keep = {k: rec[k] for k in ('program', 'size', 'consts', 'quoted', 'ladder')}
    rec.clear()
    rec.update({**other, **keep})


def headline_of(rec: dict, mark: str) -> dict:
    return next(m for m in rec['report']['frontier'] if m['headline'] == mark)


def set_path(rec: dict, path: str, value) -> None:
    """Sets a dotted path; a number in it indexes a list."""
    *parents, last = path.split('.')
    node = rec
    for p in parents:
        node = node[int(p)] if p.isdigit() else node[p]
    node[int(last) if last.isdigit() else last] = value


def test_a_run_against_itself_gives_no_entry():
    assert judge.judge(base(), base()) == []
    assert judge.status([]) == 0


@pytest.mark.parametrize('stops', [
    {},
    {'explorationStopped': {'limit': 'exploration_nodes'}},
    {'explorationNotFinished': [EXPLORATION_ATTEMPT]},
    {'explorationStopped': {'limit': 'exploration_nodes'}, 'explorationNotFinished': [EXPLORATION_ATTEMPT]},
])
def test_previous_exploration_fields_are_recognized_as_renamed(stops):
    old = base()
    report = old['records'][0]['report']
    report['trace'][judge.LEGACY_EXPLORATION_RULES] = report['trace'].pop('explorationRules')
    report[judge.LEGACY_EXPLORATION_STOP] = bool(stops)
    new = changed(lambda r: r['report'].update(stops))
    # A separate archived stop is compared through its own matched record.
    old_stopped, new_stopped = compiled('corpus:guard'), compiled('corpus:guard')
    old_stopped['report']['trace'][judge.LEGACY_EXPLORATION_RULES] = old_stopped['report']['trace'].pop('explorationRules')
    old_stopped['report'][judge.LEGACY_EXPLORATION_STOP] = True
    new_stopped['report']['explorationStopped'] = {'limit': 'exploration_nodes'}
    old['records'].append(old_stopped)
    new['records'].append(new_stopped)
    entries = judge.judge(old, new)
    assert [(e.verdict, e.old, e.new) for e in entries] == [
        ('neither', f'report.{judge.LEGACY_EXPLORATION_STOP}', 'report.explorationStopped'),
        ('neither', f'report.trace.{judge.LEGACY_EXPLORATION_RULES}', 'report.trace.explorationRules'),
    ]

    new['records'][0]['report']['trace']['explorationRules']['offsets'] += 1
    assert any(e.field == 'report.trace.explorationRules.offsets' for e in judge.judge(old, new))

    report[judge.LEGACY_EXPLORATION_STOP] = not bool(stops)
    changes = {(e.verdict, e.field) for e in judge.judge(old, new) if e.verdict != 'neither'}
    if stops:
        fields = {'explorationStopped': 'report.explorationStopped.limit',
                  'explorationNotFinished': 'report.explorationNotFinished'}
        assert changes == {('worse', fields[stop]) for stop in stops}
    else:
        assert changes == {('better', 'report.explorationStopped')}


def test_archived_node_stop_and_unfinished_attempt_stay_distinct():
    old = base()
    old_report = old['records'][0]['report']
    old_report['trace'][judge.LEGACY_EXPLORATION_RULES] = old_report['trace'].pop('explorationRules')
    node_limit = {'limit': 'exploration_nodes'}
    old_report[judge.LEGACY_EXPLORATION_STOP] = node_limit
    old_report['explorationNotFinished'] = [EXPLORATION_ATTEMPT]
    new = changed(lambda r: r['report'].update(explorationStopped=node_limit,
                                              explorationNotFinished=[EXPLORATION_ATTEMPT]))
    entries = judge.judge(old, new)
    assert len(entries) == 2 and all(e.why == 'field renamed' for e in entries)

    del new['records'][0]['report']['explorationNotFinished']
    entries = [e for e in judge.judge(old, new) if e.why != 'field renamed']
    assert [(e.field, e.verdict) for e in entries] == [('report.explorationNotFinished', 'better')]

    old_report[judge.LEGACY_EXPLORATION_STOP] = False
    entries = [e for e in judge.judge(old, new) if e.why != 'field renamed']
    assert {(e.field, e.verdict) for e in entries} == {
        ('report.explorationStopped.limit', 'worse'), ('report.explorationNotFinished', 'better'),
    }


def test_an_attempt_cut_is_recognized_against_an_archive_with_no_stops():
    old = base()
    old_report = old['records'][0]['report']
    old_report['trace'][judge.LEGACY_EXPLORATION_RULES] = old_report['trace'].pop('explorationRules')
    old_report[judge.LEGACY_EXPLORATION_STOP] = False
    new = changed(lambda r: r['report'].update(explorationNotFinished=[EXPLORATION_ATTEMPT]))
    changes = [e for e in judge.judge(old, new) if e.why != 'field renamed']
    assert [(e.field, e.verdict) for e in changes] == [('report.explorationNotFinished', 'worse')]


@pytest.mark.parametrize('other_record', ['program', 'size', 'consts', 'unmatched'])
@pytest.mark.parametrize('graph_stop', ['absent', 'unchanged', 'gained'])
def test_an_archived_stop_keeps_other_records_scoped(other_record, graph_stop):
    before = compiled('corpus:complement')
    after = copy.deepcopy(before)
    old_report, new_report = before['report'], after['report']
    archived_stop = judge.LEGACY_EXPLORATION_STOP
    limit = {'limit': 'exploration_nodes'}
    old_report[archived_stop] = limit if graph_stop == 'unchanged' else False
    if graph_stop != 'absent':
        new_report['explorationStopped'] = limit
    attempt = {'attempt': 'offsets', 'reason': 'attempt_steps', 'advice': 'Raise attempt_steps to at least 17.'}
    new_report['explorationNotFinished'] = [attempt]
    witness = compiled('corpus:windows' if other_record in ('program', 'unmatched') else before['program'])
    if other_record == 'size':
        witness['size'] = witness['report']['targets'][0] = {'N': '8'}
    elif other_record == 'consts':
        witness['consts'] = {'c': '1'}
    matching_witness = copy.deepcopy(witness)
    witness['report'][archived_stop] = True
    matching_witness['report']['explorationStopped'] = limit
    old = run(before, witness)
    new = run(after) if other_record == 'unmatched' else run(after, matching_witness)

    for a, b, verdict in ((old, new, 'worse'), (new, old, 'better')):
        findings = {e.field: e for e in judge.judge(a, b)
                    if (e.program, e.size) == (before['program'], judge.size_text(before))}
        expected = {'report.explorationNotFinished': verdict}
        if graph_stop == 'gained':
            expected['report.explorationStopped.limit'] = verdict
        assert {field: entry.verdict for field, entry in findings.items()} == expected
        entry = findings['report.explorationNotFinished']
        assert (entry.new if verdict == 'worse' else entry.old) == json.dumps([attempt])


def weaken_all_lower_bounds(record):
    for point in record['report']['frontier']:
        point['lo'].update(expression=['1/2'], at=['1/2'], decimal=['0.500000000'], ball=['[0.5, 0.5]'])


# Each kind of change: what is changed in the first record, and the verdict and the field of the entry it must give.
WORSE = {
    'a compile that succeeded is refused': (lambda r: become(r, refused('corpus:A')), 'outcome'),
    'a compile that succeeded fails past the hang guard': (
        lambda r: become(r, {'outcome': 'failed', 'message': 'past the hang guard of 900 s'}), 'outcome'),
    "a headline's α up": (lambda r: set_path(headline_of(r, 'least α'), 'alpha.at.0', '1.600000000'),
                          'least α: alpha.at'),
    "a headline's α·(T + R) up": (
        lambda r: set_path(headline_of(r, 'least α·(T + R)'), 'alphaCost.at.0', '17.0'),
        'least α·(T + R): alphaCost.at'),
    'an efficient point lost': (lambda r: r['report']['frontier'].pop(1), 'frontier: a point lost'),
    "a written circuit's counts up": (lambda r: set_path(r, 'report.circuits.0.afterPasses.gates', 10),
                                      'afterPasses.gates'),
    'a written circuit lost': (lambda r: set_path(r, 'report.circuits.1.refusal', 'more than 2^20 gates'), 'refusal'),
    "a headline's own result no longer written, the next on its ladder written instead": (
        lambda r: (set_path(r, 'report.circuits.1.notWritten',
                            [{'realization': 'stars⟨2 members⟩', 'reason': 'more than 2^20 gates'}]),
                   set_path(r, 'report.circuits.1.writtenInstead',
                            {'realization': 'diagonal⟨constant⟩', 'alpha': '2.000000000'})), 'notWritten'),
    'a certificate lost (tight yes to unknown)': (
        lambda r: set_path(headline_of(r, 'least α'), 'verdicts.tight.verdict.0', 'unknown'),
        'least α: verdicts.tight.verdict'),
    "a certificate's lower bound down": (weaken_all_lower_bounds, 'report.lo.at'),
    'an exact count turned into a bound': (
        lambda r: set_path(headline_of(r, 'least α'), 'countsAre.0', 'upper bounds'), 'least α: countsAre'),
    'a count turned unknown': (lambda r: set_path(headline_of(r, 'least α'), 't.at.0', 'unknown'), 'least α: t.at'),
    'a count formula up': (lambda r: set_path(headline_of(r, 'least α'), 't.expression', '5 * w(N)'),
                           'least α: t.expression'),
    'a count formula turned into an opaque call': (
        lambda r: set_path(headline_of(r, 'least α'), 't.expression', 'cost_of_stars(N)'), 'least α: t.expression'),
    'work grown by more than a quarter': (lambda r: set_path(r, 'report.work.steps', 1300), 'work.steps'),
    'an obligation no longer proved': (
        lambda r: set_path(r, 'report.obligations.obligations.0.state', 'witnessed'), 'state'),
    'exploration stopped at its node limit': (
        lambda r: set_path(r, 'report.explorationStopped', {'limit': 'exploration_nodes'}), 'explorationStopped.limit'),
    'an exploration attempt cut short': (
        lambda r: set_path(r, 'report.explorationNotFinished', [EXPLORATION_ATTEMPT]), 'explorationNotFinished'),
    'a window attempt runs out of its steps': (
        lambda r: set_path(r, 'report.explorationNotFinished',
                           [{'attempt': 'windows', 'reason': 'attempt_steps', 'advice': 'Raise attempt_steps.'}]),
        'explorationNotFinished'),
    'a headline no longer efficient': (
        lambda r: set_path(headline_of(r, 'least α'), 'efficient', False), 'least α: efficient'),
    "a decided verdict on the matrix flipped": (
        lambda r: set_path(headline_of(r, 'least α'), 'verdicts.bounded.verdict.0', 'no'),
        'least α: verdicts.bounded.verdict'),
}
BETTER = {
    "a headline's α down": (lambda r: set_path(headline_of(r, 'least α'), 'alpha.at.0', '1.400000000'),
                            'least α: alpha.at'),
    "a written circuit's T down": (lambda r: set_path(r, 'report.circuits.0.afterPasses.t', 2), 'afterPasses.t'),
    'a point gained': (lambda r: r['report']['frontier'].append(
        member('fourier⟨2 terms⟩', None, '1.200000000', '20', '4', '7', '30')), 'frontier: a point gained'),
    'a count formula down': (lambda r: set_path(headline_of(r, 'least α'), 't.expression', '3 * w(N)'),
                             'least α: t.expression'),
    'work shrunk by more than a quarter': (lambda r: set_path(r, 'report.work.steps', 700), 'work.steps'),
}
NEITHER = {
    'a construction renamed, the same numbers': (
        lambda r: set_path(headline_of(r, 'least α'), 'realization', 'stars⟨2 terms⟩'), 'least α: realization'),
    "a circuit's bytes": (lambda r: r['files'].update({'N=4.qasm': 'q2'}), 'files.N=4.qasm'),
    'a counter': (lambda r: set_path(r, 'report.work.classes', 5), 'work.classes'),
    **{f'the counter {k}': (lambda r, k=k: set_path(r, f'report.work.{k}', 50), f'work.{k}')
       for k in ('labels', 'joinPairs', 'formulaSize', 'questionsAskedOfMath', 'questionsAnsweredFromMemory')},
    'work grown by less than a quarter': (lambda r: set_path(r, 'report.work.steps', 1200), 'work.steps'),
    'a warning': (lambda r: r['report']['warnings'].append({'code': 'fallback', 'message': 'per-value'}),
                  'warnings'),
    "an exploration rule's count": (lambda r: set_path(r, 'report.trace.explorationRules.offsets', 4), 'trace.explorationRules.offsets'),
    "a written circuit's angles": (lambda r: set_path(r, 'report.circuits.0.angles.sha256', 'a2'), 'angles.sha256'),
    'a guard of a path condition written another way': (
        lambda r: set_path(r, 'report.obligations.guards.1.guard', '[j != i]'),
        'obligation modulus (i - j) mod N: path'),
    'a formula written another way, the same values': (
        lambda r: set_path(headline_of(r, 'least α'), 't.expression', '4 * max(w(N) - tz(N) - 1, 0) + w(N) * 4'),
        'least α: t.expression'),
}


def check(change, verdict: str, field: str) -> None:
    found = by_verdict(base(), changed(change))
    assert any(field in e.field for e in found[verdict]), (verdict, field, found)
    if verdict != 'worse':
        assert not found['worse'], found['worse']
    assert not found['not judged'], found['not judged']


@pytest.mark.parametrize('name', sorted(WORSE))
def test_each_kind_of_worse_is_worse(name):
    check(*WORSE[name][0:1], 'worse', WORSE[name][1])


@pytest.mark.parametrize('name', sorted(BETTER))
def test_each_kind_of_better_is_better(name):
    check(*BETTER[name][0:1], 'better', BETTER[name][1])


@pytest.mark.parametrize('name', sorted(NEITHER))
def test_text_bytes_counters_and_names_are_neither(name):
    found = by_verdict(base(), changed(NEITHER[name][0]))
    assert any(NEITHER[name][1] in e.field for e in found['neither']), found
    assert not found['worse'] and not found['better'] and not found['not judged'], found


@pytest.mark.parametrize('name', ['a certificate lost (tight yes to unknown)', 'an exact count turned into a bound',
                                  'a compile that succeeded is refused', 'a written circuit lost',
                                  "a headline's own result no longer written, the next on its ladder written instead"])
def test_the_reverse_of_a_worse_change_is_better(name):
    change, field = WORSE[name]
    found = by_verdict(changed(change), base())
    assert any(field in e.field for e in found['better']), found
    assert not found['worse'], found['worse']


def test_a_refusal_turned_into_a_compiler_fault_is_worse():
    new = copy.deepcopy(base())
    new['records'][1].update(outcome='fault', message='error.internal: MARBLE found a compiler fault during pricing')
    found = by_verdict(base(), new)
    assert [e.field for e in found['worse']] == ['outcome'] and found['worse'][0].program == 'corpus:B'


def test_a_different_least_cost_headline_is_judged_by_its_cost():
    def different_cost_headline(rec):
        headline = headline_of(rec, 'least α·(T + R)')
        headline['realization'] = 'a different construction'
        headline['parts'] = ['a different construction']
        set_path(headline, 'alpha.decimal.0', '2.100000000')

    found = by_verdict(base(), changed(different_cost_headline))
    assert any(e.field == 'least α·(T + R): alpha.decimal' for e in found['neither']), found
    assert not any(e.field == 'least α·(T + R): alpha.decimal' for e in found['worse']), found['worse']


# Coverage in the published frontier's order: α, α·(T + R) and qubits are judged, an efficient point by an efficient
# one. T, R, gates and the count claim are reported, not judged: two points equal in every judged coordinate match each
# other (a matched member's own counts are compared as its fields). (covering, covered, whether the first covers the
# second)
CONSTANT = member('diagonal⟨constant⟩', None, '2.000000000', '4', '4', '5', '9')
UPPER_BOUNDS = {**member('x', None, '2.000000000', '4', '4', '5', '9'), 'countsAre': ['upper bounds']}
FRONTIER_ORDER = {
    'a T-for-R trade at a larger α·(T + R) is covered': (
        CONSTANT, member('x', None, '2.000000000', '2', '10', '6', '8'), True),
    'a smaller α at a larger α·(T + R) is not covered': (
        CONSTANT, member('x', None, '1.500000000', '40', '8', '9', '60'), False),
    'a larger α at a smaller α·(T + R) is not covered': (
        member('x', None, '2.500000000', '1', '1', '5', '9'), CONSTANT, False),
    'fewer qubits at the same α and α·(T + R) are not covered': (
        CONSTANT, member('x', None, '2.000000000', '4', '4', '4', '9'), False),
    'a full tie with other T, R and gates is matched both ways': (
        member('x', None, '2.000000000', '3', '5', '5', '20'), CONSTANT, True),
    'a full tie with other T, R and gates is matched both ways, reversed': (
        CONSTANT, member('x', None, '2.000000000', '3', '5', '5', '20'), True),
    'a full tie with a weaker count claim is matched (the claim is a field)': (UPPER_BOUNDS, CONSTANT, True),
    'an efficient point is not covered by one that is not': (
        member('x', None, '1.000000000', '1', '1', '1', '1', efficient=False), CONSTANT, False),
    'efficiency alone is an advantage': (
        CONSTANT, member('x', None, '2.000000000', '4', '4', '5', '9', efficient=False), True),
}


@pytest.mark.parametrize('name', sorted(FRONTIER_ORDER))
def test_coverage_is_judged_in_the_published_frontiers_order(name):
    covering, covered, expected = FRONTIER_ORDER[name]
    assert judge.beats(reports.normal_member(covering, 0), reports.normal_member(covered, 0)) is expected


def test_a_member_recorded_without_its_alpha_cost_keeps_the_default_models():
    """A member recorded before members carried α·(T + R) is judged at α·(T + R) from its exact values: one at α 1, cost
    2 and 5 qubits is not covered by one at cost 4 and 4 qubits; where α is not a number the reader decides, the
    comparison is undecided; where the member names another cost model, its α·cost cannot be rebuilt."""
    old = member('old non-headline', None, '1', '2', '0', '5', '6')
    old.pop('alphaCost')
    worse = member('new non-headline', None, '1', '4', '0', '4', '6')
    assert judge.beats(reports.normal_member(worse, 0), reports.normal_member(old, 0)) is False
    same = member('same', None, '1', '2', '0', '5', '6')
    assert judge.beats(reports.normal_member(same, 0), reports.normal_member(old, 0)) is True
    algebraic, plain = member('old', None, '1', '2', '0', '5', '6'), member('new', None, '1', '2', '0', '5', '6')
    algebraic['alpha']['at'], plain['alpha']['at'] = ['sqrt(alg[-2, 0, 1; 0])'], ['sqrt(2)']
    assert judge.beats(reports.normal_member(plain, 0), reports.normal_member(algebraic, 0)) is None
    modelled = {**copy.deepcopy(old), 'model': {'cost': {'at': ['7']}}}
    assert judge.beats(reports.normal_member(same, 0), reports.normal_member(modelled, 0)) is None


def test_a_loss_against_a_record_without_alpha_cost_is_reported():
    """α 2 at T + R = 5 is α·(T + R) 10; a new member at the same α, efficiency and qubits but α·(T + R) 12 loses it."""
    old, new = compiled(), compiled()
    p = old['report']['frontier'][2]
    p['realization'] = 'old nonheadline'
    p['alpha'] = {'at': ['2'], 'decimal': ['2']}
    p['t']['at'], p['r']['at'], p['qubits']['at'] = ['3'], ['2'], ['1']
    p['efficient'] = True
    del p['alphaCost']
    q = new['report']['frontier'][2]
    q['realization'] = 'different nonheadline'
    q['alpha'] = p['alpha']
    q['t']['at'], q['r']['at'], q['qubits']['at'] = ['4'], ['2'], ['1']
    q['efficient'] = True
    q['alphaCost'] = {'at': ['12'], 'decimal': ['12']}
    entries = judge.judge({'records': [old]}, {'records': [new]})
    assert judge.status(entries) == 1, [(e.verdict, e.field, e.why) for e in entries]
    assert any(e.field == 'frontier: a point lost' and 'old nonheadline' in e.old for e in entries)


def priced_member(route: str, alpha, t: int, r: int, qubits: int, *, alpha_cost=None, model_cost=None) -> dict:
    """A member at one size given by hand: its α·cost (`alpha_cost`) and its cost under its report's model
    (`model_cost`) only where given, as a record made before members carried them has neither."""
    m = {**judge.priced(alpha, t, r, qubits, True, alpha_cost), 'realization': route, 'headline': None,
         'gates': {'at': str(t + r)}}
    if model_cost is not None:
        m['model'] = {'cost': {'at': str(model_cost)}}
    return m


@pytest.mark.parametrize("magnitude", [40, 80, 100])
@pytest.mark.parametrize("side", ["lo", "hi"])
def test_a_certified_bound_weakened_below_its_preview_is_worse(side, magnitude):
    lower = Fraction(5, 4)
    higher = lower + Fraction(1, 2 ** magnitude)
    stronger, weaker = (higher, lower) if side == "lo" else (lower, higher)
    preview = "1.250000000" if side == "lo" else "1.250000001"
    point = {**priced_member("same", 2, 0, 0, 4, alpha_cost=0),
             "lo": {"at": "1", "decimal": "1.000000000"},
             "hi": {"at": "2", "decimal": "2.000000000"}}
    old, new = (one_record({**point, side: {"at": str(bound), "decimal": preview}})
                for bound in (stronger, weaker))
    entries = judge.judge(old, new)
    assert judge.status(entries) == 1, entries
    worse, = [entry for entry in entries if entry.verdict == "worse"]
    assert (worse.field, worse.old, worse.new) == (f"report.{side}.at", str(stronger), str(weaker))
    assert any(entry.verdict == "better" and entry.field == worse.field for entry in judge.judge(new, old))


@pytest.mark.parametrize("side, old_preview, new_preview", [
    ("lo", "1.250000000", "1.249999999"),
    ("hi", "1.250000000", "1.250000001"),
])
def test_equivalent_bound_values_ignore_preview_changes(side, old_preview, new_preview):
    point = priced_member("same", 2, 0, 0, 4, alpha_cost=0)
    old = one_record({**point, side: {"at": "5/4", "decimal": old_preview}})
    new = one_record({**point, side: {"at": "1.25", "decimal": new_preview}})
    entries = judge.judge(old, new)
    assert judge.status(entries) == 0
    assert all(entry.verdict == "neither" for entry in entries)


@pytest.mark.parametrize("side, stronger, weaker", [("lo", "3/2", "5/4"), ("hi", "5/4", "3/2")])
def test_the_bound_belongs_to_the_matrix_when_another_member_reports_it(side, stronger, weaker):
    first = priced_member("first", 2, 1, 0, 4, alpha_cost=2)
    second = priced_member("second", 1, 3, 0, 5, alpha_cost=3)
    claims = [{"at": value} for value in (stronger, weaker)]
    old = one_record({**first, side: claims[0]}, {**second, side: claims[1]})
    new = one_record({**first, side: claims[1]}, {**second, side: claims[0]})
    assert all(entry.verdict == "neither" for entry in judge.judge(old, new))


@pytest.mark.parametrize("side", ["lo", "hi"])
def test_undecidable_bound_strength_is_reported(side):
    point = priced_member("same", 2, 0, 0, 4, alpha_cost=0)
    old = one_record({**point, side: {"at": "opaque(1)", "decimal": "1.25"}})
    new = one_record({**point, side: {"at": "opaque(2)", "decimal": "1.25"}})
    entries = judge.judge(old, new)
    assert judge.status(entries) == 3
    assert any(entry.field == f"report.{side}.at" and entry.verdict == "not judged" for entry in entries)


def one_record(*members: dict, model: dict | None = None) -> dict:
    report = {'targets': [{}], 'frontier': list(members)}
    if model is not None:
        report['costModel'] = model
    return {'records': [{'program': 'p.mb', 'size': {}, 'outcome': 'compiled', 'report': report}]}


T_AT_25 = {'name': 't@1/256', 'epsilon': '1/256', 'measure': 'T + 25·R', 'rotationT': '25'}


@pytest.mark.parametrize('alpha, old_t, new_r', [(2, 4, 3), (Fraction(3, 2), 7, 6), (2 ** 100, 100, 99)])
def test_a_member_without_its_alpha_cost_under_a_report_level_model_is_never_priced_at_t_plus_r(alpha, old_t, new_r):
    """Under T + 25·R, T = old_t costs α·old_t and R = new_r costs α·25·new_r, a loss; read at α·(T + R) instead it
    would pass. A member that carries neither its α·cost nor its cost under the report's model is undecided, never
    the default model's, on either side."""
    old = one_record(priced_member('before', alpha, old_t, 0, 4), model=T_AT_25)
    new = one_record(priced_member('after', alpha, 0, new_r, 4, alpha_cost=alpha * 25 * new_r), model=T_AT_25)
    entries = judge.judge(old, new)
    assert judge.status(entries) != 0, entries
    assert any(e.field.startswith('frontier:') and e.verdict in ('worse', 'not judged') for e in entries), entries
    old = one_record(priced_member('before', alpha, old_t, 0, 4, alpha_cost=alpha * old_t), model=T_AT_25)
    new = one_record(priced_member('after', alpha, 0, new_r, 4), model=T_AT_25)
    assert judge.status(judge.judge(old, new)) != 0
    old = one_record(priced_member('before', alpha, old_t, 0, 4), model=T_AT_25)
    new = one_record(priced_member('after', alpha, 0, new_r, 4), model=T_AT_25)
    assert judge.status(judge.judge(old, new)) != 0


@pytest.mark.parametrize('alpha', [2, Fraction(3, 2), 2 ** 100])
def test_a_member_without_its_alpha_cost_is_rebuilt_from_its_cost_under_the_report_model(alpha):
    """A member that carries its cost under the report's model is priced exactly at α times it: T + 25·R = 4 against
    25·3 = 75 at the same α is a loss, against 4 a match."""
    old = one_record(priced_member('before', alpha, 4, 0, 4, model_cost=4), model=T_AT_25)
    lost = one_record(priced_member('after', alpha, 0, 3, 4, model_cost=75), model=T_AT_25)
    entries = judge.judge(old, lost)
    assert any(e.verdict == 'worse' and e.field == 'frontier: a point lost' for e in entries), entries
    kept = one_record(priced_member('after', alpha, 4, 0, 4, alpha_cost=alpha * 4), model=T_AT_25)
    assert not any(e.field.startswith('frontier:') for e in judge.judge(old, kept))


def test_a_legacy_non_headline_beside_a_headline_under_a_named_model_is_not_priced_at_t_plus_r():
    """A headline and a non-headline at α 1 under t@1/16: the old non-headline, recorded without its α·cost, has T 1
    and R 7, which at α·(T + R) = 8 the new one (α·cost 4) would beat; its cost under the model is not recorded."""
    headline = {**priced_member('headline', 1, 0, 1, 8, alpha_cost=0), 'headline': 'both'}
    model = {'name': 't@1/16'}
    old = one_record(headline, priced_member('old route', 1, 1, 7, 4), model=model)
    new = one_record(headline, priced_member('new route', 1, 4, 0, 4, alpha_cost=4), model=model)
    assert judge.status(judge.judge(old, new)) != 0
    explicit = one_record(headline, priced_member('old route', 1, 1, 7, 4, alpha_cost=1), model=model)
    assert judge.status(judge.judge(explicit, new)) == 1


def test_alpha_costs_under_two_cost_models_are_not_compared():
    """The same member priced under t+r in one run and under T + 25·R in the other: its α·cost is no number the other
    run's can be ordered against, at the headline or in the frontier."""
    old = one_record({**priced_member('route', 2, 4, 1, 4, alpha_cost=10), 'headline': 'both'})
    new = one_record({**priced_member('route', 2, 4, 1, 4, alpha_cost=58), 'headline': 'both'}, model=T_AT_25)
    entries = judge.judge(old, new)
    assert not any(e.verdict in ('worse', 'better') and 'alphaCost' in e.field for e in entries), entries
    assert any(e.verdict == 'not judged' and e.field == 'both: alphaCost.at' for e in entries), entries
    assert any(e.verdict == 'not judged' and e.field == 'frontier: coverage undecided' for e in entries), entries


@pytest.mark.parametrize('magnitude', [40, 80, 100])
def test_a_certificate_contradiction_below_the_previews_is_found(magnitude):
    """Bounds pinning σ₁ = 1 exactly, then a lower bound 1 + 2^-k whose decimal, rounded down, prints as 1 again: the
    new report's own bounds cross, found from their exact values."""
    exact_one = {'at': '1', 'decimal': '1.000000000', 'validFrom': {}}
    before = {**priced_member('same', 2, 0, 0, 4, alpha_cost=0), 'lo': exact_one, 'hi': exact_one}
    after = {**before, 'lo': {**exact_one, 'at': str(1 + Fraction(1, 2 ** magnitude))}}
    entries = judge.judge(one_record(before), one_record(after))
    assert any(e.field == 'report.soundness' and e.verdict == 'worse' for e in entries), entries
    assert not any(e.field == 'report.soundness' for e in judge.judge(one_record(before), one_record(before)))


@pytest.mark.parametrize('magnitude', [40, 80, 100])
def test_a_certified_bound_against_the_other_reports_exact_sigma_is_read_exactly(magnitude):
    """The old report pins σ₁ = 1; a new upper bound 1 - 2^-k, rounded up to 1 in its decimal, lies below it."""
    exact_one = {'at': '1', 'decimal': '1.000000000', 'validFrom': {}}
    before = {**priced_member('same', 2, 0, 0, 4, alpha_cost=0), 'lo': exact_one, 'hi': exact_one}
    after = {**before, 'lo': {'at': '1/2', 'decimal': '0.5000000000', 'validFrom': {}},
             'hi': {**exact_one, 'at': str(1 - Fraction(1, 2 ** magnitude))}}
    entries = judge.judge(one_record(before), one_record(after))
    finding = next(e for e in entries if e.field == 'report.soundness')
    assert finding.verdict == 'worse' and 'below σ₁ = 1' in finding.why, finding


def test_a_point_another_covers_leaves_without_a_loss_and_returns_without_a_gain():
    """A member that trades T for R at a larger α·(T + R) than another member is no point of the published frontier:
    its absence is no loss, and its presence no gain."""
    def with_trade(rec):
        rec['report']['frontier'].append(member('fourier⟨2 terms⟩', None, '2.000000000', '2', '10', '6', '8'))

    for old, new in ((changed(with_trade), base()), (base(), changed(with_trade))):
        found = by_verdict(old, new)
        assert not found['worse'], found['worse']
        assert not any(e.field.startswith('frontier:') for verdict in found.values() for e in verdict), found


def test_each_entry_names_the_program_the_size_the_field_and_both_values():
    found = by_verdict(base(), changed(WORSE["a headline's α up"][0]))
    entry = next(e for e in found['worse'] if e.field == 'least α: alpha.at')
    assert (entry.program, entry.size, entry.old, entry.new) == ('corpus:A', 'N = 4', '1.500000000', '1.600000000')
    assert entry.why


def test_a_number_the_paper_quotes_is_worse_when_it_changes_either_way():
    """The paper guard's rules: a quoted circuit must keep its bytes, and every quoted row its headlines' α and
    verdicts; a better value is a changed quoted number too."""
    old = run(compiled(quoted='circuits'))
    new = copy.deepcopy(old)
    new['records'][0]['files']['N=4.qasm'] = 'q2'
    assert any('files.N=4.qasm' in e.field and 'paper' in e.why for e in by_verdict(old, new)['worse'])
    old = run(compiled(quoted='alpha and verdicts'))
    new = copy.deepcopy(old)
    set_path(headline_of(new['records'][0], 'least α'), 'alpha.decimal.0', '1.400000000')
    found = by_verdict(old, new)
    assert any(e.field == 'least α: alpha.decimal' and 'paper' in e.why for e in found['worse'])
    assert not any(e.field == 'least α: alpha.decimal' for e in found['better'])


def test_an_explained_difference_is_listed_as_explained_and_a_row_that_no_longer_shows_fails():
    """tools/compare_builds/explained.tsv's rows, against the old build's commit: an entry a row names is explained
    (with the row's reason), never worse; a row of this base that names nothing is not judged; another base's row is
    not read."""
    old = base() | {'build': {'commit': 'abc123'}}
    new = changed(WORSE["a headline's α up"][0])
    row = {'base': 'abc', 'program': 'corpus:A', 'size': 'N = 4', 'field': 'least α: alpha.at',
           'old': '1.500000000', 'new': '1.600000000', 'reason': 'a fix of the norm (commit 0123abcd)'}
    entries = judge.judge(old, new, [row])
    reasons = [e.why.split(' (was')[0] for e in entries if e.verdict == 'explained']
    assert reasons == ['a fix of the norm (commit 0123abcd)']
    assert not any(e.field == 'least α: alpha.at' for e in entries if e.verdict == 'worse')
    gone = judge.judge(old, base(), [row])
    assert [e.verdict for e in gone] == ['not judged'] and judge.status(gone) == 3
    assert judge.judge(old, base(), [{**row, 'base': 'fff'}]) == []
    wildcard = judge.judge(old, new, [{**row, 'size': '*'}])
    assert any(e.verdict == 'explained' for e in wildcard)


def test_an_old_alpha_below_the_new_certified_lower_bound_is_said_unsound():
    """An α below σ₁ is no block encoding's: where the old α lies below the new report's certified lower bound, the
    entry says so (and stays worse: the new bound could be the wrong one)."""
    old = base()
    frontier = old['records'][0]['report']['frontier']
    frontier[2]['hi'] = copy.deepcopy(frontier[0]['hi'])
    new = copy.deepcopy(old)
    set_path(headline_of(old['records'][0], 'least α'), 'alpha.at.0', '1.300000000')
    set_path(headline_of(new['records'][0], 'least α'), 'lo.decimal.0', '1.500000000')
    found = by_verdict(old, new)
    entry = next(e for e in found['worse'] if e.field == 'least α: alpha.at')
    assert 'below the new certified lower bound' in entry.why and '1.5' in entry.why, entry
    assert all('below' not in e.why for e in by_verdict(base(), changed(WORSE["a headline's α up"][0]))['worse'])


def test_a_field_the_tool_does_not_know_is_reported_never_ignored():
    for where in ('report', 'frontier member', 'circuit'):
        old, new = base(), base()
        for r, value in ((old['records'][0], 1), (new['records'][0], 2)):
            target = {'report': r['report'], 'frontier member': r['report']['frontier'][0],
                      'circuit': r['report']['circuits'][0]}[where]
            target['sparkle'] = value
        found = by_verdict(old, new)
        assert any('sparkle' in e.field for e in found['not judged']), (where, found)
        assert judge.status(judge.judge(old, new)) == 3
        # equal on both sides it is still reported: nobody has said how to judge it
        assert any('sparkle' in e.field for e in by_verdict(new, new)['not judged']), where


def tight_claims_earlier(rec: dict, constant: str) -> None:
    """The least α headline's tight verdict with an earlier claim at the record's one size (`verdicts.tight.also`:
    the proofs earned before a cut witness search completed on retry)."""
    set_path(headline_of(rec, 'least α'), 'verdicts.tight.also', [[{'constant': constant, 'from': {'N': '8'}}]])


def test_earlier_tight_claims_have_their_rule():
    """`verdicts.tight.also` is judged, not reported as unknown: equal in both runs it gives no entry; a claim that
    changes beside the verdict and its constant, which are judged, is a change neither better nor worse."""
    old, new = base(), base()
    tight_claims_earlier(old['records'][0], '3/2')
    tight_claims_earlier(new['records'][0], '3/2')
    assert judge.judge(old, new) == []
    changed_claim = copy.deepcopy(old)
    tight_claims_earlier(changed_claim['records'][0], '5/2')
    found = by_verdict(old, changed_claim)
    assert any(e.field.endswith('verdicts.tight.also') for e in found['neither']), found
    assert not found['worse'] and not found['better'] and not found['not judged'], found


def test_a_record_only_one_run_has_is_reported():
    found = by_verdict(base(), run(compiled()))
    assert [e.program for e in found['not judged']] == ['corpus:B']


def main_layout(rec: dict) -> dict:
    """The record as the old build reports it: one value per verdict (not a list per size), the counts' claim as the
    Boolean `exact`, selectionExhaustive, no leastRequestedSizes and no circuit's normalizedError."""
    rec = copy.deepcopy(rec)
    rep = rec['report']
    del rep['leastRequestedSizes'], rep['selectionNotFinished']
    rep['selectionExhaustive'] = True
    for m in rep['frontier']:
        m['exact'] = m.pop('countsAre')[0] == 'exact'
        tight, bounded = m['verdicts']['tight'], m['verdicts']['bounded']
        for v in (tight, bounded):
            for k in list(v):
                v[k] = v[k][0]
        tight['from'] = {}
    for c in rep['circuits']:
        del c['normalizedError']
    return rec


def test_a_field_one_build_lacks_is_reported_once_and_the_rest_compares_across_layouts():
    old = run(main_layout(compiled()), main_layout(compiled('corpus:C')), refused())
    new = run(compiled(), compiled('corpus:C'), refused())
    found = by_verdict(old, new)
    assert not found['worse'] and not found['better'] and not found['not judged'], found
    fields = sorted(e.field for e in found['neither'])
    assert fields == sorted(['report.circuits[].normalizedError.doubles', 'report.circuits[].normalizedError.printed',
                             'report.frontier[].verdicts.tight.from', 'report.leastRequestedSizes.*',
                             'report.selectionExhaustive', 'report.selectionNotFinished']), fields
    # and a real change still shows across the layouts
    set_path(headline_of(new['records'][0], 'least α'), 'countsAre.0', 'upper bounds')
    assert any(e.field == 'least α: countsAre' for e in by_verdict(old, new)['worse'])


def before_the_guards_table(rec: dict) -> dict:
    """The record as a build before the guards table reports it: each obligation's path listed in full,
    outermost guard first."""
    rec = copy.deepcopy(rec)
    obligations = rec['report']['obligations']
    guards = obligations.pop('guards')
    for o in obligations['obligations']:
        path, at = [], o['path']
        while at is not None:
            path.insert(0, guards[at]['guard'])
            at = guards[at]['within']
        o['path'] = path
    return rec


def test_a_path_condition_is_read_in_full_from_the_guards_table():
    """An obligation's path is the guard it names and every guard that one sits within: compared in full, so a table
    that lists the same paths in another order changes only the table, and a recording made before the table, which
    listed each path in full, compares equal to it; the table itself is a field only the new build has."""
    def reorder(r):
        obligations = r['report']['obligations']
        obligations['guards'] = [{'guard': '[N >= 3]', 'within': None}, {'guard': '[N >= 2]', 'within': None},
                                 {'guard': '[i != j]', 'within': 1}]
        obligations['obligations'][0]['path'], obligations['obligations'][1]['path'] = 2, 0
    reordered = changed(reorder)
    found = by_verdict(base(), reordered)
    assert [e.field for e in found['neither']] == ['report.obligations.guards'], found
    assert not found['worse'] and not found['better'] and not found['not judged'], found

    old = run(before_the_guards_table(compiled()), refused())
    assert old['records'][0]['report']['obligations']['obligations'][0]['path'] == ['[N >= 2]', '[i != j]']
    found = by_verdict(old, base())
    assert [(e.program, e.field, e.old, e.new) for e in found['neither']] == [
        ('-', 'report.obligations.guards', 'absent', 'present')], found
    assert not found['worse'] and not found['better'] and not found['not judged'], found
    # a path that differs still shows, as the obligation's
    shorter = changed(lambda r: set_path(r, 'report.obligations.obligations.0.path', 0))
    entries = [e for e in by_verdict(old, shorter)['neither'] if e.program != '-']
    assert [(e.field, e.old, e.new) for e in entries] == [
        ('obligation modulus (i - j) mod N: path', '["[N >= 2]", "[i != j]"]', '["[N >= 2]"]')], entries


def test_seconds_are_never_compared():
    new = copy.deepcopy(base())
    new['records'][0]['seconds'] = 99.0
    old = copy.deepcopy(base())
    old['records'][0]['seconds'] = 1.0
    assert judge.judge(old, new) == []


def test_the_same_change_at_several_sizes_is_one_entry():
    def at(n: str) -> dict:
        rec = compiled()
        rec['size'] = {'N': n}
        rec['report']['targets'] = [rec['size']]
        return rec
    old = run(at('4'), at('5'))
    new = copy.deepcopy(old)
    for rec in new['records']:
        set_path(headline_of(rec, 'least α'), 'realization', 'stars⟨2 terms⟩')
    entries = [e for e in judge.judge(old, new) if e.field == 'least α: realization']
    assert len(entries) == 1 and entries[0].size == 'N = 4; N = 5', entries


def test_the_exit_status(tmp_path):
    paths = {}
    for name, value in (('base', base()), ('worse', changed(WORSE["a headline's α up"][0])),
                        ('better', changed(BETTER["a headline's α down"][0]))):
        paths[name] = tmp_path / f'{name}.json'
        paths[name].write_text(json.dumps(value))
    assert compare_builds.main(['diff', str(paths['base']), str(paths['base'])]) == 0
    assert compare_builds.main(['diff', str(paths['base']), str(paths['worse'])]) == 1
    assert compare_builds.main(['diff', str(paths['base']), str(paths['better'])]) == 0


def test_a_closed_form_is_told_from_an_opaque_call():
    assert formula.closed(T_FORMULA) and formula.closed('2^(2 * w(N)) + popcount(N) * positive(n - 1) / 2')
    assert not formula.closed('cost_of_stars(N)')
    assert not formula.closed('4 * max|u_3|')  # a value found by lowering: no closed form
    assert not formula.closed(None) and not formula.closed('unknown')


def test_a_formula_with_named_shared_parts_is_read_as_its_tree():
    """The report prints a formula whose parts are shared with each part written once and named (math's
    readable_text): the comparison reads it as the tree it names, closed where every part is, and of the tree's value,
    so that a change of spelling alone is neither worse nor better."""
    tree = '(w(N) + 1) * (w(N) + 1) + popcount(N) * (w(N) + 1)'
    shared = '#2 * #2 + popcount(N) * #2 (#1 = w(N)) (#2 = #1 + 1)'
    assert formula.closed(shared) and not formula.closed('#2 * 2 (#1 = cost_of_stars(N)) (#2 = #1 + 1)')
    for size in (1, 12, 2 ** 100 + 3):
        assert formula.value(shared, {'N': size}) == formula.value(tree, {'N': size})
    assert compare_builds_rules.count_formula(tree, shared, {'points': [({'N': 12}, {'N': 12})]})[0] == 'neither'


def test_a_count_formula_is_evaluated_exactly():
    assert formula.value('w(N)', {'N': 2 ** 100}) == 100
    assert formula.value('w(N)', {'N': 2 ** 100 + 1}) == 101
    assert formula.value('2^n - tz(N) + popcount(N)', {'n': 3, 'N': 12}) == 8
    assert formula.value('positive(-1 + popcount(N)) + mod(-1, N) + max(0, 2, 1) + abs(-3)', {'N': 5}) == 10
    assert formula.value('1/2 * N', {'N': 3}) == formula.Fraction(3, 2)
    with pytest.raises(formula.NotEvaluated):
        formula.value('2^N', {'N': 2 ** 100})  # past what an exact evaluation may build
    with pytest.raises(formula.NotEvaluated):
        formula.value('exp(N)', {'N': 1})  # not a count's function


@pytest.mark.parametrize('text', ['(1/2)^N', '(-1/2)^N', '(3/4)^(2 * N)', '(1/3)^N', 'max(1/2, (1/2)^(N + 1))',
                                  '2^(-N)', '(1/2)^(-N)', '3^N', '(1/2)^65536'])
def test_a_power_too_large_to_build_is_refused_before_it_is_built(text):
    """Whatever the base (above 1, or a fraction below 1 whose denominator grows the same way), a power of more bits
    than an evaluation may build is refused by its size, read from the base and the exponent: the refusal names the
    power, not a number already built."""
    with pytest.raises(formula.NotEvaluated, match='a power of more than'):
        formula.value(text, {'N': 2 ** 20})


def test_a_power_that_stays_small_is_evaluated_at_any_exponent():
    assert formula.value('(1/2)^10', {}) == formula.Fraction(1, 1024)
    assert formula.value('(1/2)^65535', {}).denominator.bit_length() == 65536  # the largest number built
    assert formula.value('1^N + (-1)^N + 0^N + (-1)^(N + 1)', {'N': 2 ** 100}) == 1
    assert formula.value('N * max(1/2, (1/2)^(n^2 - 2 * n + 1))', {'N': 2 ** 100, 'n': 3}) == 2 ** 99


def test_the_quick_set_is_data_naming_programs_that_exist_and_what_each_covers():
    data = sets.load('quick')
    assert data['programs'], data
    for p in data['programs']:
        assert p['covers'], p
        assert p.get('source') or (ROOT / p['file']).is_file(), p
        assert p['sizes'] and all(isinstance(s, dict) for s in p['sizes']), p


def test_the_full_set_names_parts_the_tool_knows():
    data = sets.load('full')
    assert set(data['parts']) <= set(sets.PARTS) and 'paper' in data['parts'], data


def test_the_paper_part_marks_what_the_paper_quotes():
    jobs = sets.resolve({'parts': ['paper']})
    quoted = {j['quoted'] for j in jobs}
    assert quoted == {'circuits', 'alpha and verdicts'}, quoted
    assert len({j['name'] for j in jobs}) == len(jobs)


@pytest.mark.parametrize('exploration_field', ['explorationRules', judge.LEGACY_EXPLORATION_RULES])
def test_coverage_names_what_a_run_does_not_exercise(exploration_field):
    rec = compiled()
    rec['report']['trace'] = {'rules': {'entry sum': 1}, exploration_field: {'offsets': 2, 'windows': 0}}
    found = compare_builds.coverage(run(rec, refused()) | {'build': {
        'rules': ['entry sum', 'side cut'], exploration_field: ['offsets', 'windows'],
        'constructions': ['diagonal', 'stars', 'fourier']}})
    assert found['rules'] == ['side cut'] and found['explorationRules'] == ['windows']
    assert found['constructions'] == ['fourier']
    assert 'out of a resource' not in found['refusals']


def test_a_size_that_hangs_is_failed_and_the_sizes_after_it_still_run(monkeypatch):
    """The hang guard is per size: the size that hung is recorded failed, and a new worker runs the sizes after it."""
    calls = []

    def worker(tree, native, args, stdin, seconds):
        sizes = [s['N'] for s in json.loads(stdin)['sizes']]
        calls.append(sizes)
        if sizes[0] == '1':  # prints its first size, then hangs at its second
            return [{'index': 0, 'outcome': 'compiled'}], f'past the hang guard of {seconds} s'
        return [{'index': k, 'outcome': 'compiled'} for k in range(len(sizes))], ''
    monkeypatch.setattr(compare_builds, 'worker', worker)
    job = {'name': 'p', 'file': None, 'source': 'x', 'sizes': [{'N': '1'}, {'N': '2'}, {'N': '3'}], 'consts': {},
           'quoted': None}
    records = compare_builds.run_job(job, ROOT, ROOT)
    assert calls == [['1', '2', '3'], ['3']]
    assert [r['outcome'] for r in records] == ['compiled', 'failed', 'compiled']
    assert 'hang guard' in records[1]['message'] and records[2]['size'] == {'N': '3'}


def test_a_real_run_through_the_build_under_test_against_itself_is_empty(tmp_path):
    """One program compiled at one size and one refused, through this checkout's front end and the extension the
    tests load (MARBLE_NATIVE's, else the installed one), twice: the two runs agree on everything."""
    from marble_quantum import _native
    native = os.path.realpath(os.environ.get('MARBLE_NATIVE') or _native.__file__)
    program = {'parts': [], 'programs': [
        {'name': 'corpus:L05', 'file': 'tests/programs/corpus/L05.mb', 'sizes': [{'N': 4}], 'consts': {},
         'covers': ['test']},
        {'name': 'refused', 'source': 'param n >= 1\n[| [i == j] * 2^(2^i) | i, j : Qubits n |]\n',
         'sizes': [{'n': 40}], 'consts': {}, 'covers': ['test']}]}
    (tmp_path / 'set.json').write_text(json.dumps(program))
    outs = []
    for k in range(2):
        outs.append(tmp_path / f'run{k}.json')
        assert compare_builds.main(['run', str(tmp_path / 'set.json'), '-o', str(outs[-1]), '--native', native,
                                    '--jobs', '1']) == 0
    records = json.loads(outs[0].read_text())['records']
    assert [r['outcome'] for r in records][0] == 'compiled' and records[0]['files'], records
    ledger = tmp_path / 'explained.tsv'
    ledger.write_text('base\tprogram\tsize\tfield\told\tnew\treason\n')
    assert compare_builds.main(['diff', str(outs[0]), str(outs[1]), '--explained', str(ledger)]) == 0
    assert judge.judge(*(json.loads(o.read_text()) for o in outs)) == []


def test_the_command_runs_with_marble_native_set_in_its_environment(tmp_path):
    """The repository's own scripts export MARBLE_NATIVE (the tests' way to name a build). The command names its
    builds itself (--native, --tree), so a caller's MARBLE_NATIVE must change nothing: run as a command on a named set
    (whose sizes it reads through the front end) with MARBLE_NATIVE set, it compiles the program and ends well. It used
    to load a second copy of the extension into its own process and abort."""
    import subprocess
    from marble_quantum import _native
    native = os.path.realpath(os.environ.get('MARBLE_NATIVE') or _native.__file__)
    res = subprocess.run([sys.executable, str(ROOT / 'tools' / 'compare_builds.py'), 'run', 'quick', '--only',
                          'corpus:L05', '-o', str(tmp_path / 'run.json'), '--native', native, '--jobs', '1'],
                         env={**os.environ, 'MARBLE_NATIVE': native}, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    outcomes = [r['outcome'] for r in json.loads((tmp_path / 'run.json').read_text())['records']]
    assert outcomes and set(outcomes) == {'compiled'}, outcomes


def test_a_relative_output_folder_reaches_the_workers_as_the_folder_it_names(tmp_path, monkeypatch):
    """The workers run in this checkout's root, so a relative -o given from elsewhere must reach them resolved: the
    pull-request workflow runs the comparison from the folder above both trees, and its worker looked for the copied
    extension under head/head/."""
    native = tmp_path / 'native.so'
    native.write_bytes(b'not an extension: the worker is a stand-in')
    seen = []

    def stand_in(tree, native, args, stdin, seconds):
        seen.append(native)
        return [{'version': 'stand-in'}], ''

    monkeypatch.setattr(compare_builds, 'worker', stand_in)
    monkeypatch.chdir(tmp_path)
    compare_builds.run({}, Path('out/old.json'), native, tmp_path, 1, '')
    assert seen == [(tmp_path / 'out' / 'old.so').resolve()]
    assert (tmp_path / 'out' / 'old.json').is_file()


def test_a_build_compared_with_itself_has_nothing_to_judge():
    """One exact expression is one value even where the engine cannot order it (an algebraic number): comparing a
    build with itself must find nothing, else every pull request's comparison fails for nothing (34 such values in the
    quick set, among them this one)."""
    from exact_prices import order
    value = 'sqrt(alg[-480491, -129060, -19440, 58320; 0])'
    assert order(value, value) == 0
    old = run(compiled())
    rec = old['records'][0]
    for m in rec['report']['frontier']:
        m['alpha'] = {'expression': value, 'at': [value], 'decimal': ['755.2']}
    assert not any(by_verdict(old, copy.deepcopy(old)).values())
