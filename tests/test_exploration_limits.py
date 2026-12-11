"""Exploration can stop at its graph bound or leave an individual attempt unfinished."""
import itertools
import json

import pytest

import frontier_soundness as F
import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir
from compare_builds_judge import beats
from compare_builds_reports import normal_member, point as member_numbers
from test_common_scale import LAPLACIAN
from simulated import EXPLORATION_SIDES

SIDES = 'param N >= 2\n[| (i * i + 1) * (j + 1) * (i + j) | i, j : Range N |]'
MERGING = ('param N >= 1\ndef I = [| [i == j] | i, j : Range N |]\n'
           'I kron [| i + j + 1 | i, j : Range 2 |] + I kron [| i - j + 2 | i, j : Range 2 |]')
WINDOWS = 'param n >= 1\n[| [i == (j + 1) mod 2^n] + [i == (j - 1) mod 2^n] | i, j : Qubits n |]'
COMPLEMENT_AND_SCALE = ('param N >= 2\n[| [i != j] | i, j : Range N |] + '
                        '[| 2 * [i == j] - [i == j + 1] - [j == i + 1] | i, j : Range N |]')
WINDOWS_AND_SCALE = ('param n >= 1\n[| [i == (j + 3) mod 2^n] - 2 * [i == (j - 3) mod 2^n] | i, j : Qubits n |] + '
                     '[| 2 * [i == j] - [i == j + 1] - [j == i + 1] | i, j : Qubits n |]')


def compiled(program, point, budget=None, without=()):
    text, _, diagnostics, failed = compiler.compile(
        core_mlir.program(program), {name: [str(size)] for name, size in point.items()}, {},
        False, False, False, budget=budget, without_rules=list(without))
    assert not failed, diagnostics
    report = json.loads(text)
    assert report['frontier'], diagnostics
    return report


def by_stage(counts):
    totals = {}
    for rule, count in counts.items():
        stage = EXPLORATION_SIDES if rule in EXPLORATION_SIDES else rule
        totals[stage] = totals.get(stage, 0) + count
    return totals


@pytest.mark.parametrize('rule,source,point', [
    (EXPLORATION_SIDES, SIDES, {'N': 4}),
    ('merging', MERGING, {'N': 3}),
    ('common scale', LAPLACIAN, {'N': 4}),
    ('windows', WINDOWS, {'n': 2}),
    ('bracket complement', COMPLEMENT_AND_SCALE, {'N': 3}),
    ('windows', WINDOWS_AND_SCALE, {'n': 2}),
])
def test_one_graph_bound_keeps_a_sound_frontier(rule, source, point):
    program = marble.check_source(source)
    full = compiled(program, point)
    counts = full['trace']['explorationRules']
    totals = by_stage(counts)
    assert totals[rule] > 1
    total = sum(totals.values())
    previous_counts = dict.fromkeys(counts, 0)
    previous = [normal_member(member, 0) for member in compiled(program, point, without=counts)['frontier']]
    simulation_limits = {0, 1, total - 1, total, total + 1}
    for limit in range(total + 2):
        budget = math.Budget(exploration_nodes=limit)
        report = compiled(program, point, budget)
        observed_counts = report['trace']['explorationRules']
        assert list(observed_counts) == list(counts)
        assert sum(observed_counts.values()) == min(limit, total)
        for name in counts:
            assert previous_counts[name] <= observed_counts[name] <= counts[name], (limit, name)
        # The first two nodes from the named rule's stage can arrive in
        # different rounds. Simulate at each of the two actual boundaries.
        previous_rule_nodes = by_stage(previous_counts)[rule]
        rule_nodes = by_stage(observed_counts)[rule]
        check_rule = previous_rule_nodes < rule_nodes <= 2
        previous_counts = observed_counts
        if limit <= total:
            assert report['explorationStopped'] == {'limit': 'exploration_nodes'}
        else:
            assert 'explorationStopped' not in report
        assert not report.get('explorationNotFinished')
        frontier = [normal_member(member, 0) for member in report['frontier']]
        for member in frontier:
            assert all(number is not None for number in member_numbers(member)), (limit, member)
        for member in previous:
            assert any(beats(other, member) for other in frontier), (limit, member, frontier)
        if check_rule or limit in simulation_limits:
            observed = F.check_at(program, point, {}, budget=budget)
            assert observed.status == 'compiled' and not observed.findings, observed
            assert observed.compared == observed.members == len(report['frontier']), observed
        previous = frontier


@pytest.mark.parametrize('source,point,rule,knob', [
    (COMPLEMENT_AND_SCALE, {'N': 3}, 'offsets', 'attempt_steps'),
    (WINDOWS_AND_SCALE, {'n': 2}, 'windows', 'attempt_steps'),
])
def test_one_attempt_cut_leaves_exploration_running(source, point, rule, knob):
    program = marble.check_source(source)
    full = compiled(program, point)
    counts = full['trace']['explorationRules']
    following = 'common scale'
    assert counts[following] > 0
    for limit in itertools.count():  # up to the first allowance at which no attempt stops
        budget = math.Budget(**{knob: limit})
        cut = compiled(program, point, budget)
        assert 'explorationStopped' not in cut
        stops = cut.get('explorationNotFinished', [])
        if not stops:
            pytest.fail(f'{knob}: no allowance up to {limit} cut {rule} while {following} still completed')
        did_cut = any(a['attempt'] == rule and a['reason'] == knob and knob in a['advice'] for a in stops)
        observed_counts = cut['trace']['explorationRules']
        if did_cut and observed_counts[rule] < counts[rule] and observed_counts[following] == counts[following]:
            observed = F.check_at(program, point, {}, budget=budget)
            assert observed.status == 'compiled' and not observed.findings, observed
            break


def test_independent_attempts_each_report_their_cut():
    """With no steps for an attempt, every rule whose attempts cost a step is cut, each reported on its own."""
    point = {'N': 3}
    program = marble.check_source(COMPLEMENT_AND_SCALE)
    full = compiled(program, point)['trace']['explorationRules']
    budget = math.Budget(attempt_steps=0)
    cut = compiled(program, point, budget)
    assert 'explorationStopped' not in cut
    reported = {a['attempt'] for a in cut['explorationNotFinished']
                if a['reason'] == 'attempt_steps' and 'attempt_steps' in a['advice']}
    fewer = {rule for rule, count in cut['trace']['explorationRules'].items() if count < full[rule]}
    assert 'offsets' in fewer and len(reported) >= 2, (fewer, cut['explorationNotFinished'])
    assert fewer <= reported, (fewer, reported)
    observed = F.check_at(program, point, {}, budget=budget)
    assert observed.status == 'compiled' and not observed.findings, observed


def test_exploration_and_reduction_share_the_compilation_work():
    program = marble.check_source(SIDES)
    point = {'N': 4}
    # Certificate work has its own allowance and is included in the reported total.
    without_certificate = math.Budget(certificate_steps_per_size=0)
    full = compiled(program, point, without_certificate)
    excluded = full['trace']['explorationRules']
    without = compiled(program, point, without_certificate, without=excluded)
    ordinary_work = without['work']['steps']
    explored_work = full['work']['steps']
    assert explored_work > ordinary_work
    budget = math.Budget(compilation_steps=(ordinary_work + explored_work) // 2, certificate_steps_per_size=0)
    assert compiled(program, point, budget, without=excluded)['frontier'] == without['frontier']
    try:
        explored = compiled(program, point, budget)
    except compiler.CompilerError as error:
        assert 'compilation_steps' in str(error), error
    else:
        assert any('compilation_steps' in warning['message'] for warning in explored['warnings'])
