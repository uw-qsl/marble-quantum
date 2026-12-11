"""Exploration reports the limiting knob for a node limit or an unfinished attempt."""
import itertools
import json

import pytest

import marble_quantum as marble
from compare_builds_judge import LEGACY_EXPLORATION_STOP
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir
from simulated import EXPLORATION_SIDES


@pytest.mark.parametrize('body,budget,stage_limit,rule,reason', [
    ('(i * i + 1) * (j + 1) * (i + j)', {}, None, None, None),
    ('(i * i + 1) * (j + 1) * (i + j)', {'exploration_nodes': 1}, 'exploration_nodes', None, None),
    ('(i * i + 1) * (j + 1) * (i + j)', {'attempt_steps': 0}, None, 'scale extraction', 'attempt_steps'),
    ('[i != j]', {'attempt_steps': 0}, None, 'offsets', 'attempt_steps'),
])
def test_exploration_reports_the_limit_and_what_stopped(body, budget, stage_limit, rule, reason):
    source = f'param N >= 2\n[| {body} | i, j : Range N |]\n'
    core = core_mlir.program(marble.check_source(source))
    compiled, *_ = compiler.compile(core, {'N': ['4']}, lower=False, budget=math.Budget(**budget))
    out = json.loads(compiled)
    stage = out.get('explorationStopped')
    attempts = out.get('explorationNotFinished', [])
    assert stage == ({'limit': stage_limit} if stage_limit else None)
    if rule:
        assert any(a['attempt'] == rule and a['reason'] == reason for a in attempts)
        assert all(a['advice'].count(f"--budget {a['reason']}=") == 1 for a in attempts)
        assert len({(a['attempt'], a['reason'], a['advice']) for a in attempts}) == len(attempts)
    else:
        assert not attempts
    assert LEGACY_EXPLORATION_STOP not in out


# Entries whose exploration attempts stop under a small step allowance: products and sums for the exploration sides,
# guarded divisions for the offsets.
STOPPING_ENTRIES = (
    '(i + 1) * (j + 2) * (i + j + 1)', '(i * i + 1) * (j + 1) * (i + j)', '[i < j] / (1 + (i - j)^2)',
    '(i + 2) * (i + j + 1)', '[i == j + 1] / (i + j + 1)', '(i + 1) * (i + j) * (i + 2 * j + 1)',
)


def stopping_programs():
    """The comprehensions of STOPPING_ENTRIES, alone and multiplied in pairs."""
    matrices = [f'[| {entry} | i, j : Range N |]' for entry in STOPPING_ENTRIES]
    products = [f'{left} @ {right}' for left, right in itertools.combinations(matrices, 2)]
    return [f'param N >= 2\n{matrix}\n' for matrix in (*matrices, *products)]


def test_unfinished_attempts_keep_distinct_advice_for_the_same_limit():
    """Attempts of one group that stop at one step allowance, each needing more, keep each its own advice. Which
    program and which allowance give a group two such stops moves with the rules' work, so both are searched: the
    programs of stopping_programs(), each at the allowances from 0 up to the first at which no attempt stops; each
    group shows two distinct advices at one allowance of one program."""
    distinct = [False, False]
    for source in stopping_programs():
        core = core_mlir.program(marble.check_source(source))
        for limit in itertools.count():
            compiled, *_ = compiler.compile(core, {'N': ['4']}, lower=False, budget=math.Budget(attempt_steps=limit))
            out = json.loads(compiled)
            assert 'explorationStopped' not in out
            attempts = out.get('explorationNotFinished', [])
            assert len({(a['attempt'], a['reason'], a['advice']) for a in attempts}) == len(attempts)
            if not attempts:
                break
            by_rule = [{a['advice'] for a in attempts if a['attempt'] in rules and a['reason'] == 'attempt_steps'}
                       for rules in (EXPLORATION_SIDES, ('offsets',))]
            assert all(text.count('--budget attempt_steps=') == 1 for advice in by_rule for text in advice)
            distinct = [seen or len(advice) > 1 for seen, advice in zip(distinct, by_rule, strict=True)]
            if all(distinct):
                return
    assert all(distinct), (
        'no program at any allowance gave distinct advice to both groups of exploration attempts (the exploration '
        f'sides, the offsets): {distinct}')
