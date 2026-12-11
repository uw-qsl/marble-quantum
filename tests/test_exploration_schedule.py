"""Exploration reports and excludes each rule under its own name."""
import pytest

from marble_quantum._native import compiler
from simulated import EXPLORATION_SIDES, report

SOURCE = 'param N >= 2\n[| (i * i + 1) * (j + 1) * (i + j) | i, j : Range N |]\n'


def test_the_exploration_list_names_the_rules_in_application_order():
    names = compiler.exploration_rule_names()
    start = names.index('early split') + 1
    assert tuple(names[start:names.index('order split')]) == EXPLORATION_SIDES
    assert 'rule sides' not in names


@pytest.mark.parametrize('excluded', [(), *((rule,) for rule in EXPLORATION_SIDES), EXPLORATION_SIDES])
def test_the_trace_counts_the_exploration_rules_individually(excluded):
    counts = report(SOURCE, {'N': 4}, without=excluded)['trace']['explorationRules']
    assert set(EXPLORATION_SIDES) <= counts.keys()
    assert all(counts[rule] == 0 for rule in excluded)
    if 'scale extraction' not in excluded:
        assert counts['scale extraction'] > 0


def test_the_removed_exploration_name_is_rejected():
    with pytest.raises(compiler.CompilerError, match=r"no exploration rule is called `rule sides`"):
        report(SOURCE, {'N': 4}, without=('rule sides',))
