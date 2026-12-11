"""An exploration rule left out: `Request::withoutRules`, the bindings' `without_rules`, the
CLI's `--without-rule NAME` (repeatable). The trace shows a rule left out added 0 nodes and the others as before; an
unknown name is an error, in each transport."""
import json
import subprocess

import pytest

import marble_quantum as marble
from marble_quantum.syntax import core_mlir
from native_override import FRONT_END, FRONT_END_ENV

SOURCE = 'param N >= 1\n[| 3 * [i <= j] | i, j : Range N |]\n'  # the offsets rule adds [i <= j] as shifts


def compiled(without=()):
    from marble_quantum._native import compiler
    report, *_ = compiler.compile(core_mlir.program(marble.check_source(SOURCE)), {'N': ['2']}, {}, False, False, False,
                                  without_rules=list(without))
    return json.loads(report)


def test_the_names_are_the_traces_in_the_order_they_run():
    from marble_quantum import trace
    from marble_quantum._native import compiler
    assert compiler.exploration_rule_names() == list(trace.EXPLORATION_RULES)


def test_an_exploration_rule_left_out_adds_no_node_and_the_others_are_unchanged():
    base = compiled()['trace']['explorationRules']
    assert base['offsets'] > 0
    off = compiled(['offsets'])['trace']['explorationRules']
    assert list(off) == list(base) and off['offsets'] == 0
    assert {k: v for k, v in off.items() if k != 'offsets'} == {k: v for k, v in base.items() if k != 'offsets'}


def test_every_exploration_rule_can_be_left_out_at_once():
    from marble_quantum._native import compiler
    exploration_rules = compiled(compiler.exploration_rule_names())['trace']['explorationRules']
    assert all(v == 0 for v in exploration_rules.values())


@pytest.mark.parametrize('name', ['offset', 'constant extraction'])
def test_a_name_outside_the_exploration_rules_is_an_error(name):
    from marble_quantum._native import compiler
    with pytest.raises(compiler.CompilerError, match=f'no exploration rule is called `{name}`'):
        compiled([name])


def run_cli(tmp_path, *flags):
    program = tmp_path / 'p.mb'
    program.write_text(SOURCE)
    return subprocess.run([*FRONT_END, 'compile', str(program), '-p', 'N=2', '--no-lower', '-o', str(tmp_path / 'out'),
                           *flags], capture_output=True, text=True, env=FRONT_END_ENV)


def test_the_cli_flag_is_repeatable(tmp_path):
    run = run_cli(tmp_path, '--without-rule', 'offsets', '--without-rule', 'merging')
    assert run.returncode == 0, run.stderr
    exploration_rules = json.loads((tmp_path / 'out' / 'report.json').read_text())['trace']['explorationRules']
    assert exploration_rules['offsets'] == 0 and exploration_rules['merging'] == 0


@pytest.mark.parametrize('name', ['nonsense', 'constant extraction'])
def test_the_cli_refuses_a_name_outside_the_exploration_rules(tmp_path, name):
    run = run_cli(tmp_path, '--without-rule', name)
    assert run.returncode == 1 and f'no exploration rule is called `{name}`' in run.stderr
