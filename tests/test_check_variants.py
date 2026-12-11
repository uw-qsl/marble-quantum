"""Exercise the generated-variant command as an author runs it."""
import os
import subprocess
import sys
from pathlib import Path

import expected_failures as E
import pytest

import variant_campaign as C
from frontier_soundness import ROOT

BASE = 'tests/route_cases/fused_orthogonal/v2-in-negative.mb'


def command(*args):
    env = os.environ.copy()
    env.update(PYTHONPATH='tests:tools', MARBLE_LONG='0')
    return subprocess.run(
        ['perl', '-e', 'alarm 90; exec @ARGV', '--', sys.executable, 'tools/check_variants.py', *map(str, args)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=95, check=False,
    )


@pytest.fixture
def small_plan(tmp_path):
    row = next(row for row in E.read_rows(C.PLAN)
               if row['name'].startswith('fused sum') and not row['reason'])
    path = tmp_path / 'plan.tsv'
    path.write_text('\t'.join(row) + '\n' + '\t'.join(row.values()) + '\n')
    return path, row


def test_base_prints_observations():
    run = command('--base', BASE, '--long')
    assert run.returncode == 0, run.stderr
    assert f'{BASE} | complex |' in run.stdout
    assert 'instances' in run.stderr and '0 findings' in run.stdout


def test_base_prints_a_finding_and_fails(tmp_path):
    base = tmp_path / 'wrong-hand-matrix.mb'
    base.write_text('# @matrix 2 0; 0 2\n[| [i == j] | i, j : Range 2 |]\n')
    run = command('--base', base)
    assert run.returncode == 1, run.stderr
    assert 'denotation differs from the matrix derived by hand' in run.stdout
    assert 'the front end 1+0j, by hand 2+0j' in run.stdout


def test_construction_prints_observations(small_plan):
    path, row = small_plan
    run = command('--plan', path, '--construction', row['name'])
    assert run.returncode == 0, run.stderr
    assert f"{row['base']} | {row['kind']} |" in run.stdout


def test_plan_writes_coverage_and_observations(small_plan, tmp_path):
    plan, row = small_plan
    coverage, observations = (tmp_path / file for file in ('coverage.tsv', 'observations.tsv'))
    run = command('--plan', plan, '--coverage', coverage, '--observations', observations)
    assert run.returncode == 0, run.stderr
    [found] = E.read_rows(coverage)
    assert (found['name'], found['kind'], found['base']) == (row['name'], row['kind'], row['base'])
    assert int(found['checked']) >= 1
    assert any(row['outcome'] == 'compiled' for row in E.read_rows(observations))


@pytest.mark.parametrize('args,message', [
    (('--seed', 9), '--seed requires --base'),
    (('--base', BASE, '--construction', 'fused sum'), 'not allowed with argument --base'),
    (('--construction', 'invalid'), 'invalid choice'),
    (('--base', Path('no-such-base.mb')), 'no-such-base.mb'),
    (('--plan', Path('no-such-plan.tsv')), 'no-such-plan.tsv'),
])
def test_command_errors_have_a_message(args, message):
    run = command(*args)
    assert run.returncode == 2
    assert message in run.stderr and 'Traceback' not in run.stderr


def test_no_base_for_the_selected_construction(small_plan):
    plan, _ = small_plan
    run = command('--plan', plan, '--construction', 'stars')
    assert run.returncode == 2
    assert 'no base programs for stars' in run.stderr
