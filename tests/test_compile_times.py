"""The compile-time tool (tools/compile_times.py): its rows are the eval table's, one per program and const setting at
the largest size the eval compiles it at, read from the ledger (eval/expected.json); each row's command is `marble compile` at that size and those consts; a run
compiles in a process of its own and writes the circuits. No time is asserted (the tests count work, never seconds);
eval/results/compile-times.json is the committed measurement, whose rows must be the tool's."""
import json
from pathlib import Path

import compile_times

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / 'eval' / 'results'


def test_the_rows_are_each_programs_largest_size_at_each_const_setting():
    rows = compile_times.rows()
    ledger = json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs']
    programs = {Path(e['file']).stem for run in ledger for e in run['programs']}
    assert [r['program'] for r in rows if r.get('refused')] == ['heisenberg_random_field', 'syk_q4']
    assert {r['program'] for r in rows} == programs and len(rows) == 74
    carleman = [r for r in rows if r['program'] == 'lbm_d3q27_carleman']
    assert [(r['size'], r['consts']) for r in carleman] == [({'n': 100}, {'tau': '3/5'}), ({'n': 100}, {'tau': '1'})]
    bgk = [r for r in rows if r['program'] == 'lbm_bgk_collision_d2q9']
    assert [(r['size'], r['consts']) for r in bgk] == [({}, {'omega': '1'}), ({}, {'omega': '3/2'})]


def test_a_rows_command_is_marble_compile_at_its_size_and_consts(tmp_path):
    row = {'program': 'lbm_d2q9_carleman_time_marching', 'size': {'n': 2, 'nt': 2}, 'consts': {'h': '1/2', 'omega': '1'}}
    assert compile_times.command(row, tmp_path) == [
        'compile', 'eval/programs/lbm_d2q9_carleman_time_marching.mb', '-o', str(tmp_path),
        '-p', 'n=2', '-p', 'nt=2', '-c', 'h=1/2', '-c', 'omega=1']


def test_a_run_compiles_in_its_own_process_and_writes_the_circuit(tmp_path):
    row = {'program': 'lbm_bgk_collision_d2q9', 'size': {}, 'consts': {'omega': '1'}}
    out = tmp_path / 'out'
    result = compile_times.run_once(compile_times.command(row, out), tmp_path)
    assert result['code'] == 0 and 'error' not in result
    assert result['seconds'] > 0 and result['process_seconds'] >= result['seconds']
    assert (out / 'program.qasm').exists() and (out / 'report.json').exists()


def test_the_committed_measurement_has_the_tools_rows_and_names_no_machine_path():
    committed = json.loads((RESULTS / 'compile-times.json').read_text())
    rows = compile_times.rows()
    assert [(r['program'], r.get('size'), r.get('consts')) for r in committed['rows']] == \
        [(r['program'], r.get('size'), r.get('consts')) for r in rows]
    for r in committed['rows']:
        assert r.get('refused') or (len(r['seconds']) == committed['runs'] and r['min'] <= r['median'] <= r['max'])
    assert not Path(committed['environment']['native']).is_absolute()


def test_compare_gives_each_rows_ratio_and_their_geometric_mean(capsys):
    committed = RESULTS / 'compile-times.json'
    compile_times.compare(committed, committed)
    lines = capsys.readouterr().out.splitlines()
    timed = [r for r in json.loads(committed.read_text())['rows'] if 'median' in r]
    assert sum(line.endswith('x1.00') for line in lines) == len(timed)
    assert lines[-1] == f'geometric mean of the ratios: x1.00 over {len(timed)} rows'
