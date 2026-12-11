"""The E step's tool (tools/eval_runs.py, tools/eval_one.py): which sizes a program is compiled at, and how a target of
the ledger is met against a frontier: an exact target by the member nearest it, an "at most" by the least α, a σ₁
lower bound by the certified lo, which must not pass it (tests/test_eval_target.py has the rule's cases)."""
import json
import sys
from pathlib import Path

import pytest

import eval_one
import eval_runs
import eval_target

ROOT = Path(__file__).resolve().parent.parent


def member(alpha, lo='unknown'):
    return {'alpha': alpha, 'lo': lo, 'realization': f'α {alpha}'}


def test_the_sizes_are_the_simulated_then_the_targets_but_report_only():
    entry = {'simulate': [{'L': 1}, {'L': 2}],
             'targets': [{'at': {'L': 2}}, {'at': {'L': 8}}, {'at': {'L': '2^100'}}, {'decimal': '5'}]}
    assert eval_one.sizes_of(entry) == [{'L': 1}, {'L': 2}, {'L': 8}]
    assert eval_one.sizes_of({}) == [{}]


def test_an_exact_target_is_met_by_the_nearest_member():
    frontier = [member('35.02241695'), member('35.77708764'), member('48.00000000')]
    status, m = eval_target.met({'kind': 'exact', 'decimal': '35.7770876'}, frontier)
    assert status == 'met' and m['alpha'] == '35.77708764'
    status, m = eval_target.met({'kind': 'exact', 'decimal': '36.5'}, frontier)
    assert status == 'below' and m['alpha'] == '35.02241695'  # a member lower than the target: said so, not "missed"
    status, _ = eval_target.met({'kind': 'exact', 'decimal': '30'}, frontier)
    assert status == 'missed'


def test_at_most_reads_the_least_alpha_and_a_lower_bound_the_lo():
    frontier = [member('7.2002710', lo='5.790087099'), member('88.75')]
    assert eval_target.met({'kind': 'at most + tau', 'decimal': '7.200271'}, frontier)[0] == 'met'
    assert eval_target.met({'kind': 'at most', 'decimal': '7.1'}, frontier)[0] == 'missed'
    assert eval_target.met({'kind': 'lower bound', 'decimal': '5.790087099'}, frontier)[0] == 'sound'
    assert eval_target.met({'kind': 'lower bound', 'decimal': '5.5'}, frontier)[0] == 'LO PAST σ₁'
    assert eval_target.met({'kind': 'exact', 'decimal': 'sigma1'}, frontier)[0].startswith('not comparable')


def test_a_target_at_other_consts_is_compiled_at_them():
    """The ω = 3/2 targets beside a program at ω = 1, and the τ = 1 beside τ = 3/5: each set of consts a target names is
    a compilation of its own, at that target's size (or at every size where it names none); a report-only size none."""
    entry = {'consts': {'omega': '1'}, 'simulate': [{'n': 1}],
             'targets': [{'at': {'n': 2}, 'consts': {'omega': '1'}}, {'at': {'n': 3}, 'consts': {'omega': '3/2'}},
                         {'consts': {'omega': '3/2'}}, {'at': {'n': '2^100'}, 'consts': {'omega': '5/4'}}]}
    assert eval_one.variants_of(entry) == [({'omega': '1'}, [{'n': 1}, {'n': 2}, {'n': 3}]),
                                           ({'omega': '3/2'}, [{'n': 3}, {'n': 1}, {'n': 2}])]
    assert eval_one.variants_of({}) == [({}, [{}])]


@pytest.mark.parametrize('claim, counts, verdict', [
    ('written', (8, 2, 9), 'equal'),
    ('written', (9, 1, 9), 'NOT THE WRITTEN COUNT'),
    ('exact', (12, 2, 7), 'equal'),
    ('upper bounds', (13, 2, 7), 'within the upper bounds'),
])
def test_table_one_checks_each_count_against_the_circuit_it_describes(claim, counts, verdict):
    formulas = {'t': '12 * n', 'r': '2', 'qubits': '7', 'gates': '20 * n'}
    values = dict(zip(('t', 'r', 'qubits'), map(str, counts), strict=True))
    frontier = [{'headline': 'both', 'formulas': formulas, 'countsAre': claim, **values}]
    circuits = [{'headline': 'both', 'refusal': None, 't': 12, 'r': 2, 'qubits': 7,
                 'afterPasses': {'t': 8, 'r': 2, 'qubits': 9}}]
    result = {'run': 'R', 'program': 'p', 'sizes': [{'size': {'n': 1}, 'frontier': frontier, 'circuits': circuits}]}
    [row] = eval_runs.table1(result)
    assert all(row[key] == value for key, value in formulas.items())
    assert row['checked'].endswith(f'({verdict})')
    if claim == 'written':
        assert 'published' in row['checked'] and 'written circuit 8 T, 2 R, 9 q' in row['checked']


def test_a_compiled_size_keeps_the_written_counts_table_one_reads(monkeypatch):
    """Table 1 checks a headline whose counts are the written circuit's against the record's afterPasses, so the
    record tools/eval_one.py writes for a compiled size keeps them (the record step failed with KeyError
    'afterPasses' on every such headline)."""
    after = {'t': 8, 'r': 2, 'qubits': 9, 'gates': 20, 'depth': 3}
    report = {'frontier': [], 'circuits': [{'target': 0, 'headline': 'both', 'file': None, 'unitaryFile': None, 't': 12,
                                            'r': 2, 'qubits': 7, 'gates': 20, 'depth': 3, 'afterPasses': after,
                                            'refusal': None}]}
    monkeypatch.setattr(eval_one.compiler, 'compile', lambda *arguments: (json.dumps(report), None, None, None))
    out = {'sizes': []}
    eval_one.compile_at('', None, 'p', {}, [{'n': 1}], [], out)
    [size] = out['sizes']
    assert [c['afterPasses'] for c in size['circuits']] == [after]
    formulas = {'t': '8 * n', 'r': '2', 'qubits': '9', 'gates': '20 * n'}
    size['frontier'] = [{'headline': 'both', 'formulas': formulas, 'countsAre': 'written', 't': '8', 'r': '2',
                         'qubits': '9'}]
    [row] = eval_runs.table1({'run': 'R', 'program': 'p', 'sizes': out['sizes']})
    assert row['checked'] == 'n = 1: published 8 T, 2 R, 9 q, written circuit 8 T, 2 R, 9 q (equal)'


def test_table_two_reads_the_record_at_the_targets_consts():
    """A target is met against the compilation at its own consts, and its row says which: the same size at ω = 1 and
    ω = 3/2 are two records."""
    entry = {'consts': {'omega': '1'},
             'targets': [{'kind': 'exact', 'decimal': '2', 'at': {'n': 1}, 'consts': {'omega': '3/2'}},
                         {'kind': 'exact', 'decimal': '1.5', 'at': {'n': 1}}]}
    result = {'run': 'R', 'program': 'p', 'consts': {'omega': '1'},
              'sizes': [{'size': {'n': 1}, 'consts': {'omega': '1'}, 'frontier': [member('1.500000000')]},
                        {'size': {'n': 1}, 'consts': {'omega': '3/2'}, 'frontier': [member('2.000000000')]}]}
    rows = eval_runs.table2(result, entry)
    assert [r['status'] for r in rows] == ['met', 'met']
    assert rows[0]['size'] == 'n = 1 (omega = 3/2)' and rows[1]['size'] == 'n = 1'


def test_a_refusal_the_ledger_expects_is_the_programs_result(capsys, monkeypatch):
    """The language's static-multiplicity refusals (error[table-size]), expected by the ledger for two runs:
    the record says so, and the table's row reads "as the ledger expects"; any other run whose program is refused stays a failure."""
    import json
    from marble_quantum import limits
    guard = limits.MAX_DIM
    for run in ('R25', 'R27'):
        monkeypatch.setattr(sys, 'argv', ['eval_one.py', run, '0'])
        assert eval_one.main() == 0
        assert limits.MAX_DIM == guard  # the guard raised for the run only (so it cannot leak into later tests)
        record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert record['run'] == run and record['refused'] == 'error[table-size]' and record['sizes'] == []
        row, = eval_runs.rows_of(record)
        assert row['headline'] == 'refused at the check: error[table-size], as the ledger expects'
    from marble_quantum.diagnostics import MarbleError
    ledger = json.loads((ROOT / 'eval' / 'expected.json').read_text())
    monkeypatch.setattr(eval_one.marble, 'check_file', lambda path: (_ for _ in ()).throw(MarbleError('def', 'x')))
    monkeypatch.setattr(sys, 'argv', ['eval_one.py', ledger['runs'][1]['id'], '0'])
    with pytest.raises(MarbleError):
        eval_one.main()


# the certificate gates of the ledger and eval/check_lo.py's --lo
sys.path.insert(0, str(ROOT / 'eval'))
import check_lo  # noqa: E402


def test_every_gate_of_the_ledger_has_its_rule_its_value_and_a_program():
    gates = list(check_lo.gates())
    assert len(gates) >= 80
    for run_id, stem, entry, target in gates:
        assert (ROOT / 'eval' / entry['file']).exists(), stem
        assert target['gate'].split('/')[0] in ('C1', 'C2', 'C3', 'C4') and target['gate'].endswith(run_id), target
        assert target['rule'] and target['kind'] == 'lower bound'
        size = {name: 4 for name in ('n', 'N', 'L', 'b', 'np', 'm')}
        value = eval_target.read(target, size, target.get('consts', entry.get('consts', {})))
        assert value.number is not None, (stem, target['alpha'], value.why)
        assert check_lo.gate_sizes(entry, target), (stem, target)


def test_the_gates_leave_the_older_targets_alone():
    """The gate targets are kept apart: every other target of the ledger keeps its kind (the α targets and the σ₁ bounds)."""
    import json
    ledger = json.loads((ROOT / 'eval' / 'expected.json').read_text())
    counts = {}
    for run in ledger['runs']:
        for entry in run['programs']:
            for target in entry.get('targets', []):
                if 'gate' not in target:
                    counts[target['kind']] = counts.get(target['kind'], 0) + 1
    assert counts == {'exact': 91, 'at most + tau': 19, 'lower bound': 13, 'at most': 7, 'expression': 3}


def test_check_lo_compiles_each_gate_alone_and_names_one_it_misses(monkeypatch, capsys):
    pytest.importorskip('marble_quantum._native')
    assert check_lo.check_lo(['tfim_ring']) == 0
    out = capsys.readouterr().out
    assert 'reached' in out and 'MISSED' not in out
    real = check_lo.gates

    def too_high(names=()):
        for run_id, stem, entry, target in real(names):
            yield run_id, stem, entry, {**target, 'alpha': '9 n', 'decimal': ''}

    monkeypatch.setattr(check_lo, 'gates', too_high)
    assert check_lo.check_lo(['tfim_ring']) >= 1
    assert 'MISSED' in capsys.readouterr().out


def test_check_lo_counts_a_refused_size_and_skips_text_sizes(monkeypatch, capsys):
    pytest.importorskip('marble_quantum._native')
    entry = {'simulate': [{'n': 1}, {'n': '2^100'}], 'sweep_2e100': {'n': '2^100'}}
    assert check_lo.gate_sizes(entry, {}) == [{'n': 1}]
    assert check_lo.gate_sizes(entry, {'at': {'n': '2^100'}}) == [{}]
    real = check_lo.gates

    def refused(names=()):
        for run_id, stem, e, target in real(names):
            yield run_id, stem, e, {**target, 'at': {'n': 0}}  # tfim_ring needs n >= 3: refused

    monkeypatch.setattr(check_lo, 'gates', refused)
    assert check_lo.check_lo(['tfim_ring']) >= 1
    assert 'refused' in capsys.readouterr().out


def test_a_mismatch_or_a_failed_program_fails_the_run(tmp_path):
    """A circuit that differs from the denotation, the oracle or the oracle's columns, or a program that failed, is
    listed, and tools/eval_runs.py exits 1 on it (a "differs by" record must fail the run, not sit in the table)."""
    ledger = {'runs': [{'id': 'R90'}, {'id': 'R91'}, {'id': 'R92'}]}
    sim = [{'size': {'n': 3}, 'simulation': {'denotation': 'ok', 'oracle': 'differs by 0.25'}},
           {'size': {'n': 4}, 'simulation': {'columns': 'differs by 1e-3', 'columnsChecked': 10}},
           {'size': {'n': 5}, 'simulation': {'denotation': 'ok', 'oracle': 'ok'}}]
    (tmp_path / 'R90.json').write_text(json.dumps([{'program': 'p', 'sizes': sim}]))
    (tmp_path / 'R91.json').write_text(json.dumps([{'program': 'q', 'failed': 'exit 142'}]))
    assert eval_runs.mismatches(ledger, tmp_path) == ["R90 p at {'n': 3}: oracle differs by 0.25",
                                                      "R90 p at {'n': 4}: columns differs by 1e-3",
                                                      'R91 q: failed: exit 142']
    (tmp_path / 'R90.json').write_text(json.dumps([{'program': 'p', 'sizes': sim[2:]}]))
    (tmp_path / 'R91.json').unlink()
    assert eval_runs.mismatches(ledger, tmp_path) == []


def evaluation_requests():
    ledger = json.loads((ROOT / 'eval/expected.json').read_text())
    requests = {}
    for run in ledger['runs']:
        if run.get('refused'):
            continue
        for entry in run['programs']:
            for consts, sizes in eval_one.variants_of(entry):
                for target in sizes:
                    key = (entry['file'], tuple(sorted(target.items())), tuple(sorted(consts.items())))
                    requests[key] = pytest.param(entry['file'], target, consts, id=str(key))
    return list(requests.values())


@pytest.mark.parametrize('path,target,consts', evaluation_requests())
def test_evaluation_has_no_unexplained_selection_stops(path, target, consts):
    import marble_quantum as marble
    from marble_quantum._native import compiler
    from marble_quantum.syntax import core_mlir
    from selection_coverage import selection_report
    text, *_ = compiler.compile(core_mlir.program(marble.check_file(ROOT / 'eval' / path)),
                                {name: [str(value)] for name, value in target.items()}, consts)
    selection_report(text)
