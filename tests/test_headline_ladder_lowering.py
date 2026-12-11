"""A headline is chosen among the results whose circuit can be written at a size.

Where lowering refuses the headline's own result there, the next result on its ladder is written instead, and the
circuit's entry names every result refused, why, and the setting that would let it be written; where no result can be
written, the headline's own refusal stands and the others are named. The rule names no construction: the programs
below differ in which constructions head and which follow. The refusal here is the gates budget
(circuit_gates), set from each program's own counts, never a number measured on this machine."""
import json
from pathlib import Path

import numpy as np
import pytest
import qasm_count

import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
# Each: a program whose least α headline has more gates than the least α·(T + R) headline (two separate ladders), or
# whose one headline heads both and has more gates than other results (one ladder each side, which may part).
SPLIT = [('tests/programs/revision4/E01_d2q9_collision.mb', {}), ('tests/programs/corpus/L17.mb', {})]
V05 = 'tests/programs/normalize/V05.mb'
# Each: a program whose two headlines are separate results that a gates budget below both refuses, so that each
# ladder chooses again and both may choose one lighter result.
CONVERGING = [('eval/programs/queue_coxian3.mb', {'b': '1'}, {'lam': '4/5'}),
              ('eval/programs/queue_coxian3.mb', {'b': '2'}, {'lam': '3/4'})]
BOTH = [(V05, {'N': '3'}), (V05, {'N': '4'}), ('tests/programs/normalize/V08.mb', {'N': '4'})]
LEAST_ALPHA = 'least α'


def lowered(path, sizes, gates=None):
    budget = math.Budget(circuit_gates=gates) if gates is not None else None
    program = core_mlir.program(marble.check_source((ROOT / path).read_text()))
    text, files, _, failed = compiler.compile(program, {k: [v] for k, v in sizes.items()}, {}, False, False, True,
                                              budget=budget)
    return json.loads(text), files, failed


def lowered_gate_counts(path, sizes):
    """Count every lowerable result with the emitter before applying a gate budget."""
    program = core_mlir.program(marble.check_source((ROOT / path).read_text()))
    text, _, diagnostics = compiler.simulate_columns(program, {k: [v] for k, v in sizes.items()},
                                                    columns=[], frontier='⟨')
    report = json.loads(text)
    counts = [entry['afterPasses']['gates'] for entry in report['circuits'] if entry['refusal'] is None]
    assert counts, diagnostics
    return counts


def file_gates(entry, files):
    count, _, _ = qasm_count.layout_counts(dict(files)[entry['file']])
    assert count == entry['afterPasses']['gates']
    return count

def headline_file_gates(report, files, mark):
    [entry] = entries(report, mark)
    assert entry['refusal'] is None
    return file_gates(entry, files)


def headline(report, mark):
    return next(member for member in report['frontier'] if member['headline'] in (mark, 'both'))


def entries(report, mark):
    return [entry for entry in report['circuits'] if entry['headline'] in (mark, 'both')]


@pytest.mark.parametrize('path, sizes', SPLIT)
def test_a_refused_headline_gives_way_to_the_next_result_on_its_ladder(path, sizes):
    free, files, _ = lowered(path, sizes)
    alpha = headline(free, LEAST_ALPHA)
    cost_mark = next(m['headline'] for m in free['frontier'] if m['headline'] not in ('', LEAST_ALPHA, None))
    limit = headline_file_gates(free, files, LEAST_ALPHA)
    assert limit > headline_file_gates(free, files, cost_mark), free['frontier']
    # at exactly the headline's gates nothing changes
    at, exact_files, _ = lowered(path, sizes, limit)
    for entry in at['circuits']:
        assert entry['refusal'] is None and entry['writtenInstead'] is None and entry['notWritten'] == [], entry
    assert headline_file_gates(at, exact_files, LEAST_ALPHA) == limit
    # one gate fewer: the least α headline's own result is refused, and the next on its ladder that fits is written
    below, files, _ = lowered(path, sizes, limit - 1)
    [entry] = entries(below, LEAST_ALPHA)
    assert entry['refusal'] is None and entry['file'] and entry['file'] in [name for name, _ in files], entry
    refused = entry['notWritten'][0]
    assert refused['realization'] == alpha['realization']
    assert 'circuit_gates' in refused['reason'] and f'at least {limit}' in refused['reason'], refused
    assert all('circuit_gates' in passed['reason'] for passed in entry['notWritten'])
    instead = entry['writtenInstead']
    assert instead['realization'] != alpha['realization'] and file_gates(entry, files) < limit, entry
    assert float(instead['alpha']) >= float(alpha['alpha']['decimal'][0])  # the next on the least α ladder
    assert any(w['code'] == 'lowering' and alpha['realization'] in w['message'] and instead['realization'] in
               w['message'] for w in below['warnings']), below['warnings']
    # the least α·(T + R) headline fits the budget and is written as it was
    [kept] = entries(below, cost_mark)
    assert kept['refusal'] is None and kept['writtenInstead'] is None and kept['notWritten'] == [], kept


@pytest.mark.parametrize('path, sizes', SPLIT + BOTH)
def test_where_no_result_fits_the_headline_refusal_stands_and_the_others_are_named(path, sizes):
    free, admitted, _ = lowered(path, sizes)
    least = min(lowered_gate_counts(path, sizes))
    none, files, _ = lowered(path, sizes, least - 1)
    assert not files
    for entry in none['circuits']:
        needed = headline_file_gates(free, admitted, entry['headline'])
        assert entry['file'] is None and entry['writtenInstead'] is None
        assert entry['refusal'].startswith('no circuit at') and f'at least {needed}' in entry['refusal']
        assert 'no circuit is written at this size' in entry['refusal']
        # every other result was tried and is named with why (two results may share a description)
        assert len(entry['notWritten']) == len(free['frontier']) - 1, (entry['notWritten'], free['frontier'])
        assert all('circuit_gates' in passed['reason'] for passed in entry['notWritten'])


@pytest.mark.parametrize('path, sizes', BOTH)
def test_a_result_heading_both_ladders_gives_way_on_each(path, sizes):
    free, files, _ = lowered(path, sizes)
    [own] = [member for member in free['frontier'] if member['headline'] == 'both']
    limit = headline_file_gates(free, files, 'both')
    counts = lowered_gate_counts(path, sizes)
    lighter = sorted({count for count in counts if count < limit})
    assert lighter, (f'{path} at {sizes} needs lighter results beside the headline.', limit, counts)
    for budget in lighter:
        report, files, _ = lowered(path, sizes, budget)
        written = [entry for entry in report['circuits'] if entry['refusal'] is None]
        assert written, report['circuits']
        marks = sorted(entry['headline'] for entry in report['circuits'])
        assert marks in (['both'], sorted([LEAST_ALPHA, next(m for m in marks if m != LEAST_ALPHA)])), marks
        for entry in written:
            assert entry['notWritten'][0]['realization'] == own['realization'], entry
            assert file_gates(entry, files) <= budget and entry['writtenInstead']['realization'] != own['realization']


def block(path, sizes, gates_allowed):
    """The headlines' circuits simulated, each times its α: the matrix every written circuit must encode."""
    program = core_mlir.program(marble.check_source((ROOT / path).read_text()))
    budget = math.Budget(circuit_gates=gates_allowed) if gates_allowed is not None else None
    text, runs, _ = compiler.simulate_columns(program, {k: [v] for k, v in sizes.items()}, {}, list(range(9)),
                                              budget=budget)
    report = json.loads(text)
    out = []
    for entry, run in zip(report['circuits'], runs):
        if entry['refusal']:
            continue
        assert not run[3], run[3]
        place = 1 if entry['headline'] not in ('both', LEAST_ALPHA) else 0
        instead = entry['writtenInstead']
        alpha = float(instead['alpha'] if instead else report['frontier'][place]['alpha']['decimal'][entry['target']])
        matrix = np.zeros((9, 9), dtype=complex)
        for col, nonzeros in enumerate(run[2]):
            for row, amplitude in nonzeros:
                if row < 9:
                    matrix[row, col] = alpha * amplitude
        out.append((entry, matrix))
    return out


def test_the_circuit_written_instead_encodes_the_same_matrix():
    path, sizes = SPLIT[0]  # the D2Q9 collision: a 9 by 9 matrix
    [(_, want), *_] = block(path, sizes, None)
    free, files, _ = lowered(path, sizes)
    written = block(path, sizes, headline_file_gates(free, files, LEAST_ALPHA) - 1)
    assert any(entry['writtenInstead'] for entry, _ in written)
    for entry, got in written:
        assert np.allclose(got, want, atol=1e-8), (entry['headline'], entry['writtenInstead'])


@pytest.mark.parametrize('model', ['t+r', 'clifford+t@1/16'])
@pytest.mark.parametrize('path, sizes, consts', CONVERGING)
def test_two_ladders_that_choose_one_result_each_report_its_whole_circuit(path, sizes, consts, model):
    """Where both headlines' own results are refused and both ladders choose the same lighter result, its circuit is
    lowered once and written for each headline: both entries carry the same file, counts, cost and layout, and only
    their headline, the results each passed over, and the warning differ. Each entry's first result passed over is its
    own headline's, refused for the circuit_gates its circuit needs."""
    program = core_mlir.program(marble.check_source((ROOT / path).read_text()))
    targets = {k: [v] for k, v in sizes.items()}
    free = json.loads(compiler.simulate_columns(program, targets, consts, columns=[], frontier='⟨', cost=model)[0])
    heads = [entry for entry in free['circuits'] if not entry['headline'].startswith('frontier ')]
    assert len(heads) == 2 and not any(entry['refusal'] for entry in heads), heads
    below = min(entry['afterPasses']['gates'] for entry in heads)
    lighter = sorted({entry['afterPasses']['gates'] for entry in free['circuits']
                      if entry['refusal'] is None and 0 < entry['afterPasses']['gates'] < below})
    converged = 0
    for limit in lighter:
        text, files, _, failed = compiler.compile(program, targets, consts, cost=model,
                                                  budget=math.Budget(circuit_gates=limit))
        assert not failed
        written = [entry for entry in json.loads(text)['circuits'] if entry['file'] and entry['writtenInstead']]
        if len(written) != 2 or written[0]['writtenInstead'] != written[1]['writtenInstead']:
            continue
        converged += 1
        first, second = written
        assert dict(files)[first['file']] == dict(files)[second['file']]
        assert first['headline'] != second['headline']
        for entry in written:
            own = next(head for head in heads if head['headline'] == entry['headline'])
            assert entry['notWritten'], (limit, entry)
            refused = entry['notWritten'][0]
            assert refused['realization'] == headline(free, entry['headline'])['realization'], (limit, entry)
            needed = own['afterPasses']['gates']
            assert 'circuit_gates' in refused['reason'] and f'at least {needed}' in refused['reason'], (limit, refused)
        shared = ('t', 'r', 'qubits', 'gates', 'depth', 'afterPasses', 'layout', 'angles', 'model', 'unitaryT')
        for field in shared:
            assert first.get(field) == second.get(field), (limit, field, first.get(field), second.get(field))
        assert first['layout']['rowShape'] and first['layout']['columnShape'], first['layout']
        if model != 't+r':
            assert first['model']['afterPasses']['cost'], first['model']
    assert converged, (path, sizes, model, lighter)


def test_the_converging_check_reads_each_headlines_refusal_history(monkeypatch):
    """With both converged entries' refusal histories erased, the converging check fails."""
    import test_headline_ladder_lowering as ladders
    original = compiler.compile
    erased = 0

    def without_histories(*args, **kwargs):
        nonlocal erased
        raw, files, diagnostics, failed = original(*args, **kwargs)
        report = json.loads(raw)
        written = [entry for entry in report['circuits'] if entry['file'] and entry['writtenInstead']]
        if len(written) == 2 and written[0]['writtenInstead'] == written[1]['writtenInstead']:
            for entry in written:
                entry['notWritten'] = []
            erased += 1
        return json.dumps(report), files, diagnostics, failed

    monkeypatch.setattr(compiler, 'compile', without_histories)
    with pytest.raises(AssertionError):
        ladders.test_two_ladders_that_choose_one_result_each_report_its_whole_circuit(*CONVERGING[0], 't+r')
    assert erased
