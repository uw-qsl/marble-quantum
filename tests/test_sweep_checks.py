"""The 2^100 sweep's criteria (tools/sweep_checks.py) and its expected file (tools/sweep_table.py)."""

import sweep_checks as K
import sweep_sizes as S
import sweep_table as T


def rung(k, **work):
    return {'bits': k, 'size': {'n': k}, 'work': {'classes': 7, 'nodes': 8, 'steps': 1000, 'bits': 30} | work}


def test_flat_work_is_ok_and_polylog_steps_are_named():
    assert K.flat([rung(b) for b in S.RUNGS]).startswith('ok: steps flat, bits flat')
    grown = [rung(b, bits=30 * b // 8) for b in S.RUNGS]
    assert K.flat(grown) == 'ok: steps flat, bits polylog'


def test_work_that_grows_with_the_size_is_named():
    assert K.flat([rung(b, nodes=b) for b in S.RUNGS]).startswith('grows: ')
    assert K.flat([rung(b, steps=1000 * b * b // 64) for b in S.RUNGS]) == 'ok: steps polylog, bits flat'  # k^2
    assert K.flat([rung(b, steps=1000 * b ** 3 // 512) for b in S.RUNGS]).startswith('grows: steps')       # k^3
    assert K.flat([rung(b, steps=1000 * 2 ** (b // 8)) for b in S.RUNGS]).startswith('grows: steps')
    assert K.flat([rung(8), {'bits': 16, 'size': {'n': 16}, 'refused': 'x'}]).startswith('unmeasured')


def test_a_fit_through_three_points_is_checked_at_the_others():
    xs = [8, 16, 32, 64, 100]
    fits = [{'bits': x, 'size': {'n': x}, 'circuit': {'depth': 3 * x * x + 5 * x + 7}} for x in xs]
    assert K.depth(fits, lambda s: s['n']).startswith('ok')
    off = [dict(r) for r in fits]
    off[-1] = {'bits': 100, 'size': {'n': 100}, 'circuit': {'depth': 3 * 100 * 100 + 5 * 100 + 8}}
    assert K.depth(off, lambda s: s['n']).startswith('unfitted')
    steep = [{'bits': x, 'size': {'n': x}, 'circuit': {'depth': 2 ** (x // 8)}} for x in S.RUNGS]
    assert K.depth(steep, lambda s: s['n']).startswith('grows')
    assert K.depth(fits[:3] + [{'size': {'n': 64}}] + fits[4:], lambda s: s['n']).startswith('unmeasured')


def test_lagrange_through_points():
    assert K.lagrange([(0, 1), (1, 2), (2, 5)], 3) == 10  # x^2 + 1


def test_the_costs_must_equal_the_lemma_where_it_is_exact_and_not_exceed_it_else():
    top = {'circuit': {'t': 10, 'r': 2, 'qubits': 7},
           'headline': {'countsAre': 'exact', 'lemma': {'t': '10', 'r': '2', 'qubits': '7'}}}
    assert K.costs(top) == 'ok: T, R and qubits equal the lemma'
    top['circuit']['t'] = 9
    assert K.costs(top).startswith('differs: t 9')
    top['headline']['countsAre'] = 'upper bounds'
    assert K.costs(top) == 'ok: T + R and qubits within the lemma\'s upper bounds'  # says what it checked, not equal
    top['circuit'].update(t=11, r=1)  # a rotation counted R written as a T: T + R within the bound
    assert K.costs(top).startswith('ok')
    top['circuit']['t'] = 12
    assert K.costs(top).startswith('differs: t + r 13')
    top['circuit'].update(t=10, qubits=8)
    assert K.costs(top).startswith('differs: qubits 8')
    top['headline']['lemma']['t'] = 'unknown'
    assert K.costs(top).startswith('unmeasured')
    assert K.costs({'noCircuit': 'the lowering budget: x'}).startswith('no circuit: the lowering budget')


def test_written_costs_are_checked_individually_after_the_passes():
    written = {'t': 8, 'r': 2, 'qubits': 9}
    top = {'circuit': {'t': 12, 'r': 2, 'qubits': 7, 'afterPasses': written},
           'headline': {'countsAre': 'written', 'lemma': {k: str(v) for k, v in written.items()}}}
    assert K.costs(top) == 'ok: published T, R and qubits equal the written circuit'
    for key in written:
        for change in (-1, 1):
            stated = top['headline']['lemma']
            stated[key] = str(written[key] + change)
            assert K.costs(top).startswith(f'differs: {key} {written[key]}')
            stated[key] = str(written[key])


def head(alpha, decimal, *members):
    return {'alpha': alpha, 'alphaDecimal': decimal, 'members': [{'realization': 'r', 'alpha': alpha, 'alphaDecimal': decimal},
                                                                 *members]}


def test_alpha_is_compared_with_its_closed_form():
    program = {'closed': '2 (lam + mu)', 'consts': {'lam': '1', 'mu': '3/2'}}
    top = {'size': {'b': 100}}
    assert K.alpha({**top, 'headline': head('5', '5.000000000')}, program).startswith('ok: α = 5.000000000 = 2 (lam + mu)')
    assert K.alpha({**top, 'headline': head('unknown', 'unknown')}, program).startswith('unknown')
    assert K.alpha({'size': {}}, program).startswith('unmeasured')
    assert K.alpha({'size': {}, 'headline': head('5', '5.000000000')},
                   {'closed': None, 'consts': {}}).startswith('ok: α = 5.000000000 (no closed')
    assert K.alpha({'size': {}, 'headline': head('5', '5.000000000')},
                   {'closed': 'sigma1', 'consts': {}}).startswith('ok: α = 5.000000000 (the closed form')


def test_a_closed_form_that_another_member_has_passes_and_a_headline_off_it_differs():
    program = {'closed': '2 (lam + mu)', 'consts': {'lam': '1', 'mu': '3/2'}}
    better = head('4', '4.000000000', {'realization': 'the route', 'alpha': '5', 'alphaDecimal': '5.000000000'})
    got = K.alpha({'size': {}, 'headline': better}, program)
    assert got.startswith('ok: "the route" has α = 2 (lam + mu) = 5.000000000; the headline is 4.000000000')
    assert K.alpha({'size': {}, 'headline': head('4', '4.000000000')}, program).startswith('differs: α = 4.000000000, below')
    assert K.alpha({'size': {}, 'headline': head('6', '6.000000000')}, program).startswith('differs: α = 6.000000000, above')


# ---------------------------------------------------------------- the expected file

def test_a_break_is_recorded_with_its_reason_or_unrecorded():
    old = {'p [sweep]': {'criteria': {'depth': 'unfitted: x', 'columns': 'ok'}, 'reasons': {'depth': 'log terms'}}}
    same = [{'program': 'p', 'mode': 'sweep', 'criteria': {'depth': 'unfitted: x', 'columns': 'ok'}}]
    assert T.merged(same, old, False)['p [sweep]']['reasons'] == {'depth': 'log terms'}
    changed = [{'program': 'p', 'mode': 'sweep', 'criteria': {'depth': 'unfitted: y', 'columns': 'ok'}}]
    assert T.merged(changed, old, False)['p [sweep]']['reasons'] == {'depth': T.UNRECORDED}
    new = [{'program': 'q', 'mode': 'sweep', 'criteria': {'flat': 'grows: nodes'}}]
    assert T.merged(new, old, False) == {'q [sweep]': {'criteria': {'flat': 'grows: nodes'},
                                                       'reasons': {'flat': T.UNRECORDED}}}
    assert set(T.merged(new, old, True)) == {'p [sweep]', 'q [sweep]'}


def test_readback_counts_the_file_as_written():
    """L05 at N = 2^100: the geometric tail's angles below half the least subnormal are written 0.0 and the gate stays.
    afterPasses counts the file as written, each such literal the identity, so the file alone recounts
    the report: the readback must not recount them as rotations.
    The lemma's count, as built, keeps them rotations."""
    import re
    import json
    import corpus_compile as C
    from marble_quantum._native import compiler
    from marble_quantum.syntax import core_mlir
    report, files, _, _ = compiler.compile(core_mlir.program(C.checked('L05')), {'N': [str(2 ** 100)]}, {}, False, False,
                                           True)
    c = next(c for c in json.loads(report)['circuits'] if c['headline'] in ('least α', 'both'))
    got = K.readback({'circuit': c}, dict(files))
    assert got.startswith('ok: '), got
    assert re.search(r'\(-?0\.0\)', dict(files)[c['file']]), 'no angle written 0.0: the case no longer covers it'
    assert c['afterPasses']['r'] < c['r'], c


def test_a_partial_run_replaces_its_programs_in_the_record_and_keeps_the_others():
    """A partial run keeps the record's other programs."""
    def run(name, steps):
        return {'program': name, 'mode': 'sweep', 'rungs': [], 'criteria': {'compiles': 'ok'}, 'steps': steps}
    old = [run('corpus:L01', 1), run('eval:R11#0/beam', 2), run('corpus:L02', 3)]
    new = T.merged_record(old, [run('eval:R11#0/beam', 20), run('corpus:L99', 4)])
    assert [(r['program'], r['steps']) for r in new] == [('corpus:L01', 1), ('eval:R11#0/beam', 20), ('corpus:L02', 3),
                                                        ('corpus:L99', 4)]
