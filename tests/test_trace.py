"""The compile trace (frontend/marble_quantum/trace.py, trace_stages.py): the report's counts of each rule and
each exploration rule, the glossary for the rules, constructions, combinators and cost models the compiler can report,
each with a sentence and an example, the stages of `marble compile --trace`, and the command."""
import json
import re
from fractions import Fraction
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum import trace, trace_stages
from marble_quantum.syntax import core_mlir
from native_override import FRONT_END, FRONT_END_ENV

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / 'compiler' / 'lib'
RULE_PROGRAMS = ROOT / 'tests' / 'programs' / 'rules'


def compiled(source, targets=None, **options):
    from marble_quantum._native import compiler
    report, *_ = compiler.compile(core_mlir.program(marble.check_source(source)), targets or {}, {}, False, False,
                                  False, **options)
    return json.loads(report)


def test_every_registered_rule_is_in_the_glossary_and_no_other():
    from marble_quantum._native import compiler

    assert set(compiler.rules()) == set(trace.RULES)


def test_every_registered_construction_is_in_the_glossary_and_no_other():
    from marble_quantum._native import compiler

    assert set(compiler.construction_names()) == set(trace.CONSTRUCTIONS)


def test_every_registered_exploration_rule_is_in_the_glossary_and_no_other():
    from marble_quantum._native import compiler

    assert set(compiler.exploration_rule_names()) == set(trace.EXPLORATION_RULES)


def test_every_combinator_the_realization_writes_is_in_the_glossary():
    text = (LIB / 'Compile' / 'Describe.cpp').read_text()
    block = text[text.index('std::string_view partName'):]
    block = block[:block.index('\n}\n')]
    assert set(re.findall(r'return "([^"]+)"', block)) == set(trace.COMBINATORS)


def test_every_cost_model_the_reader_takes_is_in_the_glossary_and_no_other():
    """CostModel.cpp's names (t+r alone, the others with their ε) against the glossary's."""
    names = set(re.findall(r'model == "([^"]+)"', (LIB / 'Select' / 'CostModel.cpp').read_text()))
    assert {n if n == 't+r' else f'{n}@ε' for n in names} == set(trace.COST_MODELS)
    assert trace.cost_model_kind('clifford+t@1/1024') == 'clifford+t@ε' and trace.cost_model_kind('t+r') == 't+r'


@pytest.mark.parametrize('table', [trace.RULES, trace.EXPLORATION_RULES, trace.CONSTRUCTIONS, trace.COMBINATORS,
                                   trace.COST_MODELS])
def test_each_entry_is_a_sentence_and_an_example(table):
    for name, (what, example) in table.items():
        assert what[0].isupper() and what.endswith('.') and len(what) <= 200, name
        assert example and example.endswith('.') and len(example) <= 120, name


FIRES = sorted(RULE_PROGRAMS.glob('*-fires.mb'))


def rule_of(path):
    """A rules program's rule, by its first comment line (`The rule `x` fires`)."""
    return re.search(r'The rule `([^`]+)`', path.read_text()).group(1)


@pytest.mark.parametrize('path', FIRES, ids=lambda p: p.stem)
def test_a_rules_program_that_fires_counts_its_rule(path):
    pytest.importorskip('marble_quantum._native')
    source = path.read_text()
    counts = compiled(source, {'N': ['2']} if 'param N' in source else {})['trace']
    name = rule_of(path)
    if name in trace.RULES:
        assert counts['rules'][name] > 0, counts
    else:
        assert counts['explorationRules'][name] > 0, counts  # e-nodes added by this rule
        control = path.with_name(path.name.replace('-fires.mb', '-not.mb')).read_text()
        quiet = compiled(control, {'N': ['2']} if 'param N' in control else {})['trace']['explorationRules']
        assert quiet[name] == 0, quiet


def test_the_constant_is_taken_out_once_and_the_identity_needs_no_rule():
    pytest.importorskip('marble_quantum._native')
    assert compiled('param N >= 1\n[| 3 * [i == j] | i, j : Range N |]\n', {'N': ['2']})['trace']['rules'] == {
        'constant extraction': 1}
    assert compiled('param N >= 1\n[| [i == j] | i, j : Range N |]\n', {'N': ['2']})['trace']['rules'] == {}


def test_an_exploration_rules_pieces_count_their_reduction_rules():
    """The trace counts reductions of the families opened by offsets in addition to the seed reductions."""
    pytest.importorskip('marble_quantum._native')
    source = 'param N >= 1\n[| 3 * [i <= j] | i, j : Range N |]\n'
    sizes = {'N': ['2']}
    trace_ = compiled(source, sizes)['trace']
    control = compiled(source, sizes, without_rules=['offsets'])['trace']
    detail = ('Offsets should add exactly two scale floats.',
              control, trace_)
    assert trace_['explorationRules']['offsets'] > 0 and control['explorationRules']['offsets'] == 0, detail
    assert trace_['rules']['constant extraction'] == 4, detail
    assert trace_['rules']['scale floating'] == control['rules'].get('scale floating', 0) + 2, detail
    assert set(trace_['rules']) == {'constant extraction', 'scale floating'}, detail


def test_each_exploration_rule_is_reported_in_order_even_when_it_adds_nothing():
    pytest.importorskip('marble_quantum._native')
    exploration_rules = compiled('param N >= 1\n[| [i == j] | i, j : Range N |]\n', {'N': ['2']})['trace']['explorationRules']
    assert list(exploration_rules) == list(trace.EXPLORATION_RULES) and all(v == 0 for v in exploration_rules.values())


def test_the_parts_of_a_headline_are_named_in_the_glossary():
    pytest.importorskip('marble_quantum._native')
    report = compiled('param N >= 1\n[| 3 * [i <= j] | i, j : Range N |]\n', {'N': ['2']})
    head = report['frontier'][0]
    assert head['parts'] and '·' in head['parts']
    assert all(p in trace.CONSTRUCTIONS or p in trace.COMBINATORS for p in head['parts'])


def stages(report: dict, qasm=None) -> trace_stages.Stages:
    return trace_stages.Stages(name='p.mb', written='W', expanded='E', typed='T', core='C', cut='N ≥ 2', normal='NF',
                               report=report, qasm=qasm)


def synthetic() -> dict:
    alpha = {'expression': '3', 'decimal': ['3.000000000']}
    return {'targets': [{'N': '2'}], 'trace': {'rules': {'entry sum': 1, 'constant extraction': 2},
                                               'explorationRules': {'windows': 0, 'merging': 3}},
            'frontier': [{'headline': 'both', 'realization': '3 · map⟨x ↦ x + 1⟩', 'parts': ['·', 'map'],
                          'alpha': alpha, 't': {'at': ['4']}, 'r': {'at': ['0']}, 'qubits': {'at': ['2']},
                          'countsAre': ['exact'], 'efficient': True},
                         {'headline': '', 'realization': 'other', 'parts': ['dense'], 'alpha': alpha,
                          't': {'at': ['9']}, 'r': {'at': ['1']}, 'qubits': {'at': ['3']},
                          'countsAre': ['upper bounds'], 'efficient': False,
                          'blockers': [{'piece': '⟦x⟧', 'fallback': 'entry loader', 'tPlusRUpperBound': '2^N',
                                        'route': ''}]}],
            'circuits': [{'target': 0, 'headline': 'both', 'file': '', 'refusal': 'past the gates budget'}]}


def test_the_trace_reads_reduction_exploration_the_frontier_and_the_circuits():
    report = synthetic()
    text = trace_stages.explain(stages(report))
    assert text.startswith('The compilation of p.mb at N = 2, stage by stage')
    assert 'Stages 1 to 9 are symbolic in the parameters' in text and '(N ≥ 2)' in text
    assert text.index('constant extraction ×2') < text.index('entry sum ×1')  # most applied first
    assert 'merging (+3)' in text and 'windows' not in text  # a rule that added nothing is left out
    assert "at N = 2: α = 3.000000000, T = 4, R = 0, qubits = 2: the circuit's counts" in text
    assert '- other' in text and ('T = 9, R = 1, qubits = 3: priced upper bounds '
                                  '(the circuit as built has at most this T + R and these qubits)') in text
    assert 'exact expressions' not in text  # an expression is exact even where the count it gives is a bound
    assert '    certified efficient: its gates polylog in the parameters' in text
    assert '    not efficient: ⟦x⟧ by a fallback, the entry loader, with T + R at most 2^N' in text
    built = text[text.index('The selected block encodings, the least α'):]
    assert trace.CONSTRUCTIONS['map'][1] in built and trace.COMBINATORS['·'][0] in built
    assert '- other' not in built and trace.CONSTRUCTIONS['dense'][0] not in built  # the headlines' parts only
    assert '- at N = 2, least α and least α·(T + R): no circuit: past the gates budget' in text
    assert '- none written.' in text
    assert 'cost model' not in text and 'cost =' not in text  # the default model says nothing more
    report['costModel'] = {'name': 't@1e-10', 'measure': 'T + 100·R', 'headline': 'least α·(T + 100·R)'}
    report['frontier'][0]['model'] = {'cost': {'at': ['4']}}
    text = trace_stages.explain(stages(report))
    assert '- the cost model t@1e-10 (cost T + 100·R): ' + trace.COST_MODELS['t@ε'][0] in text
    assert "at N = 2: α = 3.000000000, T = 4, R = 0, qubits = 2, cost = 4: the circuit's counts" in text
    assert '[least α and least α·(T + 100·R)]' in text
    report['frontier'][0]['countsAre'] = ['written']
    assert 'qubits = 2, cost = 4: counted from the written circuit' in trace_stages.explain(stages(report))


def certified(*at_sizes: tuple) -> dict:
    """A frontier member's certificate in the report's layout, every field an array over the sizes, from each size's
    (rule, lo, tight claim)."""
    rules, los, claims = zip(*at_sizes)
    unknown = ['unknown'] * len(at_sizes)
    def bound(rule, decimal):
        return {'expression': unknown, 'rule': list(rule), 'validFrom': [{} for _ in rule], 'at': unknown,
                'decimal': list(decimal), 'ball': unknown, 'also': [[] for _ in rule]}
    return {'lo': bound(rules, los), 'hi': bound([None] * len(rules), unknown), 'ratio': {'low': unknown, 'high': unknown},
            'verdicts': {'tight': {field: [c.get(field) for c in claims] for field in ('verdict', 'constant', 'witness',
                                                                                      'from')},
                         'bounded': {'verdict': unknown, 'witness': [None] * len(rules)}, 'tried': [[] for _ in rules]}}


def test_the_trace_says_how_close_each_headline_is_to_sigma1():
    report = synthetic()
    report['frontier'][0] |= {'headline': 'least α'} | certified(('Ritz over 2 vectors', '2.500000000',
                                                                  {'verdict': 'yes', 'constant': '1', 'from': {}}))
    report['frontier'][1] |= {'headline': 'least α·(T + R)'} | certified(
        ('Ritz over 2 vectors', '2.500000000', {'verdict': 'yes', 'constant': '2.0625', 'from': {'N': '8'}}))
    text = trace_stages.explain(stages(report))
    assert 'σ₁ ≥ lo, by Ritz over 2 vectors:\n    at N = 2: lo = 2.500000000' in text
    assert '    least α: α = σ₁, the least α any block encoding has\n' in text
    assert '    least α·(T + R): α ≤ 2.0625 · σ₁, for N ≥ 8\n' in text
    # no claim, no line
    report['frontier'][1] |= certified(('Ritz over 2 vectors', '2.500000000', {'verdict': 'unknown'}))
    assert 'least α·(T + R): α' not in trace_stages.explain(stages(report))


def test_the_trace_gives_each_sizes_rule_and_claim_where_the_sizes_differ():
    # each size certified on its own: an entry at N = 2, Ritz at N = 8, and a tight claim at N = 8 only
    report = synthetic()
    report['targets'] = [{'N': '2'}, {'N': '8'}]
    for m in report['frontier']:
        m |= {'alpha': {'expression': '3', 'decimal': ['3.000000000'] * 2}, 't': {'at': ['4', '4']},
              'r': {'at': ['0', '0']}, 'qubits': {'at': ['2', '2']}, 'countsAre': m['countsAre'] * 2}
    report['frontier'][0] |= {'headline': 'least α'} | certified(
        ('its entry at the first row and the first column', '1.000000000', {'verdict': 'unknown'}),
        ('Ritz over 2 vectors', '2.500000000', {'verdict': 'yes', 'constant': '2', 'from': {'N': '8'}}))
    text = trace_stages.explain(stages(report))
    assert ('σ₁ ≥ lo, by the rule the certificate finds at each size:\n    at N = 2: lo = 1.000000000 (by its entry at '
            'the first row and the first column); at N = 8: lo = 2.500000000 (by Ritz over 2 vectors)\n') in text
    assert '    least α, at N = 8: α ≤ 2 · σ₁, for N ≥ 8\n' in text and 'least α, at N = 2' not in text


def test_the_trace_keeps_each_family_constant_with_its_own_threshold():
    report = synthetic()
    report['targets'] = [{'N': '1024'}, {'N': '3'}]
    for member in report['frontier']:
        member.update({'alpha': {'expression': '4', 'decimal': ['4', '4']}, 't': {'at': ['116', '116']},
                       'r': {'at': ['0', '0']}, 'qubits': {'at': ['14', '14']}, 'countsAre': member['countsAre'] * 2})
    report['frontier'][0] |= {'headline': 'least α'} | certified(
        ('entry', '2', {'verdict': 'yes', 'constant': '2', 'from': {}}),
        ('Ritz', '3.414213562', {'verdict': 'yes', 'constant': '1.0625', 'from': {'N': '6'}}))
    text = trace_stages.explain(stages(report))
    assert '    least α, across the family: α ≤ 1.0625 · σ₁, for N ≥ 6; α ≤ 2 · σ₁' in text


@pytest.mark.parametrize('size_count', [2, 4, 8, 16])
def test_the_trace_reads_each_headlines_family_proofs_once(size_count):
    class VerdictRows(list):
        visits = 0

        def __iter__(self):
            for row in super().__iter__():
                self.visits += 1
                yield row

    report = synthetic()
    report['targets'] = [{'N': str(n)} for n in range(3, 3 + size_count)]
    rows = []
    for member, headline in zip(report['frontier'], ('least α', 'least α·(T + R)'), strict=True):
        member['headline'] = headline
        member.update(certified(*[('entry', '2', {'verdict': 'yes', 'constant': '1.0625', 'from': {'N': '6'}})]
                                * size_count))
        tight = member['verdicts']['tight']
        tight['also'] = [[{'constant': '2', 'from': {}}], *([] for _ in range(size_count - 1))]
        tight['verdict'] = VerdictRows(tight['verdict'])
        rows.append(tight['verdict'])
    lines = trace_stages._certified(report)
    assert sum('α ≤ 1.0625 · σ₁, for N ≥ 6; α ≤ 2 · σ₁' in line for line in lines) == 2
    assert [row.visits for row in rows] == [size_count, size_count]


def test_the_trace_says_when_no_rule_bounds_sigma1(tmp_path):
    # the report of a result no rule reached: its rule null, its values unknown (pairing_levels at m = 1 printed
    # "σ₁ ≥ lo, by None" and "lo = unknown")
    report = synthetic()
    report['frontier'][0] |= {'headline': 'least α'} | certified((None, 'unknown', {'verdict': 'unknown'}))
    text = trace_stages.explain(stages(report))
    assert 'No lower bound on σ₁, its largest singular value, is certified' in text
    assert 'by None' not in text and 'lo = unknown' not in text and 'σ₁ ≥ lo' not in text
    # through the compiler: a sum over a family, which no rule of the certificate reads
    import subprocess
    pytest.importorskip('marble_quantum._native')
    run = subprocess.run([*FRONT_END, 'compile', str(ROOT / 'eval' / 'programs' / 'pairing_levels.mb'), '-p', 'm=1',
                          '--no-lower', '--trace', '-o', str(tmp_path)], capture_output=True, text=True,
                         env=FRONT_END_ENV)
    assert run.returncode == 0, run.stderr
    assert 'No lower bound on σ₁' in run.stdout and 'by None' not in run.stdout


def test_the_trace_reports_absent_parameters_rules_and_circuits():
    text = trace_stages.explain(trace_stages.Stages(
        name='p.mb', written='W', expanded='E', typed='T', core='C', cut='', normal='NF',
        report={'targets': [{}], 'trace': {'rules': {}, 'explorationRules': {'windows': 0}}, 'frontier': [], 'circuits': []},
        qasm=None))
    assert text.startswith('The compilation of p.mb, stage by stage') and 'symbolic' not in text
    assert 'efficient:' not in text  # at one fixed size every circuit is efficient
    assert 'Reduction: adjoints unfolded' in text and 'cut' not in text
    assert 'already in reduced form' in text and '- none.' in text and 'no circuit was found' in text
    assert 'lowering was off (--no-lower), or no circuit was found' in text


def test_the_trace_shows_a_circuits_declarations_and_counts_its_gates():
    qasm = ('OPENQASM 3.0;\ninclude "stdgates.inc";\n// output: data[0]\nqubit[1] data;\nbit m;\n'
            'h data[0];\nx data[0];\n')
    text = trace_stages.explain(stages(synthetic(), ('N=2.qasm', qasm)))
    assert '11. Emission: OpenQASM 3, N=2.qasm' in text and '    qubit[1] data;\n    bit m;\n' in text
    assert 'h data[0]' not in text and 'its 2 lines of gates: the whole circuit is N=2.qasm' in text


def test_the_shown_circuit_is_the_least_alphas_at_the_first_size_it_is_written_at():
    circuits = [{'headline': 'least α', 'file': ''}, {'headline': 'least α·(T + R)', 'file': 'a.cost.qasm'},
                {'headline': 'least α', 'file': 'b.qasm'}]
    assert trace_stages.shown({'circuits': circuits})['file'] == 'b.qasm'
    assert trace_stages.shown({'circuits': circuits[:2]})['file'] == 'a.cost.qasm'  # else the first written
    assert trace_stages.shown({'circuits': circuits[:1]}) is None


def test_compile_trace_prints_it_and_writes_trace_txt(tmp_path):
    import subprocess
    pytest.importorskip('marble_quantum._native')
    program = tmp_path / 'p.mb'
    program.write_text('param N >= 1\n[| 3 * [i <= j] | i, j : Range N |]\n')
    run = subprocess.run([*FRONT_END, 'compile', str(program), '-p', 'N=2', '--no-lower', '--trace', '-o',
                          str(tmp_path / 'out')], capture_output=True, text=True, env=FRONT_END_ENV)
    assert run.returncode == 0, run.stderr
    written = (tmp_path / 'out' / 'trace.txt').read_text()
    assert written == run.stdout and 'constant extraction ×4' in written
    plain = subprocess.run([*FRONT_END, 'compile', str(program), '-p', 'N=2', '--no-lower', '-o',
                            str(tmp_path / 'plain')], capture_output=True, text=True, env=FRONT_END_ENV)
    assert plain.returncode == 0 and not (tmp_path / 'plain' / 'trace.txt').exists() and plain.stdout == ''


@pytest.mark.parametrize('knob', ['exploration_nodes', 'attempt_steps', None])
def test_compile_trace_explains_exploration_stops(tmp_path, knob):
    import subprocess

    from test_exploration_limits import SIDES

    program = tmp_path / 'p.mb'
    program.write_text(SIDES)
    options = ['--budget', f'{knob}=0'] if knob else []
    run = subprocess.run([*FRONT_END, 'compile', str(program), '-p', 'N=4', '--no-lower', '--trace',
                          '-o', str(tmp_path), *options], capture_output=True, text=True, env=FRONT_END_ENV)
    assert run.returncode == 0, run.stderr
    assert (tmp_path / 'trace.txt').read_text() == run.stdout
    report = json.loads((tmp_path / 'report.json').read_text())
    stage = run.stdout.split('\n7. ', 1)[1].split('\n8. ', 1)[0]
    assert trace.exploration_rule_lines(report['trace'])[0] in stage
    if knob == 'exploration_nodes':
        assert report['explorationStopped'] == {'limit': knob}
        assert f'Raise {knob} with --budget {knob}=VALUE.' in stage
        assert stage.count(f'--budget {knob}=') == 1
    else:
        assert 'explorationStopped' not in report
        assert '--budget exploration_nodes=' not in stage
    attempts = report.get('explorationNotFinished', [])
    if knob == 'attempt_steps':
        assert attempts and all(entry['reason'] == knob for entry in attempts)
        for entry in attempts:
            line = f'- {entry["attempt"]}: {entry["reason"]}. {entry["advice"]}'
            assert line in stage
    else:
        assert not attempts and 'Unfinished exploration attempts' not in stage


def emitted(source, targets=None, budget=None):
    from marble_quantum._native import compiler
    limits = {} if budget is None else {'budget': budget}
    raw, files, diagnostics, failed = compiler.compile(core_mlir.program(marble.check_source(source)),
                                                       targets or {}, {}, False, False, True, **limits)
    assert not failed and files, diagnostics
    return json.loads(raw), dict(files)


def check_trace_bounds(report, circuit):
    """Match both labels on one line and independently round the report bounds upward to the trace's digits."""
    from decimal import Decimal
    from decimal_cases import rounded
    text = trace_stages.explain(stages(report))
    match = re.search(r'M/α.*?≤ ([.0-9e+-]+).*?‖α·block − M‖ ≤ ([.0-9e+-]+)', text)
    assert match and '3 significant digits' in text
    for displayed, field in zip(match.groups(), ('normalizedError', 'delta')):
        assert Fraction(displayed) == rounded(Fraction(circuit[field]['printed']), digits=3, direction='up')
        assert len(Decimal(displayed).as_tuple().digits) <= 3
        if Fraction(displayed) == 0:
            assert displayed == '0'


@pytest.mark.parametrize('scale', ('1/1000000000000', '1', '1000000000000'))
def test_scaled_phase_error_still_encloses_the_distance_in_matrix_units(scale):
    from decimal_cases import scalar_program, sqrt_enclosure
    import numpy as np
    from qasm_sim import block
    report, files = emitted(scalar_program(f'({scale})*(2+im)'))
    for qasm in files.values():
        assert np.max(np.abs(block(qasm) - np.eye(2) * ((2+1j)/np.sqrt(5)))) < 1e-14
    # Alternating series bounds on arctan(1/2), the phase of 2+i.
    low = sum((-1)**k * Fraction(1, (2*k+1) * 2**(2*k+1)) for k in range(100))
    high = low + Fraction(1, 201 * 2**201)
    for circuit in report['circuits']:
        written = Fraction(next(a['written'] for a in circuit['angles'] if a['gate'] == 'gphase'))
        gap = max(low - written, written - high, Fraction(0))
        assert gap > 0
        assert Fraction(circuit['delta']['printed']) >= Fraction(scale) * sqrt_enclosure(5)[0] * (gap - gap**3 / 24)


@pytest.mark.parametrize('value', ('(3+4*im)/5', '1'))
@pytest.mark.parametrize('scale', (Fraction(1), Fraction(1, 10**30), Fraction(10**150)))
def test_block_error_is_independent_of_matrix_scale(value, scale):
    import mpmath as mp
    import numpy as np
    from decimal_cases import scalar_program
    from qasm_exact import angled_lines, block

    source = scalar_program(f'({scale})*({value})')
    report, files = emitted(source)
    (circuit,) = report['circuits']
    (result,) = report['frontier']
    assert Fraction(result['alpha']['at'][0]) == scale
    want = np.eye(2) * (complex(0.6, 0.8) if value != '1' else 1)
    assert np.linalg.norm(float(scale) * want, 2) == pytest.approx(float(scale), abs=0)
    for reader in ('printed', 'doubles'):
        bound = Fraction(circuit['normalizedError'][reader])
        scaled = Fraction(circuit['delta'][reader])
        if value == '1':
            assert bound == scaled == 0
        else:
            assert 0 < bound < Fraction(1, 10**15)
            assert abs(scaled - scale * bound) <= scale * bound / 10**8  # outward enclosures, report rounding
        # Subtract before conversion to double: simulation roundoff in a double would swamp the angle error.
        with mp.workdps(80):
            ideal = mp.eye(2) * (mp.mpc(3, 4) / 5 if value != '1' else 1)
            for qasm in files.values():
                angles = [mp.mpf(w if reader == 'printed' else float(w)) for _, w in angled_lines(qasm)]
                difference = mp.matrix(block(qasm, angles)) - ideal
                assert np.linalg.norm(np.array(difference.tolist(), dtype=complex), 2) <= float(bound)
    check_trace_bounds(report, circuit)
    unit_report, _ = emitted(scalar_program(value))
    assert circuit['normalizedError'] == unit_report['circuits'][0]['normalizedError']


# Each size with the branch the default circuit_gates takes there: written at N = 100, withheld at N = 2^100.
@pytest.mark.parametrize('size, written', ((100, True), (2**100, False)))
def test_trick_trace_bounds_the_normalized_block_first(size, written):
    from marble_quantum._native import compiler, math
    from qasm_exact import headline_of
    source = (ROOT / 'tests' / 'integration_cases' / 'trick.mb').read_text()
    targets = {'N': [str(size)]}
    program = core_mlir.program(marble.check_source(source))
    text, files, diagnostics, failed = compiler.compile(program, targets, {}, False, False, True)
    assert not failed, diagnostics
    assert bool(files) == written, (size, diagnostics)
    if written:
        report = json.loads(text)
    else:
        # A counted file past the default circuit_gates is withheld; the message names the least limit that admits it:
        # one gate fewer still withholds it, and that limit writes it.
        needed = re.search(r'Raise circuit_gates to at least (\d+) with --budget circuit_gates=\1\.', diagnostics)
        assert needed, diagnostics
        least = int(needed.group(1))
        _, short, _, _ = compiler.compile(program, targets, {}, False, False, True,
                                          math.Budget(circuit_gates=least - 1))
        assert not short, least
        report, _ = emitted(source, targets, math.Budget(circuit_gates=least))
        [circuit] = report['circuits']
        assert circuit['afterPasses']['gates'] == least
    for circuit in report['circuits']:
        alpha = Fraction(headline_of(report, circuit)['alpha']['decimal'][0])
        for reader in ('printed', 'doubles'):
            bound = Fraction(circuit['normalizedError'][reader])
            assert 0 < bound < Fraction(1, 10**9)
            scaled = Fraction(circuit['delta'][reader])
            assert abs(scaled - alpha * bound) <= scaled / 10**8
        check_trace_bounds(report, circuit)


def test_a_scaled_error_out_of_range_keeps_the_block_bound():
    from decimal_cases import scalar_program
    report, _ = emitted(scalar_program('10^500*(2+im)'))
    (circuit,) = report['circuits']
    assert circuit['delta']['printed'] == 'unknown'
    assert 0 < Fraction(circuit['normalizedError']['printed']) < Fraction(1, 10**15)
    line, = (line for line in trace_stages.explain(stages(report)).splitlines() if '‖α·block − M‖' in line)
    assert 'unknown' in line and 'report.json' in line and '≤ unknown' not in line


def test_a_finite_error_at_the_binary64_limit_prints_a_finite_upper_bound():
    from decimal_cases import scalar_program
    # This scale puts the printed angle's enclosure at the greatest finite binary64 value.
    scale = 2**1024 * 30837060477052813
    report, _ = emitted(scalar_program(f'{scale}*(3+4*im)/5'))
    (circuit,) = report['circuits']
    # The phase is 2 arctan(1/2). Its alternating series through a negative term bounds it from below.
    angle_low = 2 * sum((-1)**k * Fraction(1, (2*k+1) * 2**(2*k+1)) for k in range(100))
    written = Fraction(circuit['angles'][0]['written'])
    gap = angle_low - written
    assert gap > 0
    assert Fraction(circuit['delta']['printed']) >= scale * (gap - gap**3 / 24)


def test_zero_alpha_measures_distance_from_the_ideal_circuit_block():
    from decimal_cases import scalar_program
    report, _ = emitted(scalar_program('0'))
    (circuit,) = report['circuits']
    assert report['frontier'][0]['alpha']['at'] == ['0']
    assert circuit['normalizedError'] == circuit['delta'] == {'printed': '0', 'doubles': '0'}
    text = trace_stages.explain(stages(report))
    assert 'ideal block' in text and 'M/α for α > 0' in text


def test_trace_rounds_outward_across_a_power_of_ten():
    from decimal_cases import scalar_program
    report, _ = emitted(scalar_program('1'))
    (circuit,) = report['circuits']
    circuit['normalizedError'] = {'printed': '9.990000000000001e-324', 'doubles': '0'}
    circuit['delta']['printed'] = '2.7300000000000001e+139'
    check_trace_bounds(report, circuit)
