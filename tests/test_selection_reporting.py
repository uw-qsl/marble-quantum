"""The selection report explains observed stops and shows routes at sizes where they apply."""
import re
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.cli import main
from marble_quantum.syntax import core_mlir
from marble_quantum.trace_stages import _frontier
from selection_coverage import compiled, selection_report
from test_anchored_complications_at_sizes import DIAGONALIZATION
from test_selection_coverage import diagonal, identity


ROOT = Path(__file__).resolve().parents[1]


def test_an_empty_attempt_list_makes_no_completeness_claim():
    report = compiled(identity(2))
    assert report['selectionNotFinished'] == []
    assert 'selectionExhaustive' not in report


@pytest.mark.parametrize('field,value,reason', [('attempt_steps', 0, 'attempt_steps'),
                                                ('candidates_per_class', 1, 'candidates_per_class')])
def test_a_configurable_stop_names_the_setting_in_the_report_and_trace(field, value, reason):
    report = compiled(diagonal(3), {field: value})
    stopped = [e for e in report['selectionNotFinished'] if e['reason'] == reason]
    assert stopped
    for entry in stopped:
        assert entry['advice'].count(f'--budget {field}=') == 1
        assert any(line.startswith(f'- {entry["attempt"]}: {reason}. {entry["advice"]}') and
                   f'--budget {field}=' in line for line in _frontier(report))


@pytest.mark.parametrize('sizes', [[3], [4], [3, 4], [4, 3]])
def test_size_restrictions_only_leave_frontier_members_that_apply(sizes):
    program = marble.check_file(ROOT / 'eval/programs/hubbard_torus_majorana.mb')
    text, *_ = compiler.compile(core_mlir.program(program), {'L': list(map(str, sizes))},
                                {'t': '1', 'u': '4'}, lower=False)
    report = selection_report(text)
    rows = [r for r in report['frontier'] if DIAGONALIZATION in r['realization']]
    assert bool(rows) == (4 in sizes)
    hints = report.get('sizeHints', [])
    assert any('L' in hint and 'power of two' in hint for hint in hints) == (sizes == [3])
    trace = '\n'.join(_frontier(report))
    assert all(hint in trace for hint in hints)
    if len(sizes) == 2:
        for row in rows:
            assert row['alpha']['at'][sizes.index(3)] == 'unknown'
            assert 'power of' in row['excludedAtSize'][sizes.index(3)]
        assert 'does not apply at this size' in trace


@pytest.mark.parametrize('size', [3, 4])
def test_a_varying_weight_does_not_suggest_changing_size(size):
    program = marble.check_file(ROOT / 'tests/integration_cases/varying_lattice_weight.mb')
    text, *_ = compiler.compile(core_mlir.program(program), {'L': [str(size)]}, lower=False)
    report = selection_report(text)
    rows = [r for r in report['frontier'] if DIAGONALIZATION in r['realization']]
    if size == 3:
        assert not rows  # the side is proved not to be a power of two
    else:
        assert rows and all(r['alpha']['decimal'] == ['unknown'] for r in rows)
    assert not report.get('sizeHints')


@pytest.mark.parametrize('recipe', [0, 10000000])
def test_cli_budget_matches_python_including_files(tmp_path, recipe):
    source = tmp_path / 'diagonal.mb'
    source.write_text(diagonal(3))
    out = tmp_path / 'circuits'
    assert main(['compile', str(source), '-o', str(out), '--budget', 'compilation_steps=20000000',
                 '--budget', f'attempt_steps={recipe}']) == 0
    text, files, _, failed = compiler.compile(core_mlir.program(marble.check_file(source)), {},
                                              budget=math.Budget(compilation_steps=20000000, attempt_steps=recipe))
    selection_report(text)
    assert not failed and (out / 'report.json').read_text() == text
    assert {f.name: f.read_text() for f in out.glob('*.qasm')} == dict(files)


def test_resource_diagnostic_names_the_budget_flag():
    with pytest.raises(compiler.CompilerError, match='Raise compilation_steps') as refused:
        compiler.compile(core_mlir.program(marble.check_source(diagonal(3))), {}, budget=math.Budget(compilation_steps=0))
    assert str(refused.value).count('--budget compilation_steps=') == 1


@pytest.mark.parametrize('extent,configurable', [(3, True), (2**22, False)])
def test_dense_size_limit_names_only_a_budget_that_can_help(extent, configurable):
    report = compiled(identity(extent), {'construction_plan_size': 9})
    reason = 'construction_plan_size' if configurable else 'fixed limit: register width in bits'
    [stop] = [e for e in report['selectionNotFinished'] if e['attempt'] == 'dense' and e['reason'] == reason]
    assert stop['advice'].count('--budget construction_plan_size=') == int(configurable)
    if not configurable:
        assert "register width in bits" in stop['advice'] and "fixed limit of 21" in stop['advice']


def test_compile_help_names_the_budget_settings(capsys):
    with pytest.raises(SystemExit) as done:
        main(['compile', '--help'])
    assert done.value.code == 0
    help_text = capsys.readouterr().out
    assert '--budget NAME=VALUE' in help_text
    for name, prop in vars(math.Budget).items():
        if isinstance(prop, property):
            assert name in help_text


@pytest.mark.parametrize('setting', ['misnamed=1', 'compilation_steps=-1', 'compilation_steps', 'number_bits=1.5', 'decider_degree=4294967296'])
def test_invalid_budget_is_a_usage_error(tmp_path, capsys, setting):
    path = tmp_path / 'matrix.mb'
    path.write_text(identity(2))
    assert main(['compile', str(path), '--budget', setting, '-o', str(tmp_path)]) != 0
    assert 'usage' in capsys.readouterr().err
    assert not (tmp_path / 'report.json').exists()


@pytest.mark.parametrize('bits', [4, 8])
def test_dense_norm_advice_identifies_the_precision_limit(bits):
    source = (ROOT / 'tests/integration_cases/precision_limited_norm.mb').read_text()
    report = compiled(source, {'number_bits': bits})
    [entry] = [e for e in report['selectionNotFinished']
               if (e['attempt'], e['reason']) == ('dense core', 'unresolved norm')]
    assert entry['advice'].count('--budget number_bits=') == 1
    raised = compiled(source, {'number_bits': bits * 1024})
    assert entry not in raised['selectionNotFinished']
    assert min(float(r['alpha']['decimal'][0]) for r in report['frontier']
               if r['alpha']['decimal'][0] != 'unknown') == 5
    assert any(r['alpha']['at'] == ['4'] for r in raised['frontier'])


@pytest.mark.parametrize('nodes', [100000, math.budget_maximum('construction_plan_size')])
def test_square_matrix_over_every_nodes_setting_names_the_need_and_ceiling(nodes):
    source = (ROOT / 'tests/integration_cases/square_past_node_range.mb').read_text()
    [entry] = [e for e in compiled(source, {'construction_plan_size': nodes})['selectionNotFinished']
               if e['attempt'] == 'square matrix']
    assert str(2**64) in entry['advice'] and str(math.budget_maximum('construction_plan_size')) in entry['advice']
    assert '--budget' not in entry['advice']


def test_marble_opt_checks_budget_options_before_reading_input():
    import subprocess

    from native_override import MARBLE_OPT

    if not MARBLE_OPT.exists():
        pytest.skip('marble-opt is unavailable')
    maxima = {name: maximum for name, _, maximum, *_ in math.budget_knobs()}
    for field in ('value_size', 'decider_degree', 'compilation_steps'):
        maximum = maxima[field]
        for value in (0, maximum - 1, maximum, maximum + 1, 2**63, 2**64 - 1, 10**100):
            run = subprocess.run(
                ['perl', '-e', 'alarm 30; exec @ARGV', '--', str(MARBLE_OPT), '--budget', f'{field}={value}', '-'],
                input='module {}', capture_output=True, text=True)
            if value <= maximum:
                assert run.returncode == 0, run.stderr
            else:
                assert run.returncode != 0
                assert f'--budget {field} exceeds its maximum of {maximum} (given {value}).' in run.stderr

    fixture = ROOT / 'compiler/test/attr-domain.mlir'
    run = subprocess.run(
        ['perl', '-e', 'alarm 30; exec @ARGV', '--', str(MARBLE_OPT), '--budget', 'value_size=0',
         '--marble-domain=L >= 1', str(fixture)], capture_output=True, text=True)
    assert run.returncode != 0
    assert '[out of a resource: value_size:' in run.stderr


@pytest.mark.parametrize('value', ['-1', str(math.budget_maximum('value_size') + 1), 'not-a-number', ''])
def test_budget_decimal_errors_match_in_both_commands(tmp_path, capsys, value):
    import subprocess

    from native_override import MARBLE_OPT

    if not MARBLE_OPT.exists():
        pytest.skip('marble-opt is unavailable')
    source = tmp_path / 'matrix.mb'
    source.write_text(identity(2))
    setting = f'value_size={value}'
    assert main(['compile', str(source), '--budget', setting, '-o', str(tmp_path)]) != 0
    python_error = capsys.readouterr().err.strip()
    opt = subprocess.run(
        ['perl', '-e', 'alarm 30; exec @ARGV', '--', str(MARBLE_OPT), '--budget', setting, '-'],
        input='module {}', capture_output=True, text=True)
    assert opt.returncode != 0
    with pytest.raises(ValueError) as rejected:
        math._set_budget_option(math.Budget(), 'value_size', value)
    assert opt.stderr.strip() == f'marble-opt: {rejected.value}'
    assert python_error == f'error[usage]: {rejected.value}'
    assert not (tmp_path / 'report.json').exists()


def test_a_matrix_extent_outside_the_fixed_integer_range_names_that_limit():
    extent = 2**65
    report = compiled(identity(extent))
    [entry] = [e for e in report['selectionNotFinished'] if e['attempt'] == 'square matrix']
    assert entry['reason'] == 'fixed limit: matrix extent'
    assert f'matrix extent of {extent}' in entry['advice']
    assert f'fixed limit of {2**64 - 1}' in entry['advice']


@pytest.mark.parametrize('bits', [1000, math.budget_maximum('number_bits')])
def test_power_past_every_bits_setting_names_the_need_and_ceiling(bits):
    ctx = math.Context(budget=math.Budget(number_bits=bits))
    error = ctx.evaluate(ctx.parse('2^K'), {ctx.param('K'): 2**64})
    assert error.site == 'math.power-bits'
    assert str(2**64 + 1) in error.message and str(math.budget_maximum('number_bits')) in error.message
    assert '--budget' not in error.message


@pytest.mark.parametrize('field,maximum', [(name, maximum) for name, _, maximum, *_ in math.budget_knobs()])
def test_budget_range_error_names_the_field_value_and_maximum(field, maximum):
    from marble_quantum.cli_compile import _budget
    from marble_quantum.diagnostics import MarbleError

    limits = math.Budget()
    for value in (0, maximum - 1, maximum):
        assert getattr(_budget([f'{field}={value}']), field) == value
        assert getattr(math.Budget(**{field: value}), field) == value
        setattr(limits, field, value)
        assert getattr(limits, field) == value

    for value in (maximum + 1, 2**63, 2**64 - 1, 10**100):
        with pytest.raises(MarbleError) as cli:
            _budget([f'{field}={value}'])
        with pytest.raises(ValueError) as constructor:
            math.Budget(**{field: value})
        with pytest.raises(ValueError) as setter:
            setattr(limits, field, value)
        assert cli.value.message.startswith("--budget ")
        assert str(constructor.value).startswith("Budget.")
        assert cli.value.message.removeprefix("--budget ") == str(constructor.value).removeprefix("Budget.")
        assert str(constructor.value) == str(setter.value)
        assert all(str(item) in str(cli.value) for item in (field, value, maximum))
        assert getattr(limits, field) == maximum


@pytest.mark.parametrize('sizes', [[3, 4], [4, 3]])
def test_proved_exclusions_have_their_own_target_slot(sizes):
    from certificate_check import ball, report_number
    from qasm_exact import value

    prog = marble.check_file(ROOT / 'eval/programs/hubbard_torus_majorana.mb')
    text, *_ = compiler.compile(core_mlir.program(prog), {'L': list(map(str, sizes))},
                                {'t': '1', 'u': '4'}, lower=False)
    report = selection_report(text)
    assert report['targets'] == [{'L': str(size)} for size in sizes]
    assert report['leastRequestedSizes'] == {'L': '3'}
    assert not report.get('sizeHints')
    for member in report['frontier']:
        for field in ('alpha', 't', 'r', 'qubits', 'gates', 'alphaCost', 'lo', 'hi'):
            cells = member[field]
            assert len(cells['at']) == len(sizes)
            for exact in cells['at']:
                if exact != 'unknown':
                    value(exact, report.get('expressions'))
            for decimal in cells['decimal']:
                report_number(decimal)
        for field in ('lo', 'hi'):
            for interval in member[field]['ball']:
                ball(interval)
        for end in ('low', 'high'):
            for decimal in member['ratio'][end]:
                report_number(decimal)
    rows = [r for r in report['frontier'] if {'stars', 'diagonalization'} & set(r['parts'])]
    assert rows
    for row in rows:
        assert list(row).index('excludedAtSize') + 1 == list(row).index('lo')
        assert len(row['verdicts']['tight']['verdict']) == len(row['excludedAtSize']) == 2
        assert 'power of two' in row['excludedAtSize'][sizes.index(3)]
        assert row['excludedAtSize'][sizes.index(4)] is None
        assert row['lo']['decimal'][sizes.index(3)] == 'unknown'
        for field in ['alpha', 't', 'r', 'qubits', 'lo']:
            assert row[field]['at'][sizes.index(3)] == 'unknown'


@pytest.mark.parametrize('bad', ['does not apply at this size', 'an explanation', ''])
@pytest.mark.parametrize('field,part', [('alpha', 'decimal'), ('lo', 'decimal'), ('hi', 'decimal'),
                                       ('ratio', 'low'), ('ratio', 'high')])
@pytest.mark.parametrize('slot', [0, 1])
def test_certificate_readers_reject_corrupt_numeric_cells(field, part, bad, slot):
    import frontier_soundness as F
    from certificate_check import report_number
    from integration_certificate import check_ratio
    row = compiled(identity(2))['frontier'][0]
    cells = row[field][part]
    cells.append(cells[0])
    cells[slot] = bad
    assert F.decimal(cells[slot]) == F.MALFORMED
    with pytest.raises(ValueError):
        report_number(cells[slot])
    if field == 'ratio':
        other = 'low' if part == 'high' else 'high'
        row['ratio'][other] *= 2
        with pytest.raises(ValueError):
            check_ratio(row, 1.0, 'corrupted certificate', slot)


@pytest.mark.parametrize('slot', [0, 1])
@pytest.mark.parametrize('bad', ['does not apply at this size', 'an explanation', ''])
def test_ball_and_exact_alpha_readers_reject_corruption(slot, bad):
    from certificate_check import ball
    from qasm_exact import QasmError, alpha_of
    report = compiled(identity(2))
    member = report['frontier'][0]
    for field in ('lo', 'hi'):
        cells = member[field]['ball'] * 2
        cells[slot] = bad
        with pytest.raises(ValueError):
            ball(cells[slot])
    member['alpha']['at'] *= 2
    member['alpha']['at'][slot] = bad
    with pytest.raises((QasmError, ValueError)):
        alpha_of(report, {'headline': member['headline'], 'target': slot})


@pytest.mark.parametrize('gate_limit', (0, math.Budget().circuit_gates))
@pytest.mark.parametrize('width', (63, 64, 100))
def test_priced_gate_refusal_reports_a_quote_beyond_the_setting_maximum(width, gate_limit):
    prog = marble.check_source('param n >= 2\n[| [i == j] / (i + 1) | i, j : Qubits n |]')
    text, files, diagnostics, failed = compiler.compile(
        core_mlir.program(prog), {'n': [str(width)]}, lower=True, budget=math.Budget(circuit_gates=gate_limit))
    assert not failed and not files, diagnostics
    report = selection_report(text)
    [row] = report['frontier']
    [job] = report['circuits']
    gates = row['gates']['at'][0]
    assert int(gates) > 2**64 - 1
    assert job['refusal'] and not job['file']
    maximum = math.budget_maximum('circuit_gates')
    assert f'it would have at most {gates} gates' in job['refusal']
    assert f'beyond the maximum setting of {maximum}' in job['refusal']
    assert '--budget circuit_gates=' not in job['refusal']


STOP_CASES = [
    ((ROOT / 'tests/integration_cases/cycle_kept.mb').read_text(), {}),
    ((ROOT / 'tests/programs/rules/selector-pushing-not.mb').read_text(), {}),  # assembly member restriction
    (diagonal(3), {'attempt_steps': 1, 'decision_steps': 1}),
    (diagonal(3), {'construction_plan_size': 9}), (diagonal(3), {'candidates_per_class': 1}),
    ((ROOT / 'tests/integration_cases/precision_limited_norm.mb').read_text(), {'number_bits': 8}),
    (identity(2**32), {'construction_plan_size': math.budget_maximum('construction_plan_size')}),
    (identity(2**65), {}),
    ((ROOT / 'tests/integration_cases/rotation_near_rounding_midpoint.mb').read_text(), {}),
    ((ROOT / 'tests/integration_cases/precision_limited_norm.mb').read_text(), {'number_bits': 128}),
    ((ROOT / 'tests/fault_cases/loader-complex-angle-undecided.mb').read_text(), {'attempt_steps': 1, 'decision_steps': 1}),
]


def test_the_causal_fixtures_reach_each_observed_source_reason():
    observed = {entry['reason'] for source, limits in STOP_CASES
                for entry in compiled(source, limits)['selectionNotFinished']}
    assert observed == {'attempt_steps', 'construction_plan_size', 'fixed limit: matrix extent',
                        'number_bits', 'fixed limit: register width in bits', 'unresolved norm', 'unproved cut',
                        'member restriction', 'scope restriction', 'candidates_per_class', 'unresolved decision',
                        'unwritable angle', 'cycle', 'largest_table'}


@pytest.mark.parametrize('source,limits', STOP_CASES)
def test_each_advised_setting_changes_the_stop_that_named_it(source, limits):
    from selection_coverage import budget
    ordinary = budget(limits)
    before = compiled(source, limits)
    fields = {name: getattr(ordinary, name) for name, prop in vars(math.Budget).items() if isinstance(prop, property)}
    larger = {k: min(max(v * 1024, v + 1), math.budget_maximum(k)) for k, v in fields.items()}
    raised = {}
    assert before['selectionNotFinished']
    for entry in before['selectionNotFinished']:
        options = re.findall(r'--budget (\w+)=(\d+|VALUE)\b', entry['advice'])
        assert entry['advice'].count('--budget ') == len(options) <= 1, entry
        name, need = options[0] if options else (None, 'VALUE')
        value = larger.get(name) if need == 'VALUE' else int(need)
        if (name, value) not in raised:
            raised[name, value] = compiled(source, (fields | {name: value}) if name else larger)
        assert (entry not in raised[name, value]['selectionNotFinished']) == bool(name), entry


@pytest.mark.parametrize('field', ['compilation_steps', 'value_size', 'unfolded_program_size', 'circuit_gates'])
def test_raising_the_named_field_changes_each_refusal(field):
    from selection_coverage import budget
    source = {'unfolded_program_size': ('def h(e) = e + transpose(e)\n'
                           'h(sum k : Range 2. h(sum l : Range 2. [| i + k + l + im*j | i,j : Range 2 |]))')}.get(field, diagonal(3))
    core = core_mlir.program(marble.check_source(source))

    def refusals(value):
        limits = budget({field: value})
        try:
            if field == 'unfolded_program_size':
                compiler.unfold(core, limits)
                return set()
            text, _, _, _ = compiler.compile(core, {}, budget=limits)
        except compiler.CompilerError as exc:
            return {str(exc)}
        return {c['refusal'] for c in selection_report(text)['circuits'] if c.get('refusal')}

    initial = refusals(0)
    assert initial
    for why in initial:
        settings = re.findall(r'--budget (\w+)=(\d+)\b', why)
        assert len(settings) == 1 and settings[0][0] == field, why
        assert why not in refusals(int(settings[0][1]))


@pytest.mark.parametrize('sizes', [(1, 2, 4), (4, 2, 1)])
def test_boundary_rows_are_excluded_only_outside_their_regime(sizes):
    prog = marble.check_file(ROOT / 'eval/programs/fem_q4_elasticity_beam.mb')
    text, *_ = compiler.compile(core_mlir.program(prog), {'m': list(map(str, sizes))}, lower=False)
    rows = [r for r in selection_report(text)['frontier'] if 'classes' in r['parts']]
    # Square Q4 mesh. Each axis has one element, two elements, or at least four,
    # respectively giving 1, 4, or 9 distinct boundary classes in the two-dimensional assembly.
    assert rows
    for row in rows:
        classes = int(re.search(r'classes⟨(\d+) classes', row['realization'])[1])
        for index, side in enumerate(sizes):
            in_regime = {1: side == 1, 4: side == 2, 9: side >= 4}[classes]
            assert bool(row['excludedAtSize'][index]) == (not in_regime)
            assert (row['alpha']['decimal'][index] != 'unknown') == in_regime


@pytest.mark.parametrize('exponent', [6, 16, 32])
def test_the_bits_needed_for_a_power_can_be_set_in_the_api(exponent):
    def power(bits):
        ctx = math.Context(budget=math.Budget(number_bits=bits))
        return ctx.evaluate(ctx.parse('2^K'), {ctx.param('K'): exponent})
    err = power(exponent)
    assert f'Raise number_bits to at least {exponent + 1} with --budget number_bits={exponent + 1}.' in err.message
    # The integer now fits. The rational result also counts the one-bit denominator.
    rational = power(exponent + 1)
    assert rational.site != err.site and f'--budget number_bits={exponent + 2}.' in rational.message
    assert power(exponent + 2) == 2**exponent
