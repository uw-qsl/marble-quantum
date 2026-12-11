"""The cost models from the front end (`marble compile --cost`, the bindings' `cost=`): each
model's resources against a count of the lowered circuit's file made here, gate by gate (qasm_count: no code of the
compiler's), on a spread of programs (dense blocks, the loaders, the fused sum and compression, maps, the Fourier and
Walsh constructions, anchored families, the FEM gather, multiply controlled gates under controls) and the coupling
(each coupled result lowered, so the compiler's own lemma check runs on it under every model); the model's arithmetic
(T + m·R, T + C + (2m + 1)·R, a synthesis' m·R T and (m + 1)·R Cliffords); no flag and t+r the same bytes; the same
program twice the same report; the flag's reader in the CLI and the bindings, and its errors; the trace."""
import json
import subprocess

import pytest

import corpus_compile as C
import marble_quantum as marble
import qasm_count
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir
from native_override import FRONT_END, FRONT_END_ENV
from test_coupling_route import PROGRAM as COUPLING, code
import work_measure

# corpus programs by construction: dense blocks, loaders, the fused sum beside compression, maps, the Fourier and Walsh
# constructions, anchored families, the FEM gather and classes, product over bits, and multiply controlled gates
SPREAD = ['L22', 'L31', 'W02', 'L05', 'L12', 'L20', 'L17', 'L11', 'L14', 'L23', 'L25', 'L41', 'L07', 'L08', 'L32',
          'L29', 'L36', 'L16', 'L19', 'L30']
MODELS = ['t@1e-10', 'clifford+t@1e-10', 'clifford+t@1e-3', 't@1/1024']


def compiled(name, cost=None, lower=True):
    """(report, files) of a corpus program at its smallest target size."""
    point = C.target_points(name)[0]
    kwargs = {} if cost is None else {'cost': cost}
    report, files, diagnostics, failed = compiler.compile(core_mlir.program(C.checked(name)),
                                                          {p: [str(v)] for p, v in point.items()}, C.consts(name),
                                                          False, C.exploratory(name), lower, **kwargs)
    assert not failed, diagnostics
    return work_measure.without_count(json.loads(report)), dict(files)


def headline_of(report, circuit):
    return next(r for r in report['frontier'] if r['headline'] in (circuit['headline'], 'both'))


def check_model(report, files):
    """Each circuit's T, R and Cliffords recounted from its file, its model's cost of them, and an exact lemma's
    counts the circuit's; each result's cost and synthesis by the model's weights."""
    model = report['costModel']
    m = int(model['rotationT'])
    cliffords = model['rotationCliffords'] is not None
    assert (int(model['rotationCliffords']) == m + 1) if cliffords else True
    weight = 2 * m + 1 if cliffords else m
    assert model['measure'] == (f'T + C + {weight}·R' if cliffords else f'T + {weight}·R')
    for r in report['frontier']:
        mc = r['model']
        assert (mc['cliffords'] is None) == (not cliffords) and (mc['synthesisCliffords'] is None) == (not cliffords)
        for k, t in enumerate(r['t']['at']):
            if t == 'unknown':
                continue
            t, rr = int(t), int(r['r']['at'][k])
            c = int(mc['cliffords']['at'][k]) if cliffords else 0
            assert int(mc['cost']['at'][k]) == t + c + weight * rr
            assert int(mc['synthesisT']['at'][k]) == m * rr
            if cliffords:
                assert int(mc['synthesisCliffords']['at'][k]) == (m + 1) * rr
    for circuit in report['circuits']:
        if circuit['file'] is None:
            assert circuit.get('model') is None
            continue
        t, r, c = qasm_count.counts(files[circuit['file']])
        after = circuit['model']['afterPasses']
        assert (t, r) == (circuit['afterPasses']['t'], circuit['afterPasses']['r'])
        assert after['cliffords'] == (c if cliffords else None)
        assert int(after['cost']) == t + (c if cliffords else 0) + weight * r
        head = headline_of(report, circuit)
        built = circuit['model']['built']
        k = circuit['target']
        if head['countsAre'][k] == 'exact':  # the lemma is the circuit as built (and so pricing's T, R, C)
            assert int(head['t']['at'][k]) == circuit['t'] and int(head['r']['at'][k]) == circuit['r']
            assert int(head['model']['cost']['at'][k]) == int(built['cost'])
            if cliffords:
                assert int(head['model']['cliffords']['at'][k]) == built['cliffords']
        elif head['countsAre'][k] == 'written':
            assert int(head['t']['at'][k]) == t and int(head['r']['at'][k]) == r
            assert head['model']['cost']['at'][k] == after['cost']
            if cliffords:
                assert int(head['model']['cliffords']['at'][k]) == c
        else:  # a bound: the model's cost at least the circuit's (the compiler's own check, here from the report)
            assert head['countsAre'][k] == 'upper bounds'
            assert int(head['model']['cost']['at'][k]) >= int(built['cost'])


@pytest.mark.parametrize('name', SPREAD)
@pytest.mark.parametrize('cost', MODELS)
def test_each_models_resources_are_the_circuits(name, cost):
    check_model(*compiled(name, cost))


@pytest.mark.parametrize('name', ['L22', 'L16', 'L17', 'L25', 'L05'])
def test_no_flag_and_t_plus_r_are_the_same_bytes(name):
    assert compiled(name) == compiled(name, 't+r')
    report, _ = compiled(name)
    assert 'costModel' not in report and all('model' not in r for r in report['frontier'])
    assert all('model' not in c for c in report['circuits'])


@pytest.mark.parametrize('cost', ['t+r', *MODELS])
def test_the_same_program_twice_is_the_same_report(cost):
    assert compiled('L16', cost) == compiled('L16', cost)


@pytest.mark.parametrize('cost', ['t+r', 't@1e-10', 'clifford+t@1e-10'])
def test_the_couplings_results_are_their_lemmas_under_each_model(cost):
    """D1Q5's second-order Carleman matrix at ω = 3/2: every coupled result lowered (the compiler checks each circuit
    against its lemma, the Cliffords too where counted) and one column simulated; the coupled results are the same
    under t+r and t@ε (the same dominance) and kept where Cliffords count."""
    text = core_mlir.program(marble.check_source(COUPLING))
    report, runs, diagnostics = compiler.simulate_columns(text, {}, {'omega': '3/2'}, [code(0)], frontier='coupled',
                                                          cost=cost)
    report = json.loads(report)
    coupled = [r for r in report['frontier'] if r['realization'].startswith('coupled')]
    assert len(coupled) >= 3, diagnostics
    assert all(run[3] == '' for run in runs), [run[3] for run in runs]
    if cost != 't+r':
        assert report['costModel']['name'] == cost
        # its headlines' files recounted, as the corpus's are
        report, files, diagnostics, failed = compiler.compile(text, {}, {'omega': '3/2'}, cost=cost)
        assert not failed, diagnostics
        check_model(json.loads(report), dict(files))


def test_the_second_headline_follows_the_cost():
    """L22: dense⟨σ₁⟩ (0 T, 6 R) is both headlines under t+r; under t@1e-10 the sum of products (14 T, 4 R) is the
    least α·(T + 100·R), written as its .cost.qasm."""
    plain, files = compiled('L22')
    assert [c['headline'] for c in plain['circuits']] == ['both']
    fine, files = compiled('L22', 't@1e-10')
    assert [c['headline'] for c in fine['circuits']] == ['least α', 'least α·(T + 100·R)']
    assert fine['circuits'][1]['file'].endswith('.cost.qasm') and fine['circuits'][1]['file'] in files
    second = fine['frontier'][1]
    assert (second['t']['at'], second['r']['at']) == (['14'], ['4'])


def test_the_bindings_read_a_model():
    assert compiler.cost_model('t@1e-10') == {
        'name': 't@1e-10', 'epsilon': '1/10000000000', 'measure': 'T + 100·R', 'headline': 'least α·(T + 100·R)',
        'rotationT': '100', 'rotationCliffords': None}
    assert compiler.cost_model('t+r') == {'name': 't+r', 'epsilon': None, 'measure': 'T + R', 'headline': 'least α·(T + R)',
                                          'rotationT': None, 'rotationCliffords': None}
    for bad, says in [('bogus', 'unknown cost model'), ('t', 'needs ε'), ('t@0', 'not in (0, 1)'),
                      ('t@1e-3x', 'exact decimal'), ('t+r@1e-3', 'takes no ε')]:
        with pytest.raises(ValueError, match=says.replace('(', r'\(').replace(')', r'\)')):
            compiler.cost_model(bad)
    with pytest.raises(compiler.CompilerError, match='unknown cost model'):
        compiler.compile(core_mlir.program(C.checked('L22')), {}, {}, cost='bogus')


def run_cli(tmp_path, *args):
    program = tmp_path / 'p.mb'
    program.write_text('param N >= 1\n[| 2 * [i == j] - [j == i + 1] - [i == j + 1] | i, j : Range N |]\n')
    return subprocess.run([*FRONT_END, 'compile', str(program), '-p', 'N=4', *args], capture_output=True, text=True,
                          env=FRONT_END_ENV)


def test_the_cli_flag(tmp_path):
    plain = run_cli(tmp_path, '-o', str(tmp_path / 'a'))
    named = run_cli(tmp_path, '--cost', 't+r', '-o', str(tmp_path / 'b'))
    assert plain.returncode == named.returncode == 0, plain.stderr + named.stderr
    for out in ('a', 'b'):
        assert (tmp_path / out / 'report.json').exists()
    assert sorted(p.name for p in (tmp_path / 'a').iterdir()) == sorted(p.name for p in (tmp_path / 'b').iterdir())
    for p in (tmp_path / 'a').iterdir():
        if p.name == 'report.json':
            reports = [work_measure.without_count(json.loads((tmp_path / out / p.name).read_text())) for out in 'ab']
            assert reports[0] == reports[1]
        else:
            assert p.read_bytes() == (tmp_path / 'b' / p.name).read_bytes(), p.name
    model = run_cli(tmp_path, '--cost', 'clifford+t@1e-10', '--trace', '-o', str(tmp_path / 'c'))
    assert model.returncode == 0, model.stderr
    report = json.loads((tmp_path / 'c' / 'report.json').read_text())
    assert report['costModel']['measure'] == 'T + C + 201·R'
    assert 'the cost model clifford+t@1e-10 (cost T + C + 201·R)' in model.stdout and ', cost = ' in model.stdout
    for bad, says in [('bogus', 'unknown cost model'), ('t@1.5', 'not in (0, 1)'), ('clifford+t', 'needs ε')]:
        run = run_cli(tmp_path, '--cost', bad, '-o', str(tmp_path / 'd'))
        assert run.returncode != 0 and 'error[usage]: argument --cost' in run.stderr and says in run.stderr, run.stderr
        assert not (tmp_path / 'd').exists()


@pytest.mark.parametrize('cost', ['t@1e-7', 't@1e-8', 't@1/100000000'])
def test_the_cli_checks_epsilon_under_the_requested_budget(tmp_path, cost):
    budget = math.Budget(number_bits=20)
    with pytest.raises(ValueError) as rejected:
        compiler.cost_model(cost, budget=budget)
    assert '[out of a resource: number_bits:' in str(rejected.value)
    out = tmp_path / 'out'
    run = run_cli(tmp_path, '--cost', cost, '--budget', 'number_bits=20', '-o', str(out))
    assert run.returncode != 0
    assert f'error[usage]: argument --cost: {rejected.value}' in run.stderr
    assert not out.exists()


@pytest.mark.parametrize("digits", [8, 16, 32, 100])
def test_decimal_scale_refuses_through_the_numeric_path(digits):
    cost = f"t@1.0e-{'9' * digits}"
    with pytest.raises(ValueError, match=r"\[out of a resource: number_bits:"):
        compiler.cost_model(cost)


@pytest.mark.parametrize("places", [1, 2, 4, 8, 16, 32, 64, 100])
def test_decimal_and_fraction_scales_have_the_same_bit_boundary(places):
    denominator = 10 ** places
    decimals = [f"t@1e-{places}", f"t@0.{'0' * (places - 1)}1", f"t@1/{denominator}"]
    for cost in decimals:
        budget = math.Budget(number_bits=denominator.bit_length())
        exact = compiler.cost_model(cost, budget=budget)
        assert exact['epsilon'] == f'1/{denominator}'
        with pytest.raises(ValueError, match=r"\[out of a resource: number_bits:"):
            compiler.cost_model(cost, budget=math.Budget(number_bits=denominator.bit_length() - 1))


@pytest.mark.parametrize("places", [16, 32, 64, 128, 256])
def test_decimal_exponent_cancels_written_places(places):
    budget = math.Budget(number_bits=4)
    expected = compiler.cost_model("t@1/10", budget=budget)
    for exponent in (f"+{places}", f"000{places}"):
        model = compiler.cost_model(f"t@0.{"0" * places}1e{exponent}", budget=budget)
        assert model["epsilon"] == expected["epsilon"]
        assert model["rotationT"] == expected["rotationT"]


@pytest.mark.parametrize("exponent", [2**24 - 1, 2**24 + 1, 2**100])
def test_decimal_domain_is_checked_before_scale_materialization(exponent):
    for mantissa in ("0", "1", "0.001"):
        budget = math.Budget(number_bits=4, compilation_steps=0)
        with pytest.raises(ValueError, match=r"not in \(0, 1\)"):
            compiler.cost_model(f"t@{mantissa}e+{exponent}", budget=budget)


@pytest.mark.parametrize("exponent", [1024, 2**20, 2**24 - 1, 2**24 + 1, 10**9])
def test_decimal_scale_materialization_is_charged(exponent):
    budget = math.Budget(number_bits=4 * exponent + 1, compilation_steps=0)
    with pytest.raises(ValueError, match="compilation_steps"):
        compiler.cost_model(f"t@1e-{exponent}", budget=budget)


@pytest.mark.parametrize("exponent", [2**60, 2**100])
def test_a_scale_beyond_the_maximum_numeric_allowance_stays_compact(exponent):
    budget = math.Budget(number_bits=math.budget_maximum("number_bits"), compilation_steps=0)
    with pytest.raises(ValueError, match="number_bits"):
        compiler.cost_model(f"t@1e-{exponent}", budget=budget)


def test_a_small_scale_fits_within_a_fraction_of_one_step():
    budget = math.Budget(number_bits=64, compilation_steps=0)
    assert compiler.cost_model("t@1e-8", budget=budget)["epsilon"] == "1/100000000"
