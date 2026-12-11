"""Every refusal site is listed: the code's refusals, each made by a helper whose first
argument is its site, against the ledger tests/ledger/refusal_sites.tsv; a refusal made without its kind is found;
and the shape of a refusal is the same from marble_math through the bindings to the front end's report.

A site is the first string argument of `over_resource`, `Meter::over` (`.over(`), `refuse_undecided`, `refusal_text`
(C++), or of `diagnostics.refusal` (Python). Normalization's term work uses the same shared meter sites."""
import csv
import json
import re
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum import faults
from marble_quantum._native import compiler, math
from marble_quantum.compiler_errors import diagnostics
from marble_quantum.diagnostics import KINDS, MarbleError, Sources, refusal, render
from marble_quantum.syntax import core_mlir
from selection_coverage import stage_step_limits

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / 'tests' / 'ledger' / 'refusal_sites.tsv'
CALL = re.compile(r'\b(?:over_resource|refuse_undecided|refusal_text|over|refusal)\(\s*["\']([\w.-]+)["\']')
REPLAY = re.compile(r'\.site = "([\w.-]+)"')  # a refusal read again (the Lexer's marker), made where it was first
NORMALIZE = ('compiler/lib/Normalize', 'compiler/lib/Transforms/Normalize.cpp')
SOURCES = ('math/lib', 'math/include', 'compiler/lib', 'compiler/include', 'bindings', 'frontend/marble_quantum')


def files(*roots):
    for root in roots:
        path = ROOT / root
        yield from [path] if path.is_file() else sorted([*path.rglob('*.cpp'), *path.rglob('*.h'), *path.rglob('*.py')])


def code_sites(normalize: bool) -> dict[str, list[str]]:
    """Each site made in the code, with the files that make it."""
    out: dict[str, list[str]] = {}
    for file in files(*SOURCES):
        relative = str(file.relative_to(ROOT))
        if relative.startswith(NORMALIZE) != normalize or relative.endswith('Error.cpp'):
            continue
        text = file.read_text()
        for site in [*CALL.findall(text), *REPLAY.findall(text)]:
            out.setdefault(site, []).append(relative)
    return out


def table() -> dict[str, tuple[str, str]]:
    """The ledger's rows: site -> (kind, resource)."""
    rows = {}
    with LEDGER.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader((line for line in f if not line.startswith('#')), delimiter='\t'):
            assert row['site'] not in rows, f"{row['site']} is listed twice"
            rows[row['site']] = (row['kind'], row['resource'])
    return rows


def test_the_code_sites_are_the_listed_sites():
    listed = table()
    made = code_sites(normalize=False) | code_sites(normalize=True)
    assert made.keys() == listed.keys(), f"untracked or unused refusal sites: {sorted(made.keys() ^ listed.keys())}"


def test_each_listed_site_has_a_kind_and_a_resource():
    for site, (kind, resource) in table().items():
        assert kind in ('resource', 'undecided', 'target'), site
        assert (resource == 'none') == (kind != 'resource'), site


def test_a_refusal_is_made_by_its_helper_never_raw():
    """A budget_exceeded made without the helper has no kind and no amounts: found by name in the code, outside the
    helper's file and the comparisons of codes."""
    raw = re.compile(r'(?:code\s*=|fail\(|error\([^)]*,)\s*(?:marble::math::)?ErrorCode::budget_exceeded')
    for file in files(*SOURCES):
        relative = str(file.relative_to(ROOT))
        if relative.endswith('.py') or relative.endswith('Error.cpp'):
            continue
        text = file.read_text()
        for match in raw.finditer(text):
            # the Lexer's replay and Normalize's sites (listed below) are the only ones; this file has the replay marked
            assert relative.startswith(NORMALIZE) or relative.endswith('Lexer.cpp'), f'{relative}: {match.group(0)}'
    for file in files('frontend/marble_quantum'):
        text = file.read_text()
        if 'diagnostics.py' in str(file):
            continue
        assert not re.search(r"(?:error_at|MarbleError)\(\s*'too-large'", text), f'{file}: a too-large without refusal()'


def test_normalization_uses_the_marked_work_site():
    shared = code_sites(normalize=False)
    listed = table()
    assert shared['math.work'] and listed['math.work'][0] == 'resource'
    text = (ROOT / 'compiler/lib/Normalize/Terms.cpp').read_text()
    assert '.spend_ops(' in text
    assert 'refusal(spent.error())' in text
    assert 'writeRefusal(error.message)' in text
    assert 'mlir::emitError(here_) << "cannot normalize: " << message' in text


# ---------------------------------------------------------------- the shape, from marble_math to the report

def test_a_marble_math_refusal_has_its_kind_resource_and_amounts():
    ctx = math.Context(math.Domain('n >= 0'), math.Budget(compilation_steps=100))
    error = ctx.parse('(n + m + 1)^30')
    assert error.kind == 'out of a resource' and error.resource == 'compilation_steps' and error.allowed == 100
    assert error.site == 'math.work' and error.used is not None and error.used <= 100
    assert error.message.endswith(f' [out of a resource: compilation_steps: used {error.used}, allowed 100]')


def test_work_refused_in_the_standalone_obligations_report_names_the_stage():
    text = '''!m = !marble.matrix<[], []>
marble.program "" {
  marble.const @c
  %0 = marble.comp "i", "j" (#marble.scalar<"1 / (@c - 1)">) : !m
  marble.return %0 : !m
}
'''
    _, message, _ = compiler.obligations(text, budget=math.Budget(compilation_steps=1))
    assert 'during checking obligations' in message, message
    assert 'charged steps at ' in message and '--budget compilation_steps=' in message, message


def test_each_resource_names_its_amounts():
    big = math.Context(math.Domain(''), math.Budget(number_bits=64)).parse('9' * 40)
    assert (big.resource, big.allowed, big.site) == ('number_bits', 64, 'math.value-bits') and big.used == 3 * 39
    nodes = math.Context(math.Domain(''), math.Budget(value_size=10)).parse('(a + b + c + d)^6')
    assert (nodes.resource, nodes.allowed, nodes.site) == ('value_size', 10, 'math.nodes')
    deep = math.Context(math.Domain('')).parse('(' * 500 + '1' + ')' * 500)
    assert (deep.resource, deep.site, deep.allowed) == ('levels', 'math.levels', 403)
    degree = math.Context(math.Domain('n >= 0'), math.Budget(decider_degree=5)).parse('n^10 - 1')
    assert not isinstance(degree, math.Error) or degree.resource == 'decider_degree'


def test_an_undecided_refusal_is_not_a_resource():
    """d^(n - 1) on n >= 0: the exponent is not decided natural, so the power cannot be made: kind undecided, no
    resource, error.domain. The decider's own `unknown` is no error."""
    error = math.Context(math.Domain('n >= 0')).parse('d^(n - 1)')
    assert error.code == math.ErrorCode.domain and error.kind == 'undecided' and error.resource is None
    assert error.site == 'math.undecided-exponent'
    assert error.message == 'cannot decide n - 1 >= 0 on the domain {n >= 0} [undecided]'
    assert error.used is None and error.allowed is None


def test_the_compilers_refusal_ends_as_marble_maths_does():
    text = ('module {\n  marble.program "N >= 1" {\n    %0 = marble.comp "x", "y" (#marble.scalar<"((N + 1) * (N + 1)) * '
            '((N + 1) * (N + 1))">) : !marble.matrix<["N"], ["N"]>\n    marble.return %0 : !marble.matrix<["N"], ["N"]>\n'
            '  }\n}\n')
    with pytest.raises(compiler.CompilerError) as refused:
        compiler.unfold(text, math.Budget(text_size=12))
    message = str(refused.value)
    assert message.splitlines()[0].endswith(' [out of a resource: text_size: used 13, allowed 12]'), message
    [found] = diagnostics(message, Sources())
    assert (found.kind, found.resource, found.used, found.allowed) == ('out of a resource', 'text_size', 13, 12)


def chain_of_transposed_sums(depth: int) -> str:
    """A program whose unfolding copies each of `depth` nested sums twice (each read itself and transposed: def h(e) = e
    + transpose(e) around each), 2^depth copies of the innermost."""
    body = '[| ' + ' + '.join(['i'] + [f'k{d}' for d in range(depth)]) + ' + im * j | i, j : Range N |]'
    for d in reversed(range(depth)):
        body = f'h(sum k{d} : Range 2. {body})'
    return f'param N >= 1\ndef h(e) = e + transpose(e)\n{body}\n'


def compile_refusal(source_or_path, sizes, budget) -> str:
    """The first line of the compiler's refusal of the program at `sizes` under `budget` (the test fails where it
    compiles)."""
    prog = marble.check_file(source_or_path) if isinstance(source_or_path, Path) else marble.check_source(source_or_path)
    with pytest.raises(compiler.CompilerError) as refused:
        compiler.compile(core_mlir.program(prog), sizes, {}, False, False, False, budget)
    return str(refused.value).splitlines()[0]


def circuit_refusals(source_or_path, sizes, budget) -> list[str]:
    """The refusals of the circuits of the program at `sizes` under `budget` (the test fails where it is refused
    whole), with the selection's warnings."""
    prog = marble.check_file(source_or_path) if isinstance(source_or_path, Path) else marble.check_source(source_or_path)
    text, _files, _diagnostics, _failed = compiler.compile(core_mlir.program(prog), sizes, {}, False, False, True,
                                                           budget)
    report = json.loads(text)
    return [c['refusal'] for c in report['circuits'] if c['refusal']] + \
        [w['message'] for w in report['warnings'] if w['code'] == 'selection']


def test_an_amount_past_the_settings_maximum_is_said_so_at_every_budget():
    """A refusal whose needed amount is past the largest value its setting takes says so ("beyond the maximum
    setting") at every budget, never "Raise X." alone, an advice that no setting can follow: the integration case
    probe_refusal at n = 1, whose value is a sum iterated over 2^100 values, at the default and the largest work (the
    per-value loader prices it from its range alone, decisions 117 and 131b, so its circuit is what is refused, and
    the sum's price beside it); and a program whose unfolding has more than 2^64 operations (each of 70 nested sums
    copied twice), at the default and the largest budget of expanded trees (a count that saturated at 2^64 - 1 once
    equalled the largest, and passed it). The amounts are the programs' own, not a build's."""
    probe = ROOT / 'tests' / 'integration_cases' / 'probe_refusal.mb'
    for work in (math.Budget().compilation_steps, math.budget_maximum('compilation_steps')):
        messages = circuit_refusals(probe, {'n': ['1']}, math.Budget(**stage_step_limits(work)))
        assert messages, work
        for message in messages:
            assert 'beyond the maximum setting' in message and 'Raise ' not in message, (work, message)
            assert str(2 ** 100) in message, (work, message)
    nested = chain_of_transposed_sums(70)
    for expanded in (math.Budget().unfolded_program_size, math.budget_maximum('unfolded_program_size')):
        message = compile_refusal(nested, {'N': ['2']}, math.Budget(unfolded_program_size=expanded))
        assert 'beyond the maximum setting' in message and 'Raise ' not in message, (expanded, message)


def test_the_front_ends_refusal_has_the_same_shape_and_its_location():
    source = 'param N >= 1\n[| 1 | i, j : Range 300 |]\n'
    prog = marble.check_source(source, 'big.mb')
    with pytest.raises(MarbleError) as refused:
        marble.evaluate_with_doubles(prog, {'N': 1}, {})
    err = refused.value
    assert err.code == 'too-large' and err.kind == KINDS[2] and (err.resource, err.allowed) == ('dimension', 256)
    assert err.site == 'fe.dimension' and err.used == 300
    assert err.message.endswith(' [out of a resource: dimension: used 300, allowed 256]')
    sources = Sources()
    sources.add('big.mb', source)
    assert '--> big.mb:2:1' in render(err, sources)


def test_a_refusal_without_its_kind_is_found(monkeypatch):
    """Fault refusal-no-kind (the front end's switch; marble_math's is MARBLE_MATH_FAULT in the faults build): the
    refusal has no kind, no amounts and no suffix, which the tests above and these assertions see."""
    monkeypatch.setattr(faults, 'ACTIVE', frozenset({'refusal-no-kind'}))
    err = refusal('fe.bits', 'bits', 70000, 65536, 'an index value needs more than 65536 bits')
    assert err.kind is None and err.resource is None and not err.message.endswith(']')
    monkeypatch.setattr(faults, 'ACTIVE', frozenset())
    err = refusal('fe.bits', 'bits', 70000, 65536, 'an index value needs more than 65536 bits')
    assert err.kind == KINDS[2] and err.message.endswith(' [out of a resource: bits: used 70000, allowed 65536]')


ONCE_PROGRAMS = {
    # products nested over sums, U @ (U + U @ (U + ...)): normalization's term work refused part way
    'nested products': 'param N >= 2\ndef U = [| [i <= j] | i, j : Range N |]\n' + 'U @ (U + ' * 100 + 'U' + ')' * 100,
    # a product of two sums of brackets: the formula questions refused part way
    'indicator product': 'param N >= 2\n[| (' + ' + '.join(f'[i == {k}]' for k in range(24)) + ') * (' +
                         ' + '.join(f'[j == {k}]' for k in range(24)) + ') | i, j : Range N |]',
}


@pytest.mark.parametrize('name', ONCE_PROGRAMS)
def test_a_refusal_is_written_once(name):
    """A user reads one message once. Past its budget every charge answers the compilation's one refusal, and
    normalization wrote it at each charge that met it (the nested products 100 deep at 2,000 steps: ten times). Under
    every budget of a sweep below the one the program needs, its normalization writes no error twice."""
    text = core_mlir.program(marble.check_source(ONCE_PROGRAMS[name], f'{name}.mb'))
    refused = 0
    for steps in (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000):
        try:
            compiler.normalize(text, {'N': '2'}, math.Budget(compilation_steps=steps))
        except compiler.CompilerError as error:
            refused += 1
            errors = [line for line in str(error).splitlines() if ': error: ' in line]
            assert errors and len(errors) == len(set(errors)), (steps, errors)
    assert refused >= 3, refused  # the sweep reaches the refusals it is about
