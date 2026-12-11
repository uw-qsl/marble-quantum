"""Each normalization rule alone, out of order: every rule of the table, with no code of its own
here, applied once wherever it matches in every program of the corpus and the fuzzer's, unfolded and not normalized
(so at their subterms, in no strategy's order), keeps the program's denotation at the three smallest sizes of its
domain. A rule sound only after others ran fails here. Each rule must match somewhere, so that it is checked."""
import functools
import itertools
import json
from fractions import Fraction

import pytest

import marble_quantum as marble

from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir, core_mlir_read
from boundary import needs_opt, printable, printed, same_denotation


@functools.cache
def applied(rule: str) -> tuple[int, int]:
    """The terms the rule rewrote over the programs, and the sizes compared where it rewrote any."""
    terms = compared = 0
    for (name, text), (_, _, prog, _) in zip(printed()[0], printable()[0]):
        out, count = compiler.apply_rule(text, rule)
        if count == 0:
            continue
        terms += count
        compared += same_denotation(prog, core_mlir_read.read(out, name), f'{rule}: {name}', wider=True)
    return terms, compared


@needs_opt
@pytest.mark.parametrize('rule', compiler.rules())
def test_a_rule_alone_keeps_the_denotation(rule):
    terms, compared = applied(rule)
    assert terms > 0 and compared > 0, f'{rule} matched nothing in the corpus: it is not checked'


@needs_opt
@pytest.mark.parametrize('rule', compiler.rules())
def test_every_occurrence_keeps_the_denotation(rule):
    """Each occurrence at each term preserves its denotation when applied on its own."""
    for (name, text), (_, _, prog, _) in zip(printed()[0], printable()[0]):
        for which in itertools.count():
            out, count = compiler.apply_rule(text, rule, occurrence=which)
            if count == 0:
                break
            same_denotation(prog, core_mlir_read.read(out, name), f'{rule} occurrence {which}: {name}', wider=True)


@pytest.mark.parametrize('body', ['i + i * i + 3', 'j + j * j + 3', 'N + 3'])
def test_named_entry_sum_requires_both_sides(body):
    source = f'param N >= 2\n[| {body} | i, j : Range N |]\n'
    text = core_mlir.program(marble.check_source(source))
    assert compiler.apply_rule(text, 'entry sum', occurrence=0)[1] == 0


@needs_opt
@pytest.mark.parametrize('k', [3, 100, 500])
def test_index_map_extraction_writes_a_powers_width_as_a_power(k):
    """κ's width (n - 1)^k + 1 is a size, written so, not its k + 1 terms
    (corpus `fuzzed 18`, [i^500 < j * j]: its extracted text must stay short, and so must the work of reading it
    back); the text is read back, and has the denotation."""
    source = f'param N >= 2\nparam n >= 1\n[| [i^{k} < j * j] | i : Range n, j : Range n |]\n'
    prog = marble.check_source(source)
    out, count = compiler.apply_rule(core_mlir.program(prog), 'index-map extraction')
    assert count == 1 and len(out) < 1000, (len(out), out[:300])
    assert f'(n - 1) ^ {k} + 1' in out
    back = core_mlir_read.read(out, 'p')
    assert same_denotation(prog, back, 'p', wider=True) >= 2
    again = core_mlir.program(back)  # printed again expanded, it must stay short at k = 500
    assert len(again) < 1000, len(again)
    compiler.verify(again)


@pytest.mark.parametrize('expression', ['I @ (U + L)', '(U + L) @ I', 'I @ (U + L) @ I'])
def test_named_identity_removal_ignores_distribution_wait(expression):
    source = f"""param N >= 2
def I = [| [i == j] | i, j : Range N |]
def U = [| [i <= j] | i, j : Range N |]
def L = [| [i > j] | i, j : Range N |]
{expression}
"""
    program = marble.check_source(source)
    text = core_mlir.program(program)
    out, count = compiler.apply_rule(text, 'identity removal')
    assert count == 1
    assert same_denotation(program, core_mlir_read.read(out, 'named identity removal'), expression, wider=True) >= 2


@pytest.mark.parametrize('compilation_steps', range(1220, 1225))
def test_sign_weighted_sum_compiles_at_its_original_budget(compilation_steps):
    from marble_quantum._native import math

    program = marble.check_source('param N >= 2\n[| (i+j)*(-1)^(i+j) | i, j : Range N |]\n')
    report, _, _, failed = compiler.compile(core_mlir.program(program), {"N": ["2"]},
                                            budget=math.Budget(compilation_steps=compilation_steps), lower=False)
    assert not failed
    assert json.loads(report)['frontier']


@pytest.mark.parametrize('family', [False, True])
@pytest.mark.parametrize(('body', 'expected'), [('[k == i] * (k + j)', 1),
                                               ('(k + i) * [j == k]', 1),
                                               ('(k + i) * (k + j)', 1),
                                               ('(k + i) * (i + k + j)', 0),
                                               ('(k + i) * (j + 1)', 0)])
def test_named_inner_sum_product_uses_its_own_side_conditions(family, body, expected):
    entry = f'[| {body} | i, j : Range N |]' if family else f'[| sum k : Range N. {body} | i, j : Range N |]'
    source = 'param N >= 2\n' + ('sum k : Range N. ' if family else '') + entry + '\n'
    program = marble.check_source(source)
    result, count = compiler.apply_rule(core_mlir.program(program), 'inner-sum product')
    assert count == expected
    if count:
        assert same_denotation(program, core_mlir_read.read(result, 'inner-sum product'), source, wider=True) >= 2


@pytest.mark.parametrize(('body', 'expected'), [('[k == i] * (k + j)', 1),
                                               ('(k + i) * (k + j)', 1),
                                               ('(i + j) * k', 1),
                                               ('(i + k) * 2', 0),
                                               ('k + 1', 0)])
def test_named_sum_lifting_uses_its_own_side_conditions(body, expected):
    source = f'param N >= 2\n[| sum k : Range N. {body} | i, j : Range N |]\n'
    program = marble.check_source(source)
    result, count = compiler.apply_rule(core_mlir.program(program), 'sum lifting')
    assert count == expected
    if count:
        assert same_denotation(program, core_mlir_read.read(result, 'sum lifting'), source, wider=True) >= 2


@pytest.mark.parametrize(('body', 'expected'), [('(i + j + k) * (k + 1)', 0),
                                               ('(i + k) * (j + k)', 0),
                                               # a row or column scale that scale extraction takes holds the
                                               # match back: the hold-back is part of the rule's condition
                                               ('(i + k) * (j + 1)', 0),
                                               ('(i + 1) * (j + k)', 0),
                                               ('(k + 1) * (i + j)', 1),
                                               ('i + j', 0)])
def test_named_sum_sinking_rejects_mixed_sum_factors(body, expected):
    source = f'param N >= 2\nsum k : Range N. [| {body} | i, j : Range N |]\n'
    program = marble.check_source(source)
    result, count = compiler.apply_rule(core_mlir.program(program), 'sum sinking')
    assert count == expected
    if count:
        assert same_denotation(program, core_mlir_read.read(result, 'sum sinking'), source, wider=True) >= 2


@pytest.mark.parametrize('base', ['2', '3', '-2', '-1', '2.0'])
@pytest.mark.parametrize('axis,other', [('i', 'j'), ('j', 'i')])
def test_collapsing_a_pin_preserves_the_sort_of_a_power(base, axis, other):
    """An Index power at a negative exponent follows its convention even in an entry's scalar position."""
    from qasm_sim import block

    side = 2
    shape = f'!marble.matrix<["{side}"], ["{side}"]>'
    entry = f'sum $k : Range {side}. [$k == ${axis}] * ({base}) ^ ($k - ${other})'
    source = (f'marble.program "" {{\n %m = marble.comp "i", "j" (#marble.scalar<"{entry}">) : {shape}\n'
              f' marble.return %m : {shape}\n}}')
    collapsed, count = compiler.apply_rule(source, 'pinned-sum collapse')
    assert count == 1
    report, files, diagnostics, failed = compiler.compile(collapsed, exploratory=True)
    assert not failed, diagnostics
    result = json.loads(report)
    circuit = result['circuits'][0]
    assert circuit['refusal'] is None
    point = next(point for point in result['frontier'] if point['headline'] in (circuit['headline'], 'both'))
    alpha = float(circuit['writtenInstead']['alpha'] if circuit['writtenInstead'] else point['alpha']['decimal'][0])
    encoded = block(dict(files)[circuit['file']]) * alpha
    number = Fraction(base)
    for row in range(side):
        for column in range(side):
            exponent = row - column if axis == 'i' else column - row
            expected = 0 if exponent < 0 and '.' not in base and abs(number) != 1 else number ** exponent
            assert encoded[row, column] == pytest.approx(float(expected), abs=1e-9), (
                f'Preserve the Index or Value power during substitution. At ({row}, {column}), '
                f'{entry} gives {expected}.\n{collapsed}')


@pytest.mark.parametrize('pin', ['$i - 1', '$j - 1'])
@pytest.mark.parametrize('base', [2, 3, -2])
def test_a_power_nonnegative_on_the_pin_uses_the_value_power(pin, base):
    shape = '!marble.matrix<["3"], ["3"]>'
    entry = f'sum $k : Range 3. [$k == {pin}] * ({base}) ^ $k'
    source = (f'marble.program "" {{\n %m = marble.comp "i", "j" (#marble.scalar<"{entry}">) : {shape}\n'
              f' marble.return %m : {shape}\n}}')
    collapsed, count = compiler.apply_rule(source, 'pinned-sum collapse')
    assert count == 1
    assert f'{abs(base)}.0' in collapsed, collapsed
