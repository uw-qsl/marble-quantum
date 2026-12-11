"""A refusal of the front end's has the shape of marble_math's: error[too-large], its message
ending with the kind, the resource's name, the amount used and the amount allowed, and its location; and the compiler's
diagnostic is read back into the same attributes (marble.compiler_errors). Fault `refusal-no-kind` leaves them out."""
import pytest

import marble_quantum as marble
from marble_quantum.compiler_errors import diagnostics, render_compiler
from marble_quantum.diagnostics import KINDS, MarbleError, Sources, refusal, render

SOURCE = 'param N >= 1\n[| 1 | i, j : Range 300 |]\n'


def refused(source: str, **params) -> MarbleError:
    with pytest.raises(MarbleError) as raised:
        marble.evaluate_with_doubles(marble.check_source(source, 'big.mb'), params, {})
    return raised.value


def test_a_matrix_past_the_evaluators_dimension_is_a_resource_refusal():
    err = refused(SOURCE, N=1)
    assert err.code == 'too-large' and err.kind == KINDS[2]
    assert (err.resource, err.used, err.allowed, err.site) == ('dimension', 300, 256, 'fe.dimension')
    assert err.message.endswith(' [out of a resource: dimension: used 300, allowed 256]')
    sources = Sources()
    sources.add('big.mb', SOURCE)
    assert '--> big.mb:2:1' in render(err, sources)


def test_each_cap_of_the_evaluator_names_itself():
    bits = refused('param n >= 0\n[| 2 ^ (2 ^ 17) | i, j : Range 2 |]\n', n=1)
    assert (bits.resource, bits.allowed, bits.site) == ('bits', 2 ** 16, 'fe.bits') and bits.used > 2 ** 16
    values = refused('[| sum k : Range (2 ^ 17). 1 | i, j : Range 2 |]\n')
    assert (values.resource, values.used, values.allowed, values.site) == ('values', 2 ** 17, 2 ** 16, 'fe.values')


def test_a_formula_text_past_the_budget_is_refused_with_its_sizes():
    source = 'param N\ndef sq(e) = e * e\ndef f = ' + 'sq(' * 40 + 'N' + ')' * 40 + '\n[| f * [i == j] | i, j : Range N |]\n'
    with pytest.raises(MarbleError) as raised:
        from marble_quantum.syntax import core_mlir
        core_mlir.program(marble.check_source(source, 'sq.mb'))
    err = raised.value
    assert (err.resource, err.site, err.kind) == ('text_size', 'fe.text', KINDS[2]) and err.used > err.allowed
    assert err.message.endswith(f' [out of a resource: text_size: used {err.used}, allowed {err.allowed}]')


def test_a_compiler_diagnostic_is_read_into_the_same_attributes():
    text = ("p.mb:3:1: error: a thing needs more than 10 steps of work (the budget) [out of a resource: compilation_steps: used 9, "
            "allowed 10]\n")
    [found] = diagnostics(text, Sources())
    assert (found.kind, found.resource, found.used, found.allowed) == (KINDS[2], 'compilation_steps', 9, 10)
    more = diagnostics("p.mb:3:1: error: past the budget [out of a resource: number_bits: used more, allowed 64]\n", Sources())[0]
    assert (more.resource, more.used, more.allowed) == ('number_bits', None, 64)
    undecided = diagnostics("p.mb:3:1: error: cannot decide [undecided]\n", Sources())[0]
    assert (undecided.kind, undecided.resource) == ('undecided', None)
    assert render_compiler(text, Sources()).startswith('error[compiler]: a thing needs more than 10 steps of work')
    assert diagnostics("p.mb:3:1: error: no refusal here\n", Sources())[0].kind is None


def test_a_refusal_without_its_kind_is_found(monkeypatch):
    """The fault's effect directly: no kind, no amounts, no suffix."""
    from marble_quantum import faults
    monkeypatch.setattr(faults, 'ACTIVE', frozenset({'refusal-no-kind'}))
    err = refusal('fe.bits', 'bits', 70000, 65536, 'an index value needs more than 65536 bits')
    assert err.kind is None and err.resource is None and not err.message.endswith(']')
    monkeypatch.setattr(faults, 'ACTIVE', frozenset())
    err = refusal('fe.bits', 'bits', 70000, 65536, 'an index value needs more than 65536 bits')
    assert err.kind == KINDS[2] and err.message.endswith(' [out of a resource: bits: used 70000, allowed 65536]')
