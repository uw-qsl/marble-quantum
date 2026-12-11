"""A compiler diagnostic rendered as the front end renders its own (marble.compiler_errors): the source
line with a caret, and the definitions that led to it, from the locations the compiler reports, MLIR's `called from`
notes for a call-site location. The text is MLIR's, as the bindings raise it."""
from marble_quantum.compiler_errors import diagnostics, render_compiler
from marble_quantum.diagnostics import Sources

MAIN = 'param N >= 1\ndef twice(e) = e + e\ntwice([| [i == j] | i, j : Range N |])\n'
LIB = 'library lib(R)\ndef X = [| [i == j] | i, j : R |]\n'


def sources() -> Sources:
    out = Sources()
    out.add('main.mb', MAIN)
    out.add('lib.mb', LIB)
    return out


def test_an_error_at_a_construct_shows_its_line_and_a_caret():
    text = "main.mb:3:1: error: 'marble.add' op has a problem\n"
    assert render_compiler(text, sources()) == (
        "error[compiler]: 'marble.add' op has a problem\n"
        '  --> main.mb:3:1\n'
        '   |\n'
        ' 3 | twice([| [i == j] | i, j : Range N |])\n'
        '   | ^^^^^')


def test_a_call_site_shows_the_chain_of_uses_outermost_first_as_the_front_end_does():
    text = ("lib.mb:2:9: error: 'marble.comp' op fails\n"
            'main.mb:2:16: note: called from\n'
            'main.mb:3:1: note: called from\n')
    out = render_compiler(text, sources())
    assert out == ("error[compiler]: 'marble.comp' op fails\n"
                   '  --> main.mb:3:1\n'
                   '   |\n'
                   ' 3 | twice([| [i == j] | i, j : Range N |])\n'
                   '   | ^^^^^\n'
                   '   |\n'
                   '   = note: in the expansion of `twice`, used here\n'
                   '   = note: in the expansion of `e`, used at main.mb:2:16\n'
                   '   = note: the expression is at lib.mb:2:9')


def test_the_ir_dump_of_a_note_is_left_out_and_a_continuation_line_is_kept():
    text = ("main.mb:3:1: error: first line\n"
            "second line\n"
            'main.mb:3:1: note: see current operation: %0 = "marble.add"() : () -> ()\n'
            '    some dump of the operation\n'
            'main.mb:2:1: warning: another\n')
    [first, second] = diagnostics(text, sources())
    assert first.message == 'first line\nsecond line' and first.notes == ()
    assert (second.severity, second.message, second.span.where()) == ('warning', 'another', 'main.mb:2:1')
    assert render_compiler(text, sources()).count('[compiler]') == 2


def test_a_note_that_is_not_a_call_is_a_note():
    text = "main.mb:3:1: error: refused\nmain.mb:2:1: note: this is why\n"
    [error] = diagnostics(text, sources())
    assert error.notes == ('this is why',)
    assert render_compiler(text, sources()).endswith('   = note: this is why')


def test_a_position_in_no_source_of_ours_is_shown_without_a_snippet():
    text = "<marble>:3:10: error: past the budget\n"
    assert render_compiler(text, sources()) == 'error[compiler]: past the budget\n  --> <marble>:3:10'


def test_a_text_that_is_no_diagnostic_is_returned_as_it_is():
    assert render_compiler('the compiler failed with no diagnostic', sources()) == 'the compiler failed with no diagnostic'


def test_a_position_past_the_file_is_still_shown():
    text = "main.mb:99:1: error: gone\n"
    assert render_compiler(text, sources()) == 'error[compiler]: gone\n   --> main.mb:99:1'
