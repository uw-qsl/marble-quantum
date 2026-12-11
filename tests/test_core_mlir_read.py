"""The boundary read back: the text the compiler prints back reads into the front end, which
prints the first text again, and the read-back term has the program's denotation at the three smallest sizes of its
domain."""
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir, core_mlir_read
from boundary import needs_opt, printable, printed, same_denotation, unlocated


@needs_opt
def test_the_compilers_text_reads_back_as_the_program():
    """Print, the compiler's parse and print, read, print gives the first text, but for its locations (the
    read-back program is written in the reader's text, not in the source); and the denotations agree."""
    texts, back = printed()
    for (name, text), compiled, (_, _, prog, _) in zip(texts, back, printable()[0]):
        read = core_mlir_read.read(compiled, name)
        assert unlocated(core_mlir.program(read)) == unlocated(text), name
        same_denotation(prog, read, name)


def test_a_binder_named_like_a_const_or_a_table_is_renamed():
    """In the dialect a sigil tells $a from @a, so a binder may be named like a const
    or a table; the source cannot bind such a name, and the reader renames it as it does a keyword."""
    text = ('module {\n  marble.program "N >= 1" {\n    marble.const @a\n'
            '    marble.table @t : index ["2"] = ["1", "0"]\n'
            '    %0 = marble.comp "a", "t" (#marble.scalar<"@a * [$a == @t[$t mod 2]]">) : '
            '!marble.matrix<["N"], ["N"]>\n'
            '    marble.return %0 : !marble.matrix<["N"], ["N"]>\n  }\n}\n')
    read = core_mlir_read.read(compiler.verify(text), '<renamed>')
    matrix = marble.evaluate_with_doubles(read, {'N': 2}, {'a': 3}).matrix
    assert matrix.tolist() == [[0, 3], [3, 0]]


def test_a_const_or_a_table_named_like_a_keyword_or_a_parameter_is_renamed():
    """A const's or a table's symbol may be a word the source cannot declare, a keyword or a parameter's
    name; the reader renames it, as it does a binder."""
    text = ('module {\n  marble.program "N >= 1" {\n    marble.const @sum\n    marble.const @N\n'
            '    marble.table @transpose : index ["2"] = ["1", "0"]\n'
            '    %0 = marble.comp "a", "b" (#marble.scalar<"@sum * @N * [$a == @transpose[$b mod 2]]">) : '
            '!marble.matrix<["N"], ["N"]>\n'
            '    marble.return %0 : !marble.matrix<["N"], ["N"]>\n  }\n}\n')
    read = core_mlir_read.read(compiler.verify(text), '<renamed>')
    assert len(read.constants) == 2
    matrix = marble.evaluate_with_doubles(read, {'N': 2}, {c: 2 for c in read.constants}).matrix
    assert matrix.tolist() == [[0, 4], [4, 0]]
