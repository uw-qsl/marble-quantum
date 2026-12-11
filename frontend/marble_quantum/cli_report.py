"""What `check`, `eval` and `reduce` report about a program: its type and domain, the compiler's obligations under each command's
witness policy, and the `never` warnings; and the failures the commands raise for them."""
from __future__ import annotations

import re
import sys

from marble_quantum.diagnostics import MarbleError, number_in_message, render
from marble_quantum.syntax.printer import exact_decimal


class StrictFailure(Exception):
    pass


class CompilerFailure(Exception):
    pass


def typed(prog) -> str:
    """A checked program's type and domain, as `check` prints them (and the compile trace), and the sizes it gives."""
    from marble_quantum.types.program import matrix_type_text
    out = f'type: {matrix_type_text(prog.result_type)}\ndomain: {prog.domain().describe()}\n'
    if prog.given:
        out += 'given: ' + ', '.join(f'{p} = {number_in_message(g.value)} by {g.where()}'
                                     for p, g in prog.given.items()) + '\n'
    return out


def not_given(prog, names, flag: str) -> None:
    """error[usage] for a value given by `flag` to a parameter whose size the program gives (marble.expand.given)."""
    for name in names:
        g = prog.given.get(name)
        if g is not None:
            raise MarbleError('usage', f'{flag} cannot set `{name}`: the program gives its size, {name} = '
                                       f'{number_in_message(g.value)}, by {g.where()}; change it there, or write '
                                       f'`param {name}` in its place')


def inputs_given(prog, sizes, consts) -> None:
    """error[usage] where the command line gives a parameter no size or a const no value, with the flag that gives one;
    a const's is at its declaration. A parameter whose size the program gives (marble.expand.given) needs none."""
    def named(names):
        return ('s ' if len(names) > 1 else ' ') + ', '.join(f'`{name}`' for name in names)
    missing = [p for p in prog.parameters if p not in sizes and p not in prog.given]
    if missing:
        raise MarbleError('usage', f'no size given for the parameter{named(missing)}: write '
                                   f'`{" ".join(f"-p {p}=SIZE" for p in missing)}`')
    missing = [c for c in prog.constants if c not in consts]
    if missing:
        raise MarbleError('usage', f'no value given for the const{named(missing)}: write '
                                   f'`{" ".join(f"-c {c}=VALUE" for c in missing)}`',
                          prog.constant_spans.get(missing[0]))


def own_flag_each(name: str, value: str) -> str:
    """What to write where one -p holds a second parameter after a comma (`-p n=2,m=1`), else nothing."""
    first, comma, rest = value.partition(',')
    return f': give each parameter its own flag, as `-p {name}={first} -p {rest}`' if comma and '=' in rest else ''


def unchecked(reason: str, strict: bool) -> None:
    """The obligations could not be checked because the program is past a budget (a refusal counts as undecided): a
    warning, an error under --strict, so that `check` and `eval` still accept a program the pass cannot read."""
    print(f'warning[obligations]: the obligations are not checked: {reason}', file=sys.stderr)
    if strict:
        raise StrictFailure('error[strict]: the obligations are not checked, and --strict makes that an error')


_NUMBER = r'(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
# Python's complex syntax, as `complex()` reads it: a + bj (b's sign required after a real part), or bj alone, b
# possibly empty (j is 1j)
_COMPLEX = re.compile(rf'(?:(?P<real>[+-]?{_NUMBER})(?P<imag>[+-](?:{_NUMBER})?)|(?P<alone>[+-]?(?:{_NUMBER})?))[jJ]')


def exact_consts(written: dict[str, str]) -> dict[str, str]:
    """The consts of an `eval` as exact fractions, from what the user wrote (`0.1` is 1/10, as the program's literal
    0.1 is). The obligation pass reads the same exact real constant as the evaluator, so `c - 0.1` is 0 at c = 0.1. A complex value whose imaginary part is zero is its real part (`0.1+0j` and
    `(0.1+0j)`, as `complex()` reads and Python prints it, are 1/10); one with a nonzero imaginary part, or with no
    exact fraction, is left out, and the obligations that read it stay undecided."""
    out = {}
    for name, text in written.items():
        compact = text.replace(' ', '')
        if compact.startswith('(') and compact.endswith(')'):
            compact = compact[1:-1]
        try:
            out[name] = str(exact_decimal(compact))
            continue
        except ValueError:
            pass
        m = _COMPLEX.fullmatch(compact)
        imaginary = m and (m['imag'] if m['imag'] is not None else m['alone'])
        if imaginary and imaginary not in ('+', '-') and exact_decimal(imaginary) == 0:
            out[name] = str(exact_decimal(m['real'] or '0'))
    return out


def report_warnings(prog, args, sources, consts=None) -> None:
    """Print the program's diagnostics to stderr: the obligations of the compiler's pass, whose witnessed ones are
    errors by default on check and warnings on eval, and the `never` warnings; with --strict, a warning is an error too, and with --lenient an error is a
    warning. Given the consts of an `eval` as written (name to text), the data-dependent obligations are decided."""
    from marble_quantum._native import compiler
    from marble_quantum.analysis.warnings import find_warnings
    from marble_quantum.compiler_errors import diagnostics, render_compiler
    from marble_quantum.syntax import core_mlir
    strict, lenient = getattr(args, 'strict', False), getattr(args, 'lenient', False)
    evaluating = getattr(args, 'command', None) == 'eval'
    if evaluating and not strict:
        lenient = True  # total conventions have defined values, also at witnessed sites
    ws = find_warnings(prog, frozenset({'never'}))
    for w in ws:
        print(render(w, sources), file=sys.stderr)
    exact = exact_consts(consts or {})
    try:
        _, text, failed = compiler.obligations(core_mlir.program(prog), exact, consts is not None, strict, lenient)
    except MarbleError as err:  # the printer's refusal (a text past its budget): unchecked, like a refusal
        if err.code != 'too-large':
            raise
        return unchecked(err.message, strict)
    except compiler.CompilerError as err:
        found = diagnostics(str(err), sources)
        if found and found[0].kind is not None:  # a refusal within a budget (treated as undecided)
            return unchecked(found[0].message.split('\n')[0], strict)
        raise CompilerFailure(render_compiler(str(err), sources)) from None
    found = diagnostics(text, sources)
    for d in found:
        print(render(d, sources), file=sys.stderr)
    if failed:
        n = sum(d.severity == 'error' for d in found)
        raise CompilerFailure(f'error[obligation]: {n} obligation{"s" if n != 1 else ""} not met (witnessed, or '
                              f'undecided under --strict); --lenient reports them as warnings')
    n = len(ws) + (0 if evaluating and lenient else len(found))
    if strict and n:
        raise StrictFailure(f'error[strict]: {n} warning{"s" if n != 1 else ""}, and --strict makes warnings errors')
