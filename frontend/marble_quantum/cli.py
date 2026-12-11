"""The command line.

    python -m marble_quantum parse FILE                       # print the expanded program as source (it re-parses)
    python -m marble_quantum check FILE [--strict]            # type-check; print the result type, the domain and
                                                              # warnings
    python -m marble_quantum core FILE                        # print the typed core term as the marble dialect's text
    python -m marble_quantum reduce FILE --target N=8 [--target N=16 ...]  # its normal form under the cut
    python -m marble_quantum eval FILE -p n=3 -c t=1.0 -c v=0.5+0.25j [--digits N] [--npy OUT] [--strict] [--lenient]
                                                      # print the denotation as a grid of exact values, or save it
    python -m marble_quantum compile FILE -p n=5 [-p n=6 ...] [-c t=0.3] [--strict] [--lenient] [--no-lower] [-o DIR]
                                                      [--without-rule NAME]  # leave an exploration rule out
                                                      # OpenQASM 3 per target size and report.json (marblec's files)
    python -m marble_quantum ranges FILE -e "expr" [--var x:TYPE]  # the range of an index expression, in the program's
                                                                   # scope

Every command takes --lib DIR, repeatable, and --fixed-sizes: a closed argument that reaches a Range of a definition,
as in `Add(8)`, is by default a parameter whose size the program gives (marble_quantum/expand/given.py), and with
--fixed-sizes it is substituted, so the program is one matrix of fixed size. Errors and warnings are printed to stderr
in the style of rustc; the exit code is 0 on success and 1 for any error. Warnings do not change the exit code, unless
--strict is given.

"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from functools import cache
from fractions import Fraction
from pathlib import Path

import numpy as np

from marble_quantum import cli_compile
from marble_quantum.cli_report import (CompilerFailure, StrictFailure, inputs_given, not_given, own_flag_each,
                                       report_warnings, typed)
from marble_quantum.cycle_collection import without_cycle_collection
from marble_quantum.diagnostics import MarbleError, Sources, number_in_message, refusal, render
from marble_quantum import limits
from marble_quantum.limits import DEFAULT_DISPLAY_DIGITS


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        print(f'error[usage]: {message}', file=sys.stderr)
        sys.exit(1)


def _parser() -> argparse.ArgumentParser:
    p = _Parser(prog='marble', description='The MARBLE language front end.')
    sub = p.add_subparsers(dest='command', required=True, parser_class=_Parser)

    def common(sp):
        sp.add_argument('file', help='a MARBLE program (.mb)')
        sp.add_argument('--lib', action='append', default=[], metavar='DIR', help='a library directory (repeatable)')
        sp.add_argument('--fixed-sizes', action='store_true',
                        help="substitute a definition's size arguments: `Add(8)` is one fixed 8 x 8 matrix, not the "
                             "parameter N given the size 8 (the default)")

    common(sub.add_parser('parse', help='print the expanded program as source'))
    common(sub.add_parser('core', help="print the typed core term as the marble dialect's text (marble-opt reads it)"))
    nm = sub.add_parser('reduce', help='print the reduced form under the domain cut down to the least target sizes')
    common(nm)
    nm.add_argument('--target', action='append', default=[], metavar='NAME=INT',
                    help='a target size of a parameter (repeatable); the cut is the least of each parameter\'s')
    nm.add_argument('--strict', action='store_true', help='treat every warning as an error (exit code 1)')
    nm.add_argument('--lenient', action='store_true', help='report the errors of the obligations as warnings')
    ck = sub.add_parser('check', help='type-check; print the result type, the domain and any warnings')
    common(ck)
    ck.add_argument('--strict', action='store_true', help='treat every warning as an error (exit code 1)')
    ck.add_argument('--lenient', action='store_true', help='report the errors of the obligations as warnings')
    ev = sub.add_parser('eval', help='print or save the denotation, the matrix the program denotes')
    common(ev)
    ev.add_argument('--strict', action='store_true', help='treat every warning as an error (exit code 1)')
    ev.add_argument('--lenient', action='store_true', help='report obligations as warnings even with --strict; '
                    '--strict still rejects other warnings')
    ev.add_argument('-p', action='append', default=[], metavar='NAME=INT', help='a parameter value (repeatable)')
    ev.add_argument('-c', action='append', default=[], metavar='NAME=COMPLEX', help='a const value (repeatable)')
    ev.add_argument('--digits', type=int, default=DEFAULT_DISPLAY_DIGITS, metavar='N',
                    help='positive integer, significant digits per non-rational component (default %(default)s)')
    ev.add_argument('--npy', metavar='OUT', help='save the grid of displayed strings as a Unicode array instead of printing '
                                                 'it (the terminal gets every row and column, however wide); for numbers '
                                                 'use marble.evaluate_with_doubles in Python')
    cli_compile.add_arguments(sub, common)
    rg = sub.add_parser('ranges', help='print the range of an index expression')
    common(rg)
    rg.add_argument('-e', required=True, metavar='EXPR', help='an index expression')
    rg.add_argument('--var', action='append', default=[], metavar='NAME:TYPE',
                    help='the type of a variable of EXPR (repeatable); by default, variables bound in the program '
                         'at a single type are in scope')
    return p


def _assignments(items, convert, what):
    out = {}
    for item in items:
        name, sep, value = item.partition('=')
        name, value = name.strip(), value.strip()
        if not sep or not name or not value:
            raise MarbleError('usage', f'expected NAME=VALUE for a {what}, got `{item}`')
        try:
            out[name] = convert(value)
        except ValueError:
            raise MarbleError('usage', f'`{value}` is not a valid value for the {what} `{name}`'
                                       + (own_flag_each(name, value) if what == 'parameter' else '')) from None
    return out


def _const_value(text: str):
    """A const's value for the evaluator, each part read exactly as the program's literals are: a real (0.1, 1/3, 1e-1)
    as a Fraction, a complex (0.1+0.2j, 1/3-2/3j, -1e-3j) as an exact number."""
    from marble_quantum.syntax.printer import exact_decimal
    compact = text.replace(' ', '')
    try:
        return exact_decimal(compact)
    except ValueError:
        pass
    if not compact.endswith(('j', 'J')):
        raise ValueError(text)
    body = compact[:-1]
    # the imaginary part starts at the last sign that is neither the first character nor an exponent's
    start = max((k for k, c in enumerate(body) if c in '+-' and k > 0 and body[k - 1] not in 'eE'), default=0)
    real_text, imaginary_text = body[:start], body[start:]
    real = exact_decimal(real_text) if real_text else Fraction(0)
    imaginary = exact_decimal(imaginary_text + '1' if imaginary_text in ('', '+', '-') else imaginary_text)
    return real, imaginary


def cmd_parse(args, sources) -> str:
    import marble_quantum as marble
    from marble_quantum.syntax import printer
    return printer.program(marble.expand_file(args.file, args.lib, sources, args.fixed_sizes).program)


def cmd_core(args, sources) -> str:
    import marble_quantum as marble
    from marble_quantum.syntax import core_mlir
    return core_mlir.program(marble.check_file(args.file, args.lib, sources, args.fixed_sizes))


def _targets(items) -> dict:
    """--target NAME=VALUE, repeatable: each parameter's target sizes, its least one first."""
    out: dict[str, list[int]] = {}
    for item in items:
        name, sep, value = item.partition('=')
        name, value = name.strip(), value.strip()
        if not sep or not name or not value:
            raise MarbleError('usage', f'expected NAME=VALUE for a target, got `{item}`')
        try:
            out.setdefault(name, []).append(int(value))
        except ValueError:
            raise MarbleError('usage', f'`{value}` is not a valid value for the target `{name}`') from None
    return {name: sorted(values) for name, values in out.items()}


def cmd_reduce(args, sources) -> str:
    import marble_quantum as marble
    from marble_quantum.compiler_errors import render_compiler
    from marble_quantum._native import compiler
    from marble_quantum.syntax import core_mlir
    prog = marble.check_file(args.file, args.lib, sources, args.fixed_sizes)
    report_warnings(prog, args, sources)
    targets = _targets(args.target)
    for name in targets:
        if name not in prog.parameters:
            raise MarbleError('usage', f'`{name}` is not a parameter of the program; its parameters are '
                                       f'{", ".join(prog.parameters) or "none"}')
    not_given(prog, targets, '--target')
    targets = {**{p: [v] for p, v in prog.given_values().items()}, **targets}
    # the point normalized at, all parameters together, must lie in the declared domain, else error[domain]
    prog.domain().check({p: targets[p][0] if p in targets else prog.domain().minima.get(p, 0) for p in prog.parameters})
    try:
        return compiler.normalize(core_mlir.program(prog, given=False), {name: str(values[0]) for name, values in targets.items()})
    except compiler.CompilerError as err:
        raise CompilerFailure(render_compiler(str(err), sources)) from None


def cmd_check(args, sources) -> str:
    import marble_quantum as marble
    prog = marble.check_file(args.file, args.lib, sources, args.fixed_sizes)
    report_warnings(prog, args, sources)
    return typed(prog)


def _evaluate_at_sizes(program, params, consts):
    """The program's denotation at `params`. When it runs out of work, the error says what the user can do instead."""
    import marble_quantum as marble

    try:
        return marble.evaluate(program, params, consts)
    except MarbleError as error:
        if error.resource == 'compilation_steps':
            error.helps = (_advice_when_work_runs_out(program, params, consts),)
        raise


def _advice_when_work_runs_out(program, params, consts) -> str:
    """The largest smaller size at which the matrix evaluates, found by doubling each free parameter's distance from
    its least value (n >= 1 asked at 256 tries 1, 2, 4, ..., 128; a size outside the domain is passed over) and
    stopping at the first that fails; else a simpler expression, saying only what was tried. Each try is one
    evaluation within the same work budget."""
    import marble_quantum as marble

    domain = program.domain()
    given = program.given_values()
    free = [name for name in params if name not in given]
    if not free:
        return 'simplify the expression: the program has no size to make smaller'

    def flags(sizes):
        return ' '.join(f'-p {name}={sizes[name]}' for name in free)

    evaluated, distance = None, 1
    while True:
        sizes = {name: min(params[name], domain.minima.get(name, 0) + distance - 1) if name in free else params[name]
                 for name in params}
        if sizes == params:
            break
        distance *= 2
        if domain.failing(sizes) is not None:
            continue
        try:
            marble.evaluate(program, sizes, consts)
        except MarbleError as failure:
            if evaluated is None and failure.resource == 'compilation_steps':
                return f'simplify the expression: it runs out of work at {flags(sizes)} too'
            break
        evaluated = sizes
    if evaluated is not None:
        return f'the matrix evaluates within compilation_steps at {flags(evaluated)}'
    if distance == 1:
        return 'simplify the expression: these are its least sizes'
    return 'try a smaller size or simplify the expression'


def cmd_eval(args, sources) -> str:
    import marble_quantum as marble
    from marble_quantum._native import math
    from marble_quantum.semantics.exact_evaluation import raise_evaluation_error
    if args.digits < 1:
        raise MarbleError('usage', 'choose at least one significant digit with --digits')
    params = _assignments(args.p, int, 'parameter')
    consts = _assignments(args.c, _const_value, 'const')
    written = _assignments(args.c, str, 'const')  # as the user wrote them: the pass reads them exactly
    program = marble.check_file(args.file, args.lib, sources, args.fixed_sizes)
    report_warnings(program, args, sources, written)
    not_given(program, params, '-p')
    params = {**program.given_values(), **params}
    inputs_given(program, params, consts)
    result = _evaluate_at_sizes(program, params, consts)
    from marble_quantum.types.program import matrix_type_text

    @cache
    def display(value):
        try:
            return value.display_details(args.digits)
        except math.EvaluationError as error:
            raise_evaluation_error(error, program.result)

    cells = []
    rounded = False
    fallbacks = Counter()
    for row in result.matrix:
        texts = []
        for value in row:
            text, has_decimal, failure = display(value)
            texts.append(text)
            rounded |= has_decimal
            if failure is not None:
                reason = f'{failure.resource} budget' if failure.resource else failure.message.split(' [')[0]
                fallbacks[reason] += 1
        cells.append(texts)
    note = ''
    if fallbacks:
        count = fallbacks.total()
        reasons = ', '.join(fallbacks)
        note = (f'{count} {"cell uses" if count == 1 else "cells use"} exact expression text ({reasons}). '
                'Try fewer digits or a smaller size.\n')
    if args.npy:
        # Unicode arrays pad every cell to the maximum width. Check storage before asking NumPy to allocate it.
        width = max((len(cell) for row in cells for cell in row), default=1)
        size_bytes = result.matrix.size * width * np.dtype('U1').itemsize
        word_bytes = np.dtype(np.uintp).itemsize
        words = (size_bytes + word_bytes - 1) // word_bytes
        allowed = limits.MAX_NUMPY_DISPLAY_WORDS
        if words > allowed:
            raise refusal('fe.display-storage', 'NumPy display storage', words, allowed,
                          'the padded Unicode array exceeds a fixed limit. Print the matrix or choose a smaller size')
        try:
            np.save(args.npy, np.asarray(cells, dtype=str).reshape(result.matrix.shape), allow_pickle=False)
        except OSError as error:
            raise MarbleError('usage', f'{error.strerror}: {args.npy}; choose a writable --npy path in an existing directory') from None
        destination = str(args.npy) if str(args.npy).endswith('.npy') else f'{args.npy}.npy'
        return f'saved a {result.matrix.shape[0]} x {result.matrix.shape[1]} matrix to {destination}\n' + note

    sizes = ', '.join(f'{name} = {number_in_message(value)}' for name, value in params.items())
    header = matrix_type_text(program.result_type) + (f', at {sizes}' if sizes else '')
    rows, columns = result.matrix.shape
    precision = f'Exact values; decimals rounded to {args.digits} significant digits.' if rounded else 'Exact values.'
    widths = [max(map(len, column)) for column in zip(*cells)]
    grid = ['  '.join(cell.rjust(width) for cell, width in zip(row, widths)) for row in cells]
    return '\n'.join([f'{header}: {rows} x {columns}', precision, *grid]) + '\n' + note


def cmd_ranges(args, sources) -> str:
    from marble_quantum.analysis.ranges import Interval
    from marble_quantum.analysis.scoped import range_in_program
    from marble_quantum.types.decide import Unknown
    from marble_quantum.syntax.printer import expr as print_expr
    from marble_quantum.syntax.parser import parse_expr
    from marble_quantum.types import rtypes as R
    from marble_quantum.types.sizes import display

    specs = []
    for spec in args.var:
        name, sep, type_text = spec.partition(':')
        if not sep or not name.strip():
            raise MarbleError('usage', f'expected NAME:TYPE for --var, got `{spec}`')
        specs.append((name.strip(), type_text))
    res = range_in_program(Path(args.file).read_text(), args.file, args.e, specs, args.lib, sources, args.file,
                           args.fixed_sizes)

    from marble_quantum.syntax.text_parts import render_text, separated
    from marble_quantum.syntax.traversal import call, iterative, visit_all

    @iterative
    def show(x):
        if isinstance(x, tuple):
            return '(', separated(', ', (yield from visit_all(show, x))), ')'
        return str(x) if isinstance(x, Interval) else 'unknown'

    @iterative
    def show_width(x):
        if isinstance(x, tuple):
            return '(', separated(', ', (yield from visit_all(show_width, x))), ')'
        return 'unknown' if x is Unknown else display(x)
    lines = [f'expression: {print_expr(parse_expr(args.e))}']
    lines += [f'  {name} : {R.show_in_message(t)}' for name, t in res.variable_types.items()]
    lines.append(f'domain: {res.domain.describe()}')
    lines.append(f'range: {render_text(show(res.range))}')
    lines.append(f'width: {render_text(show_width(res.width))}')
    return '\n'.join(lines) + '\n'


COMMANDS = {'parse': cmd_parse, 'core': cmd_core, 'reduce': cmd_reduce, 'check': cmd_check, 'eval': cmd_eval,
            'compile': cli_compile.cmd_compile, 'ranges': cmd_ranges}


@without_cycle_collection
def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    sources = Sources()
    try:
        out = COMMANDS[args.command](args, sources)
    except MarbleError as err:
        message = render(err, sources)
        print(message, file=sys.stderr)
        return 1
    except (StrictFailure, CompilerFailure) as err:
        message = str(err)
        print(message, file=sys.stderr)
        return 1
    except OSError as err:
        print(f'error[usage]: {err.strerror}: {err.filename}', file=sys.stderr)
        return 1
    sys.stdout.write(out)
    return 0
