"""`python -m marble_quantum compile FILE [-p n=5 ...] [-c t=0.3 ...] [--strict] [--lenient] [--no-lower] [--cost MODEL]
[--budget NAME=VALUE ...] [--without-rule NAME ...] [--trace] [--fixed-sizes] [-o DIR]`: the program is checked as `check` checks it (a size
it gives through a definition's argument, as in `Add(8)`, is a target size of its parameter, as -p gives one), its
typed core term is handed to the compiler through the bindings, and the report and one OpenQASM 3 file per target
size are written exactly as `marblec` writes them from the same core term and targets, so the two transports give the
same bytes. The compiler's diagnostics are printed to stderr in the front end's style; the exit status is 1 when the
compilation failed. --cost names the cost model the second headline ranks by (t+r, the default; t@ε; clifford+t@ε),
read by the compiler's own reader, so a name that is no model's is a usage error. With --trace, the compilation stage
by stage, from the program as written to OpenQASM 3 (marble_quantum/trace_stages.py), is printed and written to
trace.txt beside the other files. With --without-rule NAME, an exploration rule is left out, to measure what it adds.
Without --trace, a line is printed for each circuit: its sizes, its alpha, its counts and its file."""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

from marble_quantum.cli_report import CompilerFailure, StrictFailure, inputs_given
from marble_quantum.diagnostics import MarbleError, number_in_message, render

REPORT = 'report.json'
TRACE = 'trace.txt'


def add_arguments(sub, common) -> None:
    cp = sub.add_parser('compile', help='compile to OpenQASM 3 at the target sizes, with a JSON report')
    common(cp)
    cp.add_argument('-p', action='append', default=[], metavar='NAME=INT[,INT]',
                    help="a parameter's target size (repeatable; the target sizes are the product); a size the program "
                         "gives through a definition's argument, as in Add(8), is its parameter's target already")
    cp.add_argument('-c', action='append', default=[], metavar='NAME=VALUE',
                    help="a const's exact value, as a program writes it: 1/2, 0.3, sqrt(2) / 3 (repeatable)")
    from marble_quantum._native.math import budget_knobs
    fields = sorted(name for name, *_ in budget_knobs())
    cp.add_argument('--budget', action='append', default=[], metavar='NAME=VALUE',
                    help='set a compiler budget to a nonnegative integer (repeatable): ' + ', '.join(fields))
    cp.add_argument('--strict', action='store_true', help='treat every warning as an error (exit code 1)')
    cp.add_argument('--lenient', action='store_true', help='report the errors of the obligations as warnings')
    cp.add_argument('--no-lower', action='store_true', help='the realization and its report only: no circuit')
    cp.set_defaults(cost_option_error=cp.error)
    cp.add_argument('--cost', action='append', default=[], metavar='MODEL',
                    help='the cost model the second selected block encoding ranks by: t+r (the default: T + R), '
                         't@EPS (T + m·R, m = ceil(3·log2(1/EPS)) T a rotation synthesized at accuracy EPS) or '
                         'clifford+t@EPS (every Clifford+T gate after that synthesis); EPS an exact decimal such as '
                         '1e-10, or n/d')
    cp.add_argument('--without-rule', action='append', default=[], metavar='NAME',
                    help="leave an exploration rule out, to measure what it adds "
                         "(repeatable; the names are those of the trace: 'windows', 'side cut', ...)")
    cp.add_argument('--trace', action='store_true',
                    help='print the compilation stage by stage, from the program as written to OpenQASM 3 (the '
                         'expanded program, its type, the typed core, its obligations, its reduced form and the rules '
                         'that made it, the exploration rules, the frontier, the selected block encodings, the '
                         'circuits), in plain words, and '
                         'write it to trace.txt')
    cp.add_argument('-o', metavar='DIR', default='.', help='the directory of the files (default: the current one)')


def _pairs(items, what, *, allow_empty_value=False) -> list[tuple[str, str]]:
    out = []
    for item in items:
        name, sep, value = item.partition('=')
        name, value = name.strip(), value.strip()
        if not sep or not name or (not value and not allow_empty_value):
            raise MarbleError('usage', f'expected NAME=VALUE for a {what}, got `{item}`')
        out.append((name, value))
    return out


def _budget(items):
    from marble_quantum._native.math import Budget, _removed_budget_option, _set_budget_option
    limits = Budget()
    seen = set()
    for name, value in _pairs(items, 'budget', allow_empty_value=True):
        if not isinstance(vars(Budget).get(name), property):
            if message := _removed_budget_option(name):
                raise MarbleError('usage', message)
            raise MarbleError('usage', f'unknown budget `{name}` (see marble compile --help)')
        if name in seen:
            raise MarbleError('usage', f'budget `{name}` was given twice')
        try:
            _set_budget_option(limits, name, value)
        except ValueError as err:
            raise MarbleError('usage', str(err)) from None
        seen.add(name)
    return limits


def _exact_text(value: str) -> str:
    from marble_quantum.syntax.printer import exact_decimal
    try:
        return str(exact_decimal(value.replace(' ', '')))
    except ValueError:
        return value


def _targets(items, prog) -> dict[str, list[str]]:
    """-p NAME=SIZE, repeatable, or NAME=SIZE,SIZE: each parameter's target sizes, in decimal, each in the domain; a
    parameter whose size the program gives (marble.expand.given) at that size, and never by -p."""
    from marble_quantum.cli_report import not_given, own_flag_each
    out: dict[str, list[str]] = {p: [str(v)] for p, v in prog.given_values().items()}
    for name, value in _pairs(items, 'target size'):
        if name not in prog.parameters:
            raise MarbleError('usage', f'`{name}` is not a parameter of the program; its parameters are '
                                       f'{", ".join(prog.parameters) or "none"}')
        not_given(prog, (name,), '-p')
        for size in value.split(','):
            try:
                int(size)
            except ValueError:
                raise MarbleError('usage', f'`{size}` is not a valid size for the parameter `{name}`'
                                           + own_flag_each(name, value)) from None
            out.setdefault(name, []).append(size.strip())
    dom = prog.domain()
    for point in itertools.product(*out.values()):  # every target point, all parameters together, must lie in the
        at = dict(zip(out, map(int, point)))        # declared domain, else error[domain]
        dom.check({p: at.get(p, dom.minima.get(p, 0)) for p in prog.parameters})
    return out


def _trace(args, sources, expanded, prog, core: str, report: dict, out: Path, budget) -> str:
    """--trace: the compilation stage by stage (marble_quantum/trace_stages.py), each stage as its command prints it."""
    from marble_quantum import trace_stages
    from marble_quantum._native import compiler
    from marble_quantum.cli_report import typed
    from marble_quantum.compiler_errors import render_compiler
    from marble_quantum.syntax import core_mlir, printer
    least = report['leastRequestedSizes']
    try:
        normal = compiler.normalize(core_mlir.program(prog, given=False, budget=budget), least, budget)
    except compiler.CompilerError as err:
        normal = render_compiler(str(err), sources)
    shown = trace_stages.shown(report)
    given = ', '.join(f'{p} = {number_in_message(g.value)} by {g.where()}' for p, g in prog.given.items())
    cut = ', '.join(f'{k} ≥ {number_in_message(int(v))}' for k, v in least.items())
    return trace_stages.explain(trace_stages.Stages(
        name=Path(args.file).name, written=Path(args.file).read_text(), expanded=printer.program(expanded.program),
        typed=typed(prog), core=core, cut=cut, normal=normal,
        report=report, qasm=(shown['file'], (out / shown['file']).read_text()) if shown else None, given=given))


def _alpha(exact: str | None, decimal: str | None) -> str:
    """A circuit's alpha as a line says it: exactly where that is short, with its decimals where it is no whole number
    or fraction, and by its decimals alone where the exact expression is long."""
    if exact is None or exact == 'unknown':
        return 'α unknown'
    if exact.lstrip('-').replace('/', '').isdigit() or not decimal:
        return f'α = {exact}'
    return f'α = {exact} ≈ {decimal}' if len(exact) <= 40 else f'α ≈ {decimal}'


def _written(report: dict, out: Path) -> str:
    """A line for each circuit of the report: its sizes (and which selection it is, where the two selected block
    encodings differ), its alpha, and its counts and file, or that no circuit was written at that size."""
    circuits = report.get('circuits') or []
    several = len({c.get('headline') for c in circuits}) > 1
    lines = []
    for circuit in circuits:
        target = int(circuit['target'])
        sizes = ', '.join(f'{name} = {size}' for name, size in sorted(report['targets'][target].items()))
        headline = circuit.get('headline')
        row = next((r for r in report.get('frontier') or [] if r.get('headline') == headline), {}).get('alpha') or {}
        instead = circuit.get('writtenInstead') or {}
        alpha = _alpha(instead.get('alphaExact') or (row.get('at') or [None] * (target + 1))[target],
                       None if instead else (row.get('decimal') or [None] * (target + 1))[target])
        label = ', '.join(part for part in (sizes, headline if several else '') if part)
        if circuit.get('file'):
            counts = circuit['afterPasses']
            said = (f"{alpha}, T = {counts['t']}, R = {counts['r']}, qubits = {counts['qubits']}, "
                    f"gates = {counts['gates']} -> {out / circuit['file']}")
        else:
            said = f'{alpha}, no circuit written (see the warning)'
        lines.append((f'{label}: ' if label else '') + said)
    return ''.join(line + '\n' for line in lines)


def cmd_compile(args, sources) -> str:
    import marble_quantum as marble
    from marble_quantum._native import compiler
    from marble_quantum.analysis.warnings import find_warnings
    from marble_quantum.compiler_errors import diagnostics, render_compiler
    from marble_quantum.syntax import core_mlir
    from marble_quantum.types.check import check
    budget = _budget(args.budget)
    # Validate every written value with the complete budget. The last --cost selects the model.
    costs = args.cost or ['t+r']
    for cost in costs:
        try:
            compiler.cost_model(cost, budget=budget)
        except ValueError as err:
            args.cost_option_error(f'argument --cost: {err}')
    expanded = marble.expand_file(args.file, args.lib, sources, args.fixed_sizes)
    prog = check(expanded, budget=budget)
    targets = _targets(args.p, prog)
    # each const as an exact fraction where the literal grammar reads it (1e-1, .1 and 1/3 as eval and the program read
    # them); another text as written, which the compiler refuses with its reason
    consts = {name: _exact_text(value) for name, value in _pairs(args.c, 'const')}
    for name in consts:
        if name not in prog.constants:
            raise MarbleError('usage', f'`{name}` is not a const of the program; its consts are '
                                       f'{", ".join(prog.constants) or "none"}')
    inputs_given(prog, targets, consts)
    never = find_warnings(prog, frozenset({'never'}))
    for w in never:
        print(render(w, sources), file=sys.stderr)
    core = core_mlir.program(prog, budget=budget)
    try:
        report, files, text, failed = compiler.compile(core, targets, consts, args.strict, args.lenient,
                                                       not args.no_lower, budget=budget, cost=costs[-1],
                                                       without_rules=args.without_rule)
    except MarbleError as err:  # the printer's refusal: a text past its budget
        raise err
    except compiler.CompilerError as err:
        raise CompilerFailure(render_compiler(str(err), sources)) from None
    found = diagnostics(text, sources)
    for d in found:
        print(render(d, sources), file=sys.stderr)
    out = Path(args.o)
    out.mkdir(parents=True, exist_ok=True)
    (out / REPORT).write_text(report)
    for name, circuit in files:  # each size's circuit and its unitary file
        (out / name).write_text(circuit)
    parsed = json.loads(report)
    note = compiler.family_size_note(len(parsed['targets']), parsed['leastRequestedSizes'])
    explained = note + '\n' if note else ''
    if args.trace:  # the compile trace, beside the report, a failed compilation's too
        explained = _trace(args, sources, expanded, prog, core, parsed, out, budget) + explained
        (out / TRACE).write_text(explained)
    if failed:
        raise CompilerFailure('error[compile]: the compilation failed (see the report)')
    if never and args.strict:
        raise StrictFailure(f'error[strict]: {len(never)} warning{"s" if len(never) != 1 else ""}, and --strict '
                            'makes warnings errors')
    return explained if args.trace else explained + _written(parsed, out)   # the trace says the files itself
