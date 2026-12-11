"""No nesting depth ends the native compiler: inputs nested 12,000 and 100,000 levels deep, through marble-opt (no pass,
unfold, unfold and normalize) and through compiler.compile, on the release and the dev build beside the tree under test
(native_override.TREE). Each runs in a child process, so a killed process is reported as a failure instead of ending the
suite; each must end in a result or in the refusal of a limit that exists (docs/REFUSALS.md). Products nested over sums
12,000 and 100,000 deep normalize and compile only with MARBLE_LONG=1, as strict xfails until normalization is linear on
them (each runs 90 to 120 s to its guard); the default run holds that as a strict xfail of linear work at 250, 500 and
1,000 levels, which fails in about a second. The product of 12,000 factors compiles to its result in time linear in the
factors, more than a minute, so that one compilation also runs only with MARBLE_LONG=1.

MLIR's own parser, verifier, printer, walks and destruction call themselves once per level of nesting (a region inside a
region, an attribute or a type inside another): those shapes run on a thread whose stack is sized from the text's
nesting. Where the system refuses that stack (here: a process whose free addresses are reserved), the compilation ends
in a located message saying so, never a killed process."""
import ctypes
import functools
import json
import os
import re
import resource
import signal
import subprocess
import sys

import pytest

from native_override import FRONT_END_ENV, MARBLE_OPT, TREE
from test_deep_frontend import SHAPES, nested_source

# The trees beside the one under test: build/release and build/dev.
BUILDS = TREE.parent
# The limits these inputs can reach: the formula reader's fixed depth, and the knobs of docs/REFUSALS.md that bound the text,
# the unfolded program and the compilation's work.
REFUSALS = ('formula-depth:', 'text_size:', 'value_size:', 'unfolded_program_size:', 'compilation_steps:')
PHASES = {
    'parse': (),
    'unfold': ('--marble-unfold',),
    'normalize': ('--marble-unfold', '--marble-normalize'),
    'compile': (),
}
# The source shapes and those written directly as the compiler's input, at each depth: a chain of scales; and the
# nestings MLIR's own code recurses over, sums nested inside sums (regions of the marble dialect), builtin modules
# nested inside modules beside the program (regions of MLIR's own operations), an array attribute nested inside arrays
# and a tuple type nested inside tuples on the program. And a product of many factors, whose realization nests one
# level per factor, at the depth that ended the compiler.
WRITTEN = ('scales', 'binders', 'modules', 'arrays', 'types')
INPUTS = [*[(shape, depth) for shape in (*SHAPES, *WRITTEN) for depth in (2, 12_000, 100_000)],
          *[('products', depth) for depth in (2, 12_000)]]
MODULE = '!m = !marble.matrix<["N"], ["N"]>\nmodule {\n'
HEADER = MODULE + '  marble.program "N >= 2" {\n'
FOOTER = '  }\n}\n'
# Inputs that end in no killed process but in more time than the guard gives, for causes outside this test's subject,
# each reported: normalizing sums nested inside sums is more than linear work in the nesting (1,000 levels 2.8 s, 2,000
# levels 10 s); and MLIR's own handling of regions nested 100,000 deep is quadratic: its verifier walks up from every
# operand to the program, which is isolated from above (about 20 s each time it verifies), and its driver (marble-opt)
# frees nested regions by dropping the references of each region's whole subtree at every level (minutes).
NESTED_SUMS_WORK = 'normalizing sums nested inside sums is more than linear work in the nesting'
MLIR_REGIONS_WORK = "MLIR's verifier and marble-opt's freeing of regions are quadratic in their nesting (LLVM code)"
OVER_TIME = {
    ('binders', 12_000, 'normalize'): NESTED_SUMS_WORK,
    ('binders', 12_000, 'compile'): NESTED_SUMS_WORK,
    ('binders', 100_000, 'parse'): MLIR_REGIONS_WORK,
    ('binders', 100_000, 'unfold'): MLIR_REGIONS_WORK,
    ('binders', 100_000, 'normalize'): MLIR_REGIONS_WORK,
    ('binders', 100_000, 'compile'): NESTED_SUMS_WORK,
    ('modules', 100_000, 'parse'): MLIR_REGIONS_WORK,
    ('modules', 100_000, 'unfold'): MLIR_REGIONS_WORK,
    ('modules', 100_000, 'normalize'): MLIR_REGIONS_WORK,
}
# Products nested over sums, U @ (U + U @ (U + ...)) d deep (the matrix and definitions shapes), have a normal form
# linear in d, but the order of reduction (a term's operands first) takes d(d+1)/2 matrix distribution applications
# (measured on the dev build: 5,050 at d = 100, 31,375 at 250) and about 1.5 d^2 terms (94,874 at 250, 1,504,499 at
# 1,000), so at 12,000 and 100,000 levels it ends in the memory alarm or the time guard, not in its result. Linear work
# needs another order together with a product's left factors kept shared (the order alone
# saves nothing). These cases ask for the result, no refusal either, so they require a result and are strict
# xfail; a meter that refused sooner would not be the fix.
NESTED_PRODUCTS_WORK = ("the reduction order with shared left factors is not built: the present order takes d(d+1)/2 "
                        'matrix distribution applications (31,375 at d = 250) and about 1.5 d^2 terms '
                        '(1,504,499 at d = 1,000) for a normal form linear in d')
NEEDS_STEP_2 = {(shape, depth, phase): NESTED_PRODUCTS_WORK for shape in ('matrix', 'definitions')
                for depth in (12_000, 100_000) for phase in ('normalize', 'compile')}
# Each of those runs to the time guard (90 to 120 s a case), so they run only with MARBLE_LONG=1, still strict xfails,
# and one after another (runs_to_its_limit: one shard holds them all, as each may hold what the machine allows one
# process); the default run holds the requirement of linear work as one strict xfail a shape that fails in about a
# second (test_nested_products_normalize_in_linear_work).
LONG = os.environ.get('MARBLE_LONG') == '1'
# A compilation that ends in its result, in more than a minute: the product of 12,000 factors is priced one factor
# after another, in time linear in the factors (1,500, 3,000 and 12,000 factors take about 8, 17 and 73 s on one
# machine). Its requirement is the test's (a result, no killed process), so it runs with MARBLE_LONG=1 as it is.
OVER_A_MINUTE = {('products', 12_000, 'compile')}
CASES = [pytest.param(shape, depth, phase, build, id=f'{shape}-{depth}-{phase}-{build}',
                      marks=[pytest.mark.runs_to_its_limit] if (shape, depth, phase) in NEEDS_STEP_2 else [])
         for shape, depth in INPUTS for phase in PHASES for build in ('release', 'dev')
         if LONG or (shape, depth, phase) not in {*NEEDS_STEP_2, *OVER_A_MINUTE}]
# Seconds after which a child process is ended: a guard against a hang, never a requirement on time, so it is far
# above what any case that ends takes on a busy machine. The cases that are known to run to their guard (NEEDS_STEP_2)
# take the short one, which is the time each of them costs the long run.
HANG_GUARD = 600
KNOWN_TO_RUN_TO_ITS_GUARD = 120


def run(command, *, env=None, text=None, guard=HANG_GUARD):
    return subprocess.run(['perl', '-e', f'alarm {guard}; exec @ARGV', '--', *command],
                          input=text, capture_output=True, text=True, env=env)


@functools.lru_cache(maxsize=1)
def emitted(shape, depth):
    """The compiler's input of one shape at one depth, written once for its phases and builds, whose cases run one
    after another (CASES): only the last input is kept, as the inputs 100,000 deep are tens of megabytes."""
    result = run([sys.executable, __file__, 'emit', shape, str(depth)], env=FRONT_END_ENV)
    assert result.returncode == 0, (result.returncode, result.stderr[-2000:])
    assert 'marble.return' in result.stdout
    return result.stdout


@pytest.mark.parametrize('shape, depth, phase, build', CASES)
def test_deep_input_ends_in_a_result_or_a_refusal(request, shape, depth, phase, build):
    if (shape, depth, phase) in OVER_TIME:
        pytest.xfail(OVER_TIME[shape, depth, phase])
    needs_step_2 = (shape, depth, phase) in NEEDS_STEP_2
    if needs_step_2:
        request.applymarker(pytest.mark.xfail(reason=NEEDS_STEP_2[shape, depth, phase], strict=True,
                                              raises=AssertionError))
    input_mlir = emitted(shape, depth)
    tree = BUILDS / build
    guard = KNOWN_TO_RUN_TO_ITS_GUARD if needs_step_2 else HANG_GUARD
    if phase == 'compile':
        native = next((tree / 'bindings').glob('_native*.so'), None)
        if native is None:
            pytest.skip(f'{build} native extension is unavailable')
        result = run([sys.executable, __file__, 'compile'], env={**FRONT_END_ENV, 'MARBLE_NATIVE': str(native)},
                     text=input_mlir, guard=guard)
    else:
        opt = tree / 'compiler' / 'marble-opt'
        if not opt.is_file():
            pytest.skip(f'{build} marble-opt is unavailable')
        result = run([sys.executable, __file__, 'opt', str(opt), *PHASES[phase]], text=input_mlir, guard=guard)
    # A case that must end in a result fails as expected only at its time guard (perl's alarm, SIGALRM) or at a
    # refusal: any other end (killed by the system for its memory, a crash) is a failure, never the expected one.
    if needs_step_2 and result.returncode < 0 and result.returncode != -signal.SIGALRM:
        pytest.fail(f'ended by signal {-result.returncode}, not by its time guard: {result.stderr[-2000:]}')
    assert result.returncode in (0, 1), (result.returncode, result.stderr[-2000:])
    assert 'Traceback' not in result.stderr, result.stderr[-2000:]
    if needs_step_2:
        assert result.returncode == 0, ('a refusal where a result is required', result.stderr[-2000:])
    if result.returncode == 1:
        assert 'error' in result.stderr and any(limit in result.stderr for limit in REFUSALS), result.stderr[-2000:]


# The requirement of linear work, at depths a run reaches in about a second: normalizing U @ (U + ...) nested d deep
# (each shape at d = 250, 500 and 1,000) makes at most NODES_PER_OPERATION nodes for each operation of its input: the
# terms normalization made and the operands of every term it built (the pass's statistics, which the dev tool prints). A
# linear normal form makes a bounded number of nodes an operation; the order of reduction about 0.8·d (94,874 terms with
# 315,750 operands for 502 operations at d = 250), so it fails at the first depth.
STEP_2_DEPTHS = (250, 500, 1_000)
NODES_PER_OPERATION = 64


@pytest.mark.xfail(reason=NESTED_PRODUCTS_WORK, strict=True, raises=AssertionError)
@pytest.mark.parametrize('shape', ('matrix', 'definitions'))
def test_nested_products_normalize_in_linear_work(shape):
    from boundary import opt_prints_statistics  # here, not where this file runs as the emitting or compiling child

    if not opt_prints_statistics():
        pytest.skip(f'{MARBLE_OPT} prints no pass statistics (a build without assertions): run it on the dev build')
    for depth in STEP_2_DEPTHS:
        text = emitted(shape, depth)
        operations = text.count(' = marble.')
        result = run([sys.executable, __file__, 'opt', str(MARBLE_OPT), '--mlir-pass-statistics',
                      '--mlir-pass-statistics-display=list', *PHASES['normalize']], text=text)
        assert result.returncode == 0, (depth, operations, result.stderr[-1000:])
        made = {m.group(2): int(m.group(1)) for m in re.finditer(r'\(S\)\s+(\d+) (terms|operands)', result.stderr)}
        assert set(made) == {'terms', 'operands'}, result.stderr[-1000:]
        assert made['terms'] + made['operands'] <= NODES_PER_OPERATION * operations, (depth, operations, made)


# A process whose free addresses are reserved (the build's marble_reserve_address_space, inserted into marble-opt and
# loaded into the compiling Python process) until no free range is as large as the stack a million nested brackets need
# at the least MLIR's parser takes a level: the compilation ends in a located message that names the stack, before any
# of the text is parsed. Reserving works on every platform, where a limit on the address space (RLIMIT_AS) is Linux's.
STACK_REFUSAL = re.compile(r':\d+:\d+: error: .*\[out of a resource: stack: used \d+, allowed \d+\]')
ADDRESS_SPACE_LEFT = 1 << 30  # 1 GiB, the largest free range: the process's own work fits; a million levels do not
REFUSED_DEPTH = 1_000_000


def reserving_library(tree):
    """The build's library that reserves a process's free addresses (compiler/tools/reserve-address-space)."""
    found = sorted((tree / 'compiler').glob('libmarble_reserve_address_space.*'))
    assert found, f'no libmarble_reserve_address_space in {tree / "compiler"}: build the compiler'
    return found[0]


@pytest.mark.parametrize('build', ('release', 'dev'))
@pytest.mark.parametrize('phase', ('parse', 'compile'))
def test_a_stack_the_system_refuses_ends_in_a_located_message(build, phase):
    text = emit('arrays', REFUSED_DEPTH)
    tree = BUILDS / build
    library = reserving_library(tree)
    if phase == 'compile':
        native = next((tree / 'bindings').glob('_native*.so'), None)
        if native is None:
            pytest.skip(f'{build} native extension is unavailable')
        result = run([sys.executable, __file__, 'limited', str(library), 'compile'],
                     env={**FRONT_END_ENV, 'MARBLE_NATIVE': str(native)}, text=text)
    else:
        opt = tree / 'compiler' / 'marble-opt'
        if not opt.is_file():
            pytest.skip(f'{build} marble-opt is unavailable')
        result = run([sys.executable, __file__, 'limited', str(library), 'opt', str(opt)], text=text)
    assert result.returncode == 1, (result.returncode, result.stderr[-2000:])
    assert STACK_REFUSAL.search(result.stderr), result.stderr[-2000:]


def emit(shape, depth):
    import native_override  # noqa: F401
    import marble_quantum as marble
    from marble_quantum.syntax.core_mlir import program

    leaf = '%0 = marble.comp "i", "j" (#marble.scalar<"$i">) : !m\n'
    if shape == 'formula':  # past the source's text budget: the native reader sees the whole nesting
        expression = '1 + 2 * (' * depth + '$i' + ')' * depth
        return HEADER + f'    %0 = marble.comp "i", "j" (#marble.scalar<"{expression}">) : !m\n' + \
            '    marble.return %0 : !m\n' + FOOTER
    if shape == 'scales':
        scales = ''.join(f'    %{k + 1} = marble.scale (#marble.scalar<"2">) %{k} : !m\n' for k in range(depth))
        return HEADER + '    ' + leaf + scales + f'    marble.return %{depth} : !m\n' + FOOTER
    if shape == 'products':
        return HEADER + '    ' + leaf + '    %1 = marble.matmul ' + ', '.join(['%0'] * depth) + ' : (' + \
            ', '.join(['!m'] * depth) + ') -> !m\n    marble.return %1 : !m\n' + FOOTER
    if shape == 'binders':  # Σ s0. Σ s1. … ⟦i⟧, each sum's body the next sum (no indentation: it would be quadratic)
        opened = ''.join(f'%{k + 1} = marble.sum "s{k}" : !marble.shape<["2"]> {{\n' for k in range(depth))
        closed = ''.join(f'marble.yield %{k + 1} : !m\n}} : !m\n' for k in reversed(range(1, depth + 1)))
        innermost = f'%{depth + 1} = marble.comp "i", "j" (#marble.scalar<"$i">) : !m\n'
        return HEADER + opened + innermost + closed + '    marble.return %1 : !m\n' + FOOTER
    if shape == 'modules':  # module { module { … } } beside the program, which the compilation does not read
        return MODULE + 'module {\n' * depth + '}\n' * depth + HEADER[len(MODULE):] + '    ' + leaf + \
            '    marble.return %0 : !m\n' + FOOTER
    if shape in ('arrays', 'types'):  # [[…[1]…]] or tuple<tuple<…i1…>>, an attribute of the program
        deep = '[' * depth + '1' + ']' * depth if shape == 'arrays' else 'tuple<' * depth + 'i1' + '>' * depth
        return MODULE + f'  marble.program "N >= 2" attributes {{deep = {deep}}} {{\n    ' + leaf + \
            '    marble.return %0 : !m\n' + FOOTER
    return program(marble.check_source(nested_source(shape, depth), 'depth.mb'))


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    reserving = None  # the library that reserves the free addresses, for a 'limited' run
    if sys.argv[1] == 'limited':
        reserving, sys.argv[1:] = sys.argv[2], sys.argv[3:]
        os.environ['MARBLE_ADDRESS_SPACE_LEFT'] = str(ADDRESS_SPACE_LEFT)
    if sys.argv[1] == 'emit':
        sys.stdout.write(emit(sys.argv[2], int(sys.argv[3])))
    elif sys.argv[1] == 'opt':
        # inserted into marble-opt before its own code runs: macOS reads the first variable, Linux the second
        inserted = {'DYLD_INSERT_LIBRARIES': reserving, 'LD_PRELOAD': reserving} if reserving else {}
        os.execve(sys.argv[2], [*sys.argv[2:], '-o', os.devnull], {**os.environ, **inserted})
    else:
        import native_override  # noqa: F401
        from marble_quantum._native import compiler

        if reserving:  # once the extension is loaded, so that only the compilation's own work needs room
            ctypes.CDLL(reserving)

        try:
            report, _, diagnostics, failed = compiler.compile(sys.stdin.read(), {'N': ['2']}, {})
        except compiler.CompilerError as error:
            print(error, file=sys.stderr)
            sys.exit(1)
        if failed:
            print(diagnostics, file=sys.stderr)
            sys.exit(1)
        assert isinstance(json.loads(report), dict)
