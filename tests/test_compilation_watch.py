"""The watcher of a compilation (compiler/include/marble/Support/CompilationWatch.h): Ctrl-C and the memory net end a
compilation at its next check with a located fault, never a result, and the process lives on; a second Ctrl-C, or the
memory at the whole of what the process may use, ends the process with the fault's message.

Each case runs a compilation in a child Python process that takes minutes unless it is stopped: the walk of the sets of
phase(x^20 + 3 x, 12) on 26 bits, which charges its meter at every set and holds only its path. The child prints when it
starts; the test interrupts it, or a test-only limit stops it, and the child reports how the compilation ended and then
compiles a small program, to show that it lives on. No time is measured beyond a generous bound for "it ended".

What the process may use, a compilation that never answers a stop, and one that takes long to return once it has
answered are test-only switches of a build with assertions (MARBLE_TEST_MEMORY_MAY_USE_PERCENT_OF_START,
MARBLE_TEST_COMPILATION_IGNORES_STOPS, MARBLE_TEST_COMPILATION_RETURNS_AFTER_MILLISECONDS): a release build has none of
them, so no setting changes the net. Those cases run the dev build's extension, the others the extension under test.
The limit is 50% of the memory in use at the start, so that the process is past the whole allowance at once; for the
end of the process, 110%, with a compilation that grows (the normalization of 4,000 shifted diagonals), so that it
reaches the whole after the net has asked it to stop. The net between 90% and the whole is tests/test_memory_net.py's,
on both builds."""
import functools
import signal
import subprocess
import sys
import time

import pytest

from native_override import FRONT_END_ENV, TREE

# Generous: the stop comes at the compilation's next charge, within one watch interval (20 ms) of the interrupt.
ENDED_WITHIN = 60
DEV_EXTENSION = next((TREE.parent / 'dev' / 'bindings').glob('_native*.so'), TREE.parent / 'dev' / 'bindings' / 'none')

CHILD = r'''
import json
import os
import signal
import sys

# Ctrl-C as a terminal gives it, whoever started the test: a shell's background job (`pytest &`) ignores SIGINT, and
# a Python started ignoring it installs no KeyboardInterrupt.
signal.signal(signal.SIGINT, signal.default_int_handler)

import native_override  # noqa: F401  (MARBLE_NATIVE's extension, before marble loads one)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

if os.environ.get('WORK') == 'grows':  # a normalization that grows by tens of MB over a second or so
    grows = core_mlir.program(marble.check_source('param n >= 1\n[| ' + ' + '.join(
        f'[i == (j + {t}) mod 2^n] * {t + 1}' for t in range(4000)) + ' | i, j : Qubits n |]'))
    work = lambda: compiler.normalize(grows, {'n': '40'})
else:
    long = core_mlir.program(marble.check_source(
        'param N >= 2\n[| phase(x^20 + 3 * x, 12) * [x == y] | x, y : Range N |]'))
    work = lambda: compiler.compile(long, {'N': [str(2 ** int(sys.argv[1]))]}, lower=False)
print('compiling', flush=True)
try:
    work()
    print('finished', flush=True)
except KeyboardInterrupt as stop:
    print('interrupted:', stop, flush=True)
except compiler.CompilerError as stop:
    print('stopped:', stop, flush=True)
os.environ.pop('MARBLE_TEST_MEMORY_MAY_USE_PERCENT_OF_START', None)
os.environ.pop('MARBLE_TEST_COMPILATION_RETURNS_AFTER_MILLISECONDS', None)
small = core_mlir.program(marble.check_source('param N >= 2\n[| [i == j] | i, j : Range N |]'))
print('lives on:', len(json.loads(compiler.compile(small, {'N': ['4']}, lower=False)[0])['frontier']), flush=True)
'''


def started(extension=None, *, bits=26, **switches):
    """The child, once it says it is compiling."""
    env = {**FRONT_END_ENV, **switches}
    if extension is not None:
        env['MARBLE_NATIVE'] = str(extension)
    child = subprocess.Popen([sys.executable, '-c', CHILD, str(bits)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, env=env)
    assert child.stdout.readline().strip() == 'compiling', child.stderr.read()
    return child


def ended(child, *, signals=0, gap=1.0):
    """The child's output and status once it ended (killed past ENDED_WITHIN, which fails): after `signals`
    interrupts, `gap` seconds apart, the first `gap` seconds into its compilation."""
    try:
        for _ in range(signals):
            time.sleep(gap)
            child.send_signal(signal.SIGINT)
        out, err = child.communicate(timeout=ENDED_WITHIN)
    except subprocess.TimeoutExpired:
        child.kill()
        out, err = child.communicate()
        pytest.fail(f'the compilation did not end within {ENDED_WITHIN} s: {out!r} {err[-1000:]!r}')
    return out, err, child.returncode


def assert_located(text):
    """The fault says where the compilation was and what it had done: a stage, the steps so far, the memory."""
    assert ' during ' in text and 'steps of compilation_steps' in text, text
    assert 'bytes when the compilation started' in text and 'it may use' in text, text


def test_ctrl_c_ends_a_compilation_with_its_located_fault_and_the_process_lives_on():
    out, err, status = ended(started(), signals=1)
    assert status == 0, (out, err[-2000:])
    interrupted = next((line for line in out.splitlines() if line.startswith('interrupted:')), None)
    assert interrupted is not None, (out, err[-2000:])
    assert 'the compilation was interrupted (Ctrl-C)' in interrupted and 'No result is given' in interrupted
    assert_located(interrupted)
    assert 'lives on: ' in out, out


def needs_dev(test):
    """The test-only switches need a build with assertions: without one the test fails (no test is skipped)."""
    @functools.wraps(test)
    def with_the_dev_build():
        assert DEV_EXTENSION.is_file(), f'the test-only switches need a build with assertions: no {DEV_EXTENSION}'
        return test()
    return with_the_dev_build


@needs_dev
def test_the_memory_net_ends_a_compilation_with_its_located_fault_and_the_process_lives_on():
    out, err, status = ended(started(DEV_EXTENSION, MARBLE_TEST_MEMORY_MAY_USE_PERCENT_OF_START='50'))
    assert status == 0, (out, err[-2000:])
    stopped = next((line for line in out.splitlines() if line.startswith('stopped:')), None)
    assert stopped is not None, (out, err[-2000:])
    assert 'the compilation was stopped by the memory net' in stopped and 'not a result' in stopped, stopped
    assert "the test's limit" in stopped and 'free memory your session holds' in stopped, stopped
    assert_located(stopped)
    assert 'lives on: ' in out, out


@needs_dev
def test_the_memory_net_stops_the_phase_point_table_within_one_watch_interval():
    # At this width pricing takes the point table and charges it in advance. The whole allowance is already below
    # the starting footprint, so an unacknowledged stop ends the child on the watcher's next reading.
    out, err, status = ended(started(DEV_EXTENSION, bits=20, MARBLE_TEST_MEMORY_MAY_USE_PERCENT_OF_START='50'))
    assert status == 0, (out, err[-2000:])
    stopped = next((line for line in out.splitlines() if line.startswith('stopped:')), None)
    assert stopped is not None and 'the compilation was stopped by the memory net' in stopped, (out, err[-2000:])
    assert_located(stopped)
    assert 'lives on: ' in out, out


@needs_dev
def test_a_compilation_that_answered_the_net_is_left_to_return_however_long_it_takes():
    # The whole allowance lies below what the process holds from the start, and the compilation, once it has answered
    # the net's request, takes 25 of the watcher's intervals to return: the watcher reads the memory past the whole
    # at each of them and leaves the process alone, since the compilation has answered. (It ended the process at the
    # first such reading: on a loaded machine a compilation still returning was taken for one that never checks.)
    out, err, status = ended(started(DEV_EXTENSION, MARBLE_TEST_MEMORY_MAY_USE_PERCENT_OF_START='50',
                                     MARBLE_TEST_COMPILATION_RETURNS_AFTER_MILLISECONDS='500'))
    assert status == 0, (out, err[-2000:])
    stopped = next((line for line in out.splitlines() if line.startswith('stopped:')), None)
    assert stopped is not None and 'the compilation was stopped by the memory net' in stopped, (out, err[-2000:])
    assert 'so the process ends here' not in err, err[-2000:]
    assert 'lives on: ' in out, out


@needs_dev
def test_the_memory_at_the_whole_limit_ends_the_process_with_the_fault():
    # The whole allowance ends the process where the compilation does not stop when the net asks (a loop that never
    # checks) and grows on to the whole: one that does stop ends at its next check, as the tests above show.
    out, err, status = ended(started(DEV_EXTENSION, MARBLE_TEST_MEMORY_MAY_USE_PERCENT_OF_START='110',
                                     MARBLE_TEST_COMPILATION_IGNORES_STOPS='1', WORK='grows'))
    assert status == 1 and 'lives on' not in out, (status, out, err[-2000:])
    assert 'error: MARBLE: the compilation was stopped by the memory net' in err, err[-2000:]
    assert 'so the process ends here' in err, err[-2000:]


@needs_dev
def test_a_second_ctrl_c_ends_a_compilation_that_never_checks_and_the_process():
    out, err, status = ended(started(DEV_EXTENSION, MARBLE_TEST_COMPILATION_IGNORES_STOPS='1'), signals=2)
    assert status == 130 and 'lives on' not in out, (status, out, err[-2000:])
    assert 'error: MARBLE: the compilation was interrupted (Ctrl-C)' in err, err[-2000:]
    assert 'so the process ends here' in err, err[-2000:]
