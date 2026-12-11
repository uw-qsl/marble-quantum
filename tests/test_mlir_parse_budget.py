"""The native reader charges the source before giving it to the MLIR parser."""

import re
import signal
import subprocess
import sys

import pytest

from native_override import FRONT_END_ENV
from test_compilation_watch import DEV_EXTENSION, ENDED_WITHIN, assert_located, ended, needs_dev

from marble_quantum._native import compiler, math


PROGRAM = '''!m = !marble.matrix<["2"], ["2"]>
marble.program "" {
  %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
  marble.return %0 : !m
}
'''


@pytest.mark.parametrize('line', ('marble.smoke 0\n', '"marble.smoke"() {count = 0 : i64} : () -> ()\n', '// text\n'))
def test_mlir_text_is_charged_before_parsing(line):
    counts = []
    for width in (512, 1024, 2048, 4096):
        source = PROGRAM + line * width
        with pytest.raises(compiler.CompilerError, match='reading MLIR program text') as error:
            compiler.verify(source, budget=math.Budget(compilation_steps=1))
        message = str(error.value)
        assert '<marble>:1:1' in message and '--budget compilation_steps=' in message, message
        charge = re.search(r'Next work charge: (\d+) steps', message)
        assert charge, message
        counts.append(int(charge[1]))
    for previous, current in zip(counts[1:], counts[2:]):
        assert 1.8 * previous <= current <= 2.2 * previous
    assert compiler.verify(PROGRAM + line, budget=math.Budget())


PARSE_CHILD = r'''
import os
import signal
import sys

signal.signal(signal.SIGINT, signal.default_int_handler)
import native_override  # noqa: F401
from marble_quantum._native import compiler
from test_mlir_parse_budget import PROGRAM

# Start with generated operations so that the first parser checkpoint is one of them.
source = 'marble.smoke 0\n' * int(sys.argv[1]) + PROGRAM
print('parsing', flush=True)
try:
    compiler.verify(source)
except KeyboardInterrupt as fault:
    print('interrupted:', fault, flush=True)
except compiler.CompilerError as fault:
    print('stopped:', fault, flush=True)
os.environ.pop('MARBLE_TEST_MEMORY_MAY_USE_PERCENT_OF_START', None)
print('lives on:', bool(compiler.verify(PROGRAM)), flush=True)
'''


def parse_in_a_child(*, interrupt=False, **settings):
    env = {**FRONT_END_ENV, **settings}
    with subprocess.Popen([sys.executable, '-c', PARSE_CHILD, '300000'], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, env=env) as child:
        try:
            assert child.stdout.readline().strip() == 'parsing'
            return ended(child, signals=int(interrupt), gap=0.06)
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate(timeout=ENDED_WITHIN)


def assert_reader_stop(out, err, status, prefix):
    assert status == 0 and 'lives on: True' in out, (out, err)
    stopped = next((line for line in out.splitlines() if line.startswith(prefix)), '')
    assert 'during reading and verifying the program' in stopped, (out, err)
    assert re.match(re.escape(prefix) + r' <marble>:\d+:\d+: error:', stopped), (out, err)
    assert_located(stopped)
    return stopped


def test_a_stop_during_mlir_parse_is_reported_at_the_reader():
    result = parse_in_a_child(interrupt=True)
    stopped = assert_reader_stop(*result, 'interrupted:')
    assert 'the compilation was interrupted (Ctrl-C)' in stopped
    assert re.search(r'after [1-9]\d* steps of compilation_steps', stopped), result
    assert '\nmarble.smoke 0\n' in result[0], result


@needs_dev
def test_the_memory_net_stops_a_prepaid_parse_within_one_watch_interval():
    # The whole allowance lies below the host footprint. A parse that misses a check is ended at the next reading.
    result = parse_in_a_child(MARBLE_NATIVE=str(DEV_EXTENSION), MARBLE_TEST_MEMORY_MAY_USE_PERCENT_OF_START='50')
    stopped = assert_reader_stop(*result, 'stopped:')
    assert 'the compilation was stopped by the memory net' in stopped
