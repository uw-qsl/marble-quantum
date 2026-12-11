"""The memory net (compiler/lib/Support/MemoryNet.h): a compilation is stopped with a located fault where the memory in
use (what the process holds, less what it holds in blocks the allocator has freed and keeps, where the system says so
exactly) reaches 90% of what the process may use, and the process lives on.

- A request that touches what it allocates past the net, as one block or as many small ones, is stopped there with
  its located fault, the memory in use at or past the net, on long work (compile, simulate, normalize), with or without data the host holds; then the next
  compilation in the same process gives what a fresh process gives. Past the net every watched entry point is stopped.
- Memory reserved and never written is held by nobody: no entry point is stopped for it, and a host block never written
  does not make the stopped request's freed memory count.
- Free memory the allocator cannot vouch for counts, past the net or past the whole: the net stops the compilation with
  its located fault, and the process is never ended for memory it held when the stop was asked.
- glibc: free chunks whose pages were given back are not held.

Every case runs under each allocator configuration (macOS: the nano allocator off and on, MallocNanoZone; glibc: one
arena that keeps what is freed, and glibc's defaults), set in the child's environment, never inherited. Each case is a
child Python process (tests/memory_net_child.py) with the watch test library inserted
(compiler/unittests/WatchMemoryTestLibrary.cpp), which fixes what the process may use and places the request's
allocation on its compilation's thread. No time is measured beyond a generous bound for "it ended"."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from native_override import FRONT_END_ENV, TREE
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ENDED_WITHIN = 60
CHILD = Path(__file__).resolve().parent / 'memory_net_child.py'
GLIBC = sys.platform.startswith('linux') and 'glibc' in (os.confstr('CS_GNU_LIBC_VERSION') or '')
# Each allocator configuration as the variables it sets; every variable any of them names is unset otherwise.
if sys.platform == 'darwin':
    CONFIGURATIONS = {'nano off': {'MallocNanoZone': '0'}, 'nano on': {'MallocNanoZone': '1'}}
elif GLIBC:
    CONFIGURATIONS = {'one arena, kept': {'MALLOC_ARENA_MAX': '1', 'MALLOC_TRIM_THRESHOLD_': '-1'}, 'defaults': {}}
else:
    CONFIGURATIONS = {'defaults': {}}
NAMED = {name for configuration in CONFIGURATIONS.values() for name in configuration}


def fresh_digest():
    """The probe's result in this process, which no allowance limits, as the child digests it."""
    probe = core_mlir.program(marble.check_source(
        'param N >= 2\n[| phase(x^20 + 3 * x, 12) * [x == y] | x, y : Range N |]'))
    return hashlib.sha256(repr(compiler.compile(probe, {'N': [str(2 ** 20)]}, lower=False)).encode()).hexdigest()


def child(configuration, case, *arguments):
    """The child's digest of the probe's result after `case`, which fails the test unless every assertion held."""
    library, = (TREE / 'compiler' / 'unittests').glob('libmarble_watch_memory_test.*')
    insert = 'DYLD_INSERT_LIBRARIES' if sys.platform == 'darwin' else 'LD_PRELOAD'
    env = {name: value for name, value in FRONT_END_ENV.items() if name not in NAMED}
    env.update(CONFIGURATIONS[configuration], **{insert: str(library)})
    done = subprocess.run([sys.executable, str(CHILD), str(library), case, *map(str, arguments)], capture_output=True,
                          text=True, env=env, timeout=ENDED_WITHIN)
    assert done.returncode == 0, f'{done.stdout}\n{done.stderr[-3000:]}'
    last = done.stdout.split()
    assert last[-2] == 'ok', done.stdout
    return last[-1]


@pytest.mark.parametrize('configuration', CONFIGURATIONS)
@pytest.mark.parametrize('entry, host_mib, request_mib, block', [
    ('compile', 0, 256, 0), ('compile', 128, 64, 0), ('compile', 0, 256, 4096), ('simulate', 0, 256, 0),
    ('normalize', 0, 256, 0)])
def test_a_request_that_holds_memory_past_the_net_is_stopped_and_the_next_compilation_is_fresh(
        configuration, entry, host_mib, request_mib, block):
    assert child(configuration, 'touched', entry, host_mib, request_mib, block) == fresh_digest()


@pytest.mark.parametrize('configuration', CONFIGURATIONS)
def test_every_watched_entry_point_is_stopped_by_the_net_and_the_process_lives_on(configuration):
    assert child(configuration, 'every_entry', 92) == fresh_digest()


@pytest.mark.parametrize('configuration', CONFIGURATIONS)
def test_memory_reserved_and_never_written_stops_no_entry_point(configuration):
    assert child(configuration, 'untouched', 80) == fresh_digest()


@pytest.mark.parametrize('configuration', CONFIGURATIONS)
def test_a_host_block_never_written_does_not_make_the_stopped_requests_memory_count(configuration):
    assert child(configuration, 'reserved', 512) == fresh_digest()


@pytest.mark.parametrize('configuration', CONFIGURATIONS)
@pytest.mark.parametrize('percent', [93, 105])
def test_free_memory_the_allocator_cannot_vouch_for_counts_and_the_stopped_process_lives_on(configuration, percent):
    assert child(configuration, 'kept', percent) == fresh_digest()


@pytest.mark.skipif(not GLIBC, reason='glibc only: free chunks whose pages malloc_trim gave back')
@pytest.mark.parametrize('configuration', CONFIGURATIONS if GLIBC else ['none'])
def test_free_chunks_given_back_are_not_held(configuration):
    assert child(configuration, 'trimmed') == fresh_digest()


def test_the_digest_is_the_fresh_result():
    # the comparisons above are between processes: a fresh child gives this process's result
    assert child(next(iter(CONFIGURATIONS)), 'fresh') == fresh_digest()


SOURCES = Path(__file__).resolve().parent.parent


def test_the_memory_held_is_read_in_one_place():
    """What the process holds is read by one function (compiler/lib/Support/MemoryHeld.h), which the memory net and the
    test library that places this test's memory both call: a second reading in C++ (the system's footprint, or the
    resident pages of /proc) could drift from the one the net acts on, and the test would hold the net to another
    number."""
    readers = sorted(str(path.relative_to(SOURCES)) for folder in ('compiler', 'math', 'bindings')
                     for path in (SOURCES / folder).rglob('*')
                     if path.suffix in ('.cpp', '.h')
                     and any(reading in path.read_text(errors='ignore') for reading in ('TASK_VM_INFO', '/proc/self/statm')))
    assert readers == ['compiler/lib/Support/MemoryHeld.h']
