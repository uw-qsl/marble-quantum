"""The toolchain-cache workflow saves on main the caches that the pull-request workflow's jobs restore: FLINT, MLIR with
assertions, the compiler cache of the release build and of the dev build, and Mathlib's downloads. GitHub restores a
cache only under the same key and path, and ccache finds a compile only when it is made the same way, so what the two
files share must stay equal: a change to one that leaves the other behind makes every pull request build MLIR, or
every file of MARBLE, again (hours on a hosted runner), with nothing failing."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / '.github' / 'workflows'
FILES = ('toolchain-cache.yml', 'pull-request.yml')
SHARED = ['Free disk space', 'LLVM 23 and the build tools', 'Restore FLINT 3.6.0',
          'Build FLINT 3.6.0 (first run only)', 'Install FLINT', 'Restore MLIR 23.1.2 with assertions',
          'Restore FLINT 3.6.0 (saved by the toolchain job)',
          'Restore MLIR 23.1.2 with assertions (saved by the toolchain job)',
          'Install elan and the pinned Lean toolchain', 'Cache Mathlib downloads', 'Fetch Mathlib build artifacts']


def jobs(name: str) -> dict[str, str]:
    """Each job of the workflow: its text from its name's line to the next job's."""
    text = (WORKFLOWS / name).read_text()
    body = text[text.index('\njobs:\n') + len('\njobs:\n'):]
    return {part.split(':', 1)[0].strip(): part for part in re.split(r'(?m)^(?=  [\w-]+:\n)', body) if part.strip()}


def steps(job: str) -> list[tuple[str, str]]:
    """Each step of a job, without comment lines: its title (its name, else what it uses) and its text."""
    found: list[list[str]] = []
    in_steps = False
    for line in job.splitlines():
        if line.lstrip().startswith('#'):
            continue
        if line.startswith('    steps:'):
            in_steps = True
        elif in_steps and line.startswith('      - '):
            title = re.match(r'      - (?:name|uses): (.*)', line)
            found.append([title.group(1) if title else line.strip(), line + '\n'])
        elif in_steps and found and line.startswith('        '):
            found[-1][1] += line + '\n'
        elif line.strip():
            in_steps = in_steps and line.startswith('      ')
    return [(title, text) for title, text in found]


def every_step() -> list[tuple[str, str, str, str]]:
    """(file, job, title, text) of every step of both files."""
    return [(name, job, title, text) for name in FILES for job, body in jobs(name).items()
            for title, text in steps(body)]


def test_the_steps_the_two_workflows_share_are_the_same_text_wherever_they_are():
    found = every_step()
    for title in SHARED:
        files = {name for name, _, t, _ in found if t == title}
        texts = {text for _, _, t, text in found if t == title}
        assert files == set(FILES), f'the step "{title}" is in {sorted(files)} only'
        assert len(texts) == 1, f'the step "{title}" differs between its places'
    pythons = {text for _, _, t, text in found if t.startswith('actions/setup-python@')}
    assert len(pythons) == 1, 'setup-python differs: the compiler cache hashes the Python headers its builds read'


def test_each_workflow_builds_mlir_in_one_job_where_no_cache_is_found():
    for name in FILES:
        builds = [text for n, _, title, text in every_step() if n == name and title.startswith('Build MLIR 23.1.2')]
        assert len(builds) == 1, f'{name}: MLIR is built in one job, which the others restore it from'
        assert "if: steps.mlir.outputs.cache-hit != 'true'" in builds[0], name
        assert 'head/tools/build_mlir.sh' in builds[0], name


def test_both_workflows_pin_the_same_checksums_actions_and_compiler_cache_settings():
    texts = [(WORKFLOWS / name).read_text() for name in FILES]
    for pattern in (r'LLVM_APT_SIGNER: (\S+)', r'FLINT_SHA256: (\S+)', r'uses: actions/checkout@(\S+)',
                    r'uses: actions/cache(?:/restore|/save)?@(\S+)', r'(CCACHE_(?!DIR)\w+: .*)'):
        pins = [set(re.findall(pattern, text)) for text in texts]
        assert pins[0] and pins[0] == pins[1], (pattern, pins)
    for text in texts:
        assert re.search(r'actions/checkout@\S+.*\n\s+with:\n\s+path: head\n', text), \
            'both check the tree out at head/: the MLIR cache key hashes head/tools/build_mlir.sh, and ccache hashes ' \
            'paths relative to the build directory'


def test_each_pull_request_build_restores_the_compiler_cache_main_saves_for_it():
    main, pr = jobs('toolchain-cache.yml'), jobs('pull-request.yml')
    presets = re.search(r'preset: \[(.*)\]', main['compiler-cache']).group(1).split(', ')
    assert sorted(presets) == ['dev', 'release']
    saved = dict(steps(main['compiler-cache']))['Save the compiler cache']
    assert 'key: ccache-${{ matrix.preset }}-${{ github.sha }}\n' in saved
    for job, wanted in (('checks', {'release', 'dev'}), ('compare', {'release'})):
        restored = set(re.findall(r'path: \.ccache/(\w+)\n\s+key: ccache-\1-\$\{\{ github\.event\.pull_request\.base'
                                  r'\.sha \}\}\n\s+restore-keys: ccache-\1-\n', pr[job]))
        assert restored == wanted, (job, restored)
    # each build reads its own cache: tools/setup.sh builds release, the quick check builds dev
    for job in ('checks', 'compare'):
        builds = [title for title, text in steps(pr[job]) if re.search(r'run: .*tools/(setup|check)\.sh', text)]
        assert len(builds) == {'checks': 2, 'compare': 2}[job], (job, builds)
        for title, text in steps(pr[job]):
            if re.search(r'run: .*tools/setup\.sh', text):
                assert 'CCACHE_DIR: ${{ github.workspace }}/.ccache/release\n' in text, (job, title)
            if re.search(r'run: .*tools/check\.sh', text):
                assert 'CCACHE_DIR: ${{ github.workspace }}/.ccache/dev\n' in text, (job, title)


def test_main_builds_each_tree_as_the_pull_request_jobs_build_it():
    main = dict(steps(jobs('toolchain-cache.yml')['compiler-cache']))
    pr = dict(steps(jobs('pull-request.yml')['checks']))
    run = lambda text: re.search(r'run: (.*)', text).group(1)
    assert run(main["Build main's release tree"]) == \
        run(pr["Set up the pull request's tree (its .venv, marble installed editable)"])
    dev = main["Build main's dev tree"]
    assert 'cmake --preset dev\n' in dev
    assert re.search(r'(?m)^\s+(CMAKE_BUILD_PARALLEL_LEVEL="\$\(nproc\)" )?cmake --build --preset dev\n', dev)
    # tools/check.sh's dev build: configure (tools/lib.sh), then build, each by its preset alone
    assert 'cmake --preset "$1"' in (ROOT / 'tools' / 'lib.sh').read_text()
    assert 'cmake --build --preset "$preset"' in (ROOT / 'tools' / 'check.sh').read_text()


def test_the_quick_checks_shards_are_every_shard_of_its_count():
    checks = jobs('pull-request.yml')['checks']
    entries = [(int(k), int(p)) for k, p in re.findall(r'- \{shard: (\d+), part: (\d+)\}', checks)]
    count = int(re.search(r'--shard=\$\{\{ matrix\.shard \}\}/(\d+)', checks).group(1))
    assert [k for k, _ in entries] == list(range(count)), (entries, count)
    assert all(p == k + 1 for k, p in entries), 'a part is its shard plus one (the job names count from 1)'
    assert f'of {count}' in re.search(r'name: quick check, part .*', checks).group(0)


def test_the_cache_ages_are_in_units_the_runners_ccache_reads():
    """Ubuntu 24.04's ccache (4.9.1) reads an age in days or seconds only: `8h` failed main's cache job."""
    for name in FILES:
        for age in re.findall(r'--evict-older-than (\S+)', (WORKFLOWS / name).read_text()):
            assert re.fullmatch(r'\d+[ds]', age), (name, age)


def test_the_cached_native_builds_are_for_any_x86_64_machine():
    """A cache is built on one runner and restored on others, whose CPUs differ: FLINT built by its configure's own CPU
    guess (-march=znver5) crashed every pull request's tests on an older runner with an illegal instruction."""
    for name in FILES:
        build = [text for n, _, title, text in every_step() if n == name and title.startswith('Build FLINT')]
        assert len(build) == 1, name
        assert '--build=x86_64-pc-linux-gnu --host=x86_64-pc-linux-gnu' in build[0], name
        assert '-march' not in build[0] and '-mtune' not in build[0], name
    for flags in ('cmake/MarbleFlags.cmake', 'CMakeLists.txt', 'CMakePresets.json', 'tools/build_mlir.sh'):
        assert not re.search(r'-march=native|-mcpu=native|-mtune=native', (ROOT / flags).read_text()), flags


def test_a_package_source_marble_does_not_use_cannot_fail_a_job():
    """`apt-get update` asks every source the runner's image carries and fails when one answers with an error: one
    such source answered 403 Forbidden and failed main's cache job before it built anything. Each step that updates
    first keeps Ubuntu's own source alone, and then adds only the source it installs from."""
    updating = [(name, job, title, text) for name, job, title, text in every_step()
                if re.search(r'apt-get\b.*\bupdate\b', text)]
    assert updating, 'no step updates the package lists: is this test still reading the steps?'
    for name, job, title, text in updating:
        first = re.search(r'apt-get\b.*\bupdate\b', text).start()
        assert 'find /etc/apt/sources.list.d -type f ! -name ubuntu.sources -delete' in text[:first], (name, job, title)
        added = set(re.findall(r'/etc/apt/sources\.list\.d/([\w.-]+)', text)) - {'ubuntu.sources'}
        assert added == {'llvm.list'}, (name, job, title, added)


def test_every_download_is_asked_for_again_when_it_fails():
    """A download from a server with no mirror (LLVM's packages and key, an archive on GitHub) is retried, so that a
    short outage there does not fail a job that takes hours."""
    for name, job, title, text in every_step():
        for line in re.findall(r'(?m)^\s*(?:sudo )?curl .*$', text):
            assert '--retry 5 --retry-all-errors' in line, (name, job, title, line.strip())
        if 'llvm.list' in text:
            after = text[text.index('llvm.list'):]
            calls = re.findall(r'(?m)^\s*sudo apt-get (.*)$', after)
            assert len(calls) == 2, (name, job, title, calls)
            assert all(call.startswith('-o Acquire::Retries=5 ') for call in calls), (name, job, title, calls)


def test_one_failed_scheduled_run_leaves_the_caches_alive():
    """GitHub removes a cache that nothing has read for seven days. The schedule is the only reader when no pull
    request is open, so two runs in a row must fit in seven days: one may fail."""
    text = (WORKFLOWS / 'toolchain-cache.yml').read_text()
    crons = re.findall(r"- cron: '(.*)'", text)
    assert len(crons) == 1, crons
    minute, hour, day, month, weekday = crons[0].split()
    assert (month, weekday) == ('*', '*') and minute.isdigit() and hour.isdigit(), crons[0]
    every = re.fullmatch(r'\*/(\d+)', day)
    assert every, f'the day field {day!r} is not "every k days"'
    days = int(every.group(1))
    # the days of a month are 1, 1 + k, ...: the longest gap between two runs is k days (the month's end is shorter)
    assert 2 * days < 7, \
        f'every {days} days: after one failed run the next comes {2 * days} days after the last good one'
