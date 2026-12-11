"""tools/fuzz.sh: the smoke run, a job of the full check, starts each target from its tracked seeds alone.

libFuzzer keeps what it finds interesting in a corpus directory (build/fuzz/corpus/<target>) and executes all of it
at the start of the next run. Kept across runs, that directory grew with every check of a tree, and executing it
raised the compile target's resident memory toward the run's limit (-rss_limit_mb): the third full check in one tree
failed by that limit, "out-of-memory", whatever the tree held (from the seeds alone the same run peaks
well below the limit). So what the smoke run tests depended on what earlier runs had left, and a tree's check failed
by its age. The smoke run empties the directory first; the long run (tools/fuzz.sh --long), which explores, keeps it."""
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

FUZZ = Path(__file__).resolve().parent.parent / 'tools' / 'fuzz.sh'


def corpus_for(tree: Path, mode: str, target: str) -> subprocess.CompletedProcess:
    """fuzz.sh's own function, run in `tree` as the script runs it for a run of `mode`."""
    found = re.search(r'^corpus_for\(\) \{.*?^\}\n', FUZZ.read_text(), re.M | re.S)
    assert found, 'tools/fuzz.sh has no function corpus_for'
    script = f'set -euo pipefail\nmode={mode}\n{found.group(0)}corpus_for {target}\n'
    return subprocess.run(['bash', '-c', script], cwd=tree, capture_output=True, text=True)


def kept(tree: Path) -> Path:
    corpus = tree / 'build' / 'fuzz' / 'corpus' / 'fuzz_compile'
    corpus.mkdir(parents=True)
    (corpus / 'from-an-earlier-run').write_text('n=1\n')
    return corpus


def test_the_smoke_run_starts_from_an_empty_corpus(tmp_path):
    corpus = kept(tmp_path)
    ran = corpus_for(tmp_path, 'smoke', 'fuzz_compile')
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.strip() == 'build/fuzz/corpus/fuzz_compile'
    assert corpus.is_dir() and not list(corpus.iterdir())


def test_the_long_run_keeps_its_corpus(tmp_path):
    corpus = kept(tmp_path)
    ran = corpus_for(tmp_path, 'long', 'fuzz_compile')
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.strip() == 'build/fuzz/corpus/fuzz_compile'
    assert [path.name for path in corpus.iterdir()] == ['from-an-earlier-run']


def test_a_new_tree_has_its_corpus_directory_made(tmp_path):
    for mode in ('smoke', 'long'):
        ran = corpus_for(tmp_path, mode, f'target_{mode}')
        assert ran.returncode == 0, ran.stderr
        assert (tmp_path / 'build' / 'fuzz' / 'corpus' / f'target_{mode}').is_dir()


def test_every_target_runs_on_the_corpus_the_function_gives_and_the_mode_is_the_argument():
    text = FUZZ.read_text()
    assert re.search(r'--smoke\).*mode=smoke', text) and re.search(r'--long\).*mode=long', text)
    assert 'corpus="$(corpus_for "$target")"' in text
    assert text.count('build/fuzz/corpus') == 1  # named in the function alone


def test_fuzz_targets_have_seeded_execution_counts_and_disable_the_input_timeout():
    text = FUZZ.read_text()
    smoke = re.search(r'--smoke\).*runs=(\d+)', text)
    long = re.search(r'--long\).*runs=(\d+)', text)
    assert smoke and long and 0 < int(smoke[1]) < int(long[1])
    invocation = next(line for line in text.splitlines() if '"build/fuzz/fuzz/$target"' in line)
    assert '-runs="$runs"' in invocation and '-max_total_time' not in invocation
    assert re.search(r' -seed=[1-9]\d* ', invocation) and ' -timeout=0 ' in invocation
    assert ' -rss_limit_mb=' in invocation


def test_certificate_campaign_visits_its_whole_quota_even_when_a_program_is_skipped(monkeypatch, capsys):
    import fuzz_certificate as campaign

    visited = []

    def generator(name):
        def programs(args):
            assert args.seed == 7
            for k in range(args.count):
                visited.append(name)
                yield '' if k == 0 else 'param n >= 1'
        return SimpleNamespace(__name__=name, programs=programs)

    monkeypatch.setattr(campaign, 'SOURCES', ((generator('a'), 2), (generator('b'), 1)))
    monkeypatch.setattr(campaign.marble, 'check_source', lambda source: source)
    monkeypatch.setattr(campaign, 'check', lambda program, points, values: 3)
    monkeypatch.setattr(sys, 'argv', ['fuzz_certificate.py', '--rounds', '2', '--seed', '7'])
    assert campaign.main() == 0
    assert len(visited) == 6 * campaign.BATCH
    assert visited.count('a') == 4 * campaign.BATCH and visited.count('b') == 2 * campaign.BATCH
    summary = capsys.readouterr().out
    assert f'{len(visited)} programs visited' in summary and '2 skipped' in summary
    assert f'{3 * (len(visited) - 2)} bounds compared' in summary
