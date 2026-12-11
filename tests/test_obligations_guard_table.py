"""The obligations report lists each guard once: a `guards` table, each guard with the index of the guard
it sits within, and each obligation naming the index of its innermost guard, so k nested guarded scales give k guards
and k obligations, not k(k + 1)/2 path entries. Read back from the table, every obligation's path condition is the one
the report listed in full before the table (tests/ledger/obligation_paths.tsv, written from that build): on the corpus,
on generated nestings, and on k nested guarded scales through k = 4,096. There the analysis itself is linear in k (the
paths are shared and asked once per node): the report's size, the work of its guards table
(guard-table-steps), the guards put into paths (path-guards) and the paths' work (path-steps). The proofs that try every
guard of a site's path (its assumptions, its witness search) read that path whole, a few times per site that reaches
them and never for a site its facts or its own guard decide (path-reads). Work counted, never time."""
from __future__ import annotations

import json
import os
import re
import subprocess
from collections import Counter

import pytest

import growth_targets
import obligation_paths as paths
from marble_quantum._native import compiler
from native_override import MARBLE_OPT

LINEAR = 1.1  # the upper half's growth order of a quantity linear in k, with slack
LADDER = tuple(2 ** e for e in range(4, 13))  # k = 16 to 4,096
STATISTIC = re.compile(r'\(S\)\s+(\d+)\s+([\w-]+)')


# The site of each scale's factor: proved by a fact (N != 0 on N >= 2), by its own guard (N - l - 3 != 0 under
# [N != l + 3]), or witnessed (N - 2 is 0 at N = 2, where every guard holds).
SITES = {'fact': '1 / N', 'own guard': '1 / (N - {guard})', 'witnessed': '1 / (N - 2)'}


def nested_scales(k: int, site: str = 'fact') -> str:
    """k guarded scales nested, scale l (1 innermost) `[N != l + 3] * site`, each factor one site: with the site `1 / N`,
    the program whose report listed k(k + 1)/2 path entries before the table."""
    ops = ['!m = !marble.matrix<["N"], ["N"]>', 'module {', '  marble.program "N >= 2" {',
           '    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m']
    for level in range(1, k + 1):
        factor = f'[N != {level + 3}] * ({SITES[site].format(guard=level + 3)})'
        ops.append(f'    %{level} = marble.scale (#marble.scalar<"{factor}">) %{level - 1} : !m')
    ops.extend([f'    marble.return %{k} : !m', '  }', '}'])
    return '\n'.join(ops) + '\n'


def expected_nested_paths(k: int) -> list[list[str]]:
    """The site of scale l lies under its own guard and the guards of every scale outside it, outermost first."""
    return [[f'[N != {outer + 3}]' for outer in range(k, level - 1, -1)] for level in range(1, k + 1)]


def check_table(found: dict) -> None:
    """Each guard once, within an earlier one; each obligation's path a guard of the table or none; every guard read."""
    guards = found['guards']
    entries = [(g['guard'], g['within']) for g in guards]
    assert len(set(entries)) == len(entries), [e for e, n in Counter(entries).items() if n > 1]
    assert all(within is None or 0 <= within < at for at, (_, within) in enumerate(entries)), entries
    reached = set()
    for o in found['obligations']:
        at = o['path']
        assert at is None or 0 <= at < len(guards), o
        while at is not None and at not in reached:
            reached.add(at)
            at = guards[at]['within']
    assert reached == set(range(len(guards))), sorted(set(range(len(guards))) - reached)


def test_every_path_read_from_the_table_is_the_path_listed_in_full_before_it():
    found, recorded = Counter(paths.rows()), Counter(paths.recorded())
    missing, extra = sorted((recorded - found).elements()), sorted((found - recorded).elements())
    assert not missing and not extra, {'recorded, not read back': missing[:20], 'read back, not recorded': extra[:20]}


def test_each_guard_is_listed_once_within_an_earlier_guard():
    for name, found in paths.reports():
        try:
            check_table(found)
        except AssertionError as error:
            raise AssertionError(f'{name}: {error}') from None


def test_a_witnessed_sites_message_names_its_whole_path_condition():
    """A witnessed site's diagnostic says where it is reached: where every guard of its path holds, read from the
    table, outermost first (the report's path and the message's are the same)."""
    named = 0
    for name, text in (*paths.corpus_programs(), *paths.generated_programs()):
        report, diagnostics, _ = compiler.obligations(text, {}, False, False, True)
        found = json.loads(report)
        for o in found['obligations']:
            path = paths.path_condition(found['guards'], o['path'])
            if o['state'] == 'witnessed' and path:
                said = f', where {" and ".join(path)} holds; the obligation is {o["obligation"]}'
                assert said in diagnostics, (name, said, diagnostics)
                named += 1
    assert named >= len(paths.FAMILIES), named


@pytest.mark.parametrize('k', [1, 2, 7, 64, 512])
def test_nested_scales_read_back_in_full(k):
    found = json.loads(compiler.obligations(nested_scales(k))[0])
    check_table(found)
    assert len(found['guards']) == k
    read = [paths.path_condition(found['guards'], o['path']) for o in found['obligations']]
    assert read == expected_nested_paths(k)


def test_a_compile_report_embeds_the_same_guards_table():
    text = nested_scales(4)
    compilation, _, diagnostics, failed = compiler.compile(text, {'N': ['2']}, {}, lower=False)
    assert not failed, diagnostics
    assert json.loads(compilation)['obligations'] == json.loads(compiler.obligations(text)[0])


def pass_run(tmp_path, k: int, site: str) -> tuple[dict, dict, int]:
    """The pass on k nested scales: its statistics, its report, and the report's bytes."""
    program, report = tmp_path / f'nested-{k}.mlir', tmp_path / f'nested-{k}.json'
    program.write_text(nested_scales(k, site))
    run = subprocess.run([str(MARBLE_OPT), str(program), f'--marble-obligations=exploratory=true report={report}',
                          '--mlir-pass-statistics', '-o', os.devnull], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    statistics = {name: int(value) for value, name in STATISTIC.findall(run.stderr)}
    assert 'sites' in statistics, f'no pass statistics: MARBLE_OPT ({MARBLE_OPT}) must be an assertions build'
    text = report.read_text()
    found = json.loads(text)
    assert statistics['sites'] == k and len(found['obligations']) == k, statistics
    return statistics, found, len(text.encode())


LINEAR_WORK = ('guard-table-steps', 'path-guards', 'path-steps')


@pytest.mark.parametrize('site', ['fact', 'own guard'])
def test_the_report_and_the_analysis_grow_linearly_in_nesting(tmp_path, site):
    """Sites decided by a fact or by their own guard (the guard index along the shared paths): the report and every
    counted work of the paths linear in k through k = 4,096, and no proof reads a whole path."""
    points = {name: [] for name in ('report bytes', *LINEAR_WORK)}
    for k in LADDER:
        statistics, found, size = pass_run(tmp_path, k, site)
        points['report bytes'].append((k, size))
        for name in LINEAR_WORK:
            points[name].append((k, statistics.get(name)))
        assert statistics.get('path-reads') == 0, (k, statistics)
        assert {o['state'] for o in found['obligations']} == {'proved'}, k
    for name, ladder in points.items():
        assert all(n is not None for _, n in ladder), (name, ladder)
        order = growth_targets.order(ladder)
        assert order is not None and order <= LINEAR, (name, ladder, order)
    check_table(found)
    assert len(found['guards']) == LADDER[-1]
    read = [paths.path_condition(found['guards'], o['path']) for o in found['obligations']]
    assert read == expected_nested_paths(LADDER[-1])


def test_a_proof_that_tries_every_guard_reads_only_its_own_path(tmp_path):
    """Witnessed sites: the assumptions and the witness search try every guard of the site's path, so they read it
    whole, a few times per site and no more (between once and 4 times its guards, plus one), while the building and
    indexing of the paths stay linear in k."""
    points = {name: [] for name in LINEAR_WORK}
    for k in LADDER[:5]:  # k = 16 to 256: the reads themselves are the sum of the paths
        statistics, found, _ = pass_run(tmp_path, k, 'witnessed')
        for name in LINEAR_WORK:
            points[name].append((k, statistics[name]))
        witnessed = [len(paths.path_condition(found['guards'], o['path'])) for o in found['obligations']
                     if o['state'] == 'witnessed']
        assert len(witnessed) == k, (k, statistics)
        assert sum(witnessed) <= statistics['path-reads'] <= 4 * sum(d + 1 for d in witnessed), (k, statistics)
    for name, ladder in points.items():
        order = growth_targets.order(ladder)
        assert order is not None and order <= LINEAR, (name, ladder, order)
