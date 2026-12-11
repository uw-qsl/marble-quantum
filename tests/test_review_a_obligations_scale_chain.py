"""Count the work of finding scale guards for an obligation."""
import os
import re
import subprocess
from pathlib import Path

import marble_quantum as marble
from marble_quantum.syntax import core_mlir
import growth_targets

ROOT = Path.cwd()
OPT = os.environ.get('MARBLE_OPT', str(ROOT / 'build/dev/compiler/marble-opt'))
LINEAR = 1.1


def nested(k):
    body = '[| 1 / (i - j) | i, j : Range N |]'
    for level in range(k):
        body = f'[N >= {level + 1}] * ({body})'
    return f'param N >= 1\n{body}\n'


def statistics(source, tmp_path, k):
    path = tmp_path / f'nested-{k}.mlir'
    path.write_text(core_mlir.program(marble.check_source(source, '<review>')))
    out = subprocess.run([OPT, str(path), "--marble-obligations=exploratory=true", '--mlir-pass-statistics', '-o',
                          os.devnull], capture_output=True, text=True, timeout=600)
    stats = {name: int(value) for value, name in re.findall(r'\(S\)\s+(\d+)\s+([\w-]+)', out.stderr)}
    return stats


def test_scale_guard_paths_are_counted_and_linear(tmp_path):
    points = []
    for k in (25, 50, 100, 200):
        stats = statistics(nested(k), tmp_path, k)
        assert stats['path-guards'] == k, stats
        assert stats['path-steps'] >= k, stats
        points.append((k, stats['path-steps']))
    order = growth_targets.order(points)
    assert order is not None and order <= LINEAR, (points, order)
