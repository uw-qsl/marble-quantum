"""The statistics of a fuzzing run: totals kept by the supervisor, a line appended to stats.jsonl every 60 s, the
checkpoint they are saved in, and summary.md at the end."""
from __future__ import annotations

import json
import resource
import sys
import time
from collections import Counter
from pathlib import Path


def own_peak_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1 << 20) if sys.platform == 'darwin' else r / 1024, 1)


class Totals:
    def __init__(self, saved: dict | None = None):
        saved = saved or {}
        self.programs = saved.get('programs', 0)
        self.by_generator = Counter(saved.get('by_generator', {}))
        self.outcomes = Counter(saved.get('outcomes', {}))
        self.reached = Counter(saved.get('reached', {}))
        self.coverage = Counter(saved.get('coverage', {}))
        self.restarts = saved.get('restarts', 0)
        self.workers_peak_mb = saved.get('workers_peak_mb', 0.0)
        self.slowest = saved.get('slowest', {})                  # what -> [seconds, generator]
        self.interval = Counter()                                # programs by generator since the last stats line

    def done(self, msg: dict) -> None:
        self.programs += 1
        self.by_generator[msg['gen']] += 1
        self.interval[msg['gen']] += 1
        self.outcomes[msg['outcome']] += 1
        self.reached.update(msg.get('reached', {}))
        self.coverage.update(msg.get('coverage', {}))
        self.workers_peak_mb = max(self.workers_peak_mb, msg.get('rss', 0))
        for what, s in msg.get('seconds', {}).items():
            if s > self.slowest.get(what, [0])[0]:
                self.slowest[what] = [s, msg['gen']]

    def lost(self, gen: str, outcome: str) -> None:
        """A program whose worker was killed (timeout, memory) or died."""
        self.programs += 1
        self.by_generator[gen] += 1
        self.interval[gen] += 1
        self.outcomes[outcome] += 1

    def saved(self) -> dict:
        return {'programs': self.programs, 'by_generator': dict(self.by_generator), 'outcomes': dict(self.outcomes),
                'reached': dict(self.reached), 'coverage': dict(self.coverage), 'restarts': self.restarts,
                'workers_peak_mb': self.workers_peak_mb, 'slowest': self.slowest}

    def line(self, elapsed: float, interval_seconds: float, store) -> dict:
        rate = {g: round(n / interval_seconds, 2) for g, n in sorted(self.interval.items())}
        self.interval = Counter()
        return {
            'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_seconds': round(elapsed),
            'programs': self.programs, 'programs_per_second': round(self.programs / max(elapsed, 1e-9), 2),
            'programs_per_second_now': round(sum(rate.values()), 2),
            'by_generator': {g: {'programs': n, 'per_second_now': rate.get(g, 0.0)}
                             for g, n in sorted(self.by_generator.items())},
            'outcomes': dict(sorted(self.outcomes.items())), 'reached': dict(sorted(self.reached.items())),
            'coverage': dict(sorted(self.coverage.items())), 'worker_restarts': self.restarts,
            'memory_mb': {'supervisor_peak': own_peak_mb(), 'workers_peak': self.workers_peak_mb},
            'findings': {'signatures': len(store.known), 'occurrences': sum(r['count'] for r in store.known.values())},
            'slowest_seconds': self.slowest,
        }


def summary(path: Path, config: dict, totals: Totals, store, elapsed: float, start_mb: float, stopped: str) -> None:
    """runs/NAME/summary.md."""
    lines = [f'# Fuzzing run {path.parent.name}', '',
             f'- seed {config["seed"]}, {config["workers"]} workers, {elapsed / 3600:.2f} h ({stopped}); '
             f'generators: {", ".join(config["generators"])}',
             f'- git commit {store.meta["git_commit"]}, Python {store.meta["python"]}, '
             f'MARBLE_FAULT={store.meta["MARBLE_FAULT"] or "(none)"}',
             f'- programs: {totals.programs:,} ({totals.programs / max(elapsed, 1e-9):.1f} per second, '
             f'{totals.programs / max(elapsed, 1e-9) / config["workers"]:.2f} per worker)',
             f'- worker restarts: {totals.restarts}; memory: supervisor {start_mb:.0f} MB at the start, '
             f'{own_peak_mb():.0f} MB peak; workers {totals.workers_peak_mb:.0f} MB peak', '',
             '## Findings', '']
    if store.baseline_hits:
        lines += ['Signatures of the baseline run, counted apart: ' +
                  ', '.join(f'{h} ({n})' for h, n in sorted(store.baseline_hits.items())), '']
    if not store.known:
        lines.append('None.')
    else:
        lines += ['| hash | oracle | count | first seen (s) | signature |', '|---|---|---|---|---|']
        for h, r in sorted(store.known.items(), key=lambda kv: kv[1]['first_seen']):
            where = f'[{h}](findings/{h}/)' if r['kept'] else h
            lines.append(f'| {where} | {r["oracle"]} | {r["count"]} | {r["first_seen"]:.0f} | '
                         f'`{r["signature"].replace("|", "/")}` |')
    lines += ['', '## Programs by generator', '', '| generator | programs |', '|---|---|']
    lines += [f'| {g} | {n:,} |' for g, n in sorted(totals.by_generator.items())]
    lines += ['', '## Outcomes', '', '| outcome | programs |', '|---|---|']
    lines += [f'| {o} | {n:,} |' for o, n in sorted(totals.outcomes.items())]
    lines += ['', '## Checks reached, by oracle', '', '| oracle | checks |', '|---|---|']
    lines += [f'| {o} | {n:,} |' for o, n in sorted(totals.reached.items())]
    lines += ['', '## Coverage', '', '| what | count |', '|---|---|']
    lines += [f'| {c} | {n:,} |' for c, n in sorted(totals.coverage.items())]
    lines += ['', '## Slowest', '', '| what | seconds | generator |', '|---|---|---|']
    lines += [f'| {w} | {s:.2f} | {g} |' for w, (s, g) in sorted(totals.slowest.items())]
    path.write_text('\n'.join(lines) + '\n')


def save_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    tmp.replace(path)
