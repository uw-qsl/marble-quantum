"""Findings (task section 4): their signatures, and the files kept for each.

A signature is the oracle, the exception type, the innermost frame in marble_quantum/ (file and function), and the
message's head with numbers and names removed. Every occurrence is counted; the first program and the smallest are kept,
and the smallest is minimized (shrink.py). Full files are kept for at most MAX_KEPT signatures, in
runs/NAME/findings/<signature hash>/: repro.mb, original.mb, finding.json and repro.sh; the rest are only counted.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
MAX_KEPT = 200


def strip(message: str) -> str:
    """A message without its numbers and names: identifiers starting with $, quoted text and numerals go, and
    whitespace is folded."""
    m = message.split('\n')[0]
    m = re.sub(r'`[^`]*`', '`_`', m)
    m = re.sub(r"'[^']*'", "'_'", m)
    m = re.sub(r'\$[A-Za-z_][\w.]*', '$_', m)
    m = re.sub(r'\d+(\.\d+)?', '#', m)
    return ' '.join(m.split())[:160]


def innermost_frame(tb) -> str:
    """The innermost frame in marble_quantum/, as 'types/check.py:check', or '' when there is none."""
    for f in reversed(traceback.extract_tb(tb)):
        p = Path(f.filename)
        if 'marble_quantum' in p.parts and 'tools' not in p.parts:
            rel = p.parts[p.parts.index('marble_quantum') + 1:]
            return '/'.join(rel) + ':' + f.name
    return ''


def unplaced(text: str) -> str:
    """text with the repository's paths relative to it and the home directory as ~: a finding names no machine."""
    return text.replace(str(ROOT.parent) + os.sep, '').replace(str(Path.home()), '~')


def describe(exc: BaseException) -> dict:
    """oracle, type, frame, head and message of an exception raised by a run (oracles.Finding, or a crash)."""
    from fuzzing.oracles import Finding
    tb = exc.__traceback__
    frame = innermost_frame(tb)
    if isinstance(exc, Finding):
        return {'oracle': exc.oracle, 'type': 'Finding', 'frame': '', 'head': exc.head, 'message': str(exc)[:4000],
                'traceback': ''}
    if isinstance(exc, MemoryError):
        oracle, head = 'memory', 'MemoryError'
    else:
        oracle, head = 'crash', str(exc).split('\n')[0]
    return {'oracle': oracle, 'type': type(exc).__name__, 'frame': frame, 'head': head, 'message': str(exc)[:4000],
            'traceback': unplaced(''.join(traceback.format_exception(exc))[-8000:])}


def signature(d: dict) -> str:
    return ' | '.join((d['oracle'], d['type'], d['frame'], strip(d['head'])))


def sig_hash(sig: str) -> str:
    return hashlib.sha1(sig.encode()).hexdigest()[:12]


def git_commit() -> str:
    try:
        out = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True,
                             timeout=10)
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return out.stdout.strip() + ('+dirty' if dirty else '')
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


REPRO_SH = '''#!/bin/sh
# Replays this finding from its saved files: the oracle {oracle} on repro.mb, with the choices of finding.json.
# Run from anywhere; exit status 1 while the finding still fails, 0 once it passes.
cd "$(dirname "$0")" || exit 2
FRONTEND="${{FRONTEND:-{frontend}}}"
MARBLE_FAULT="{fault}" exec "${{PYTHON:-python3}}" "$FRONTEND/tools/fuzz.py" --replay "$(pwd)"
'''


class Store:
    """The findings of a run, by signature hash: counts, and the files of the first MAX_KEPT signatures."""

    def __init__(self, out: Path, meta: dict, baseline: set = frozenset()):
        self.dir = out / 'findings'
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = meta                       # seed, git commit, Python version, MARBLE_FAULT
        self.index = out / 'signatures.jsonl'  # one line per new signature, appended at once
        self.known: dict = {}                  # hash -> {'signature', 'count', 'kept', 'oracle', 'first_seen'}
        self.baseline = set(baseline)          # signatures of another run (with no fault): counted apart, not reported
        self.baseline_hits: dict = {}
        if self.index.exists():
            for line in self.index.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.known[r['hash']] = r
        for h, r in self.known.items():
            f = self.dir / h / 'finding.json'
            if f.exists():
                r['count'] = json.loads(f.read_text()).get('count', r.get('count', 1))

    def add(self, d: dict, src: str, origin: dict, elapsed: float) -> tuple[str, bool]:
        """Record an occurrence. Returns (hash, new): a new signature's files are written at once."""
        sig = signature(d)
        h = sig_hash(sig)
        if h in self.baseline:
            self.baseline_hits[h] = self.baseline_hits.get(h, 0) + 1
            return h, False
        r = self.known.get(h)
        if r is not None:
            r['count'] += 1
            if r['kept'] and len(src) < r.get('smallest', 1 << 60):
                self.write_smaller(h, src, origin, d)
            return h, False
        kept = sum(1 for x in self.known.values() if x['kept']) < MAX_KEPT
        r = {'hash': h, 'signature': sig, 'oracle': d['oracle'], 'count': 1, 'kept': kept, 'first_seen': elapsed,
             'smallest': len(src)}
        self.known[h] = r
        with self.index.open('a') as f:
            f.write(json.dumps(r) + '\n')
        if kept:
            self.write(h, d, src, origin, elapsed)
        return h, True

    def write(self, h: str, d: dict, src: str, origin: dict, elapsed: float) -> None:
        fd = self.dir / h
        fd.mkdir(exist_ok=True)
        (fd / 'original.mb').write_text(src)
        (fd / 'repro.mb').write_text(src)
        record = {**d, 'signature': signature(d), 'hash': h, **origin, **self.meta, 'first_seen_seconds': elapsed,
                  'first_seen': time.strftime('%Y-%m-%d %H:%M:%S'), 'count': 1, 'minimized': False}
        (fd / 'finding.json').write_text(json.dumps(record, indent=1, sort_keys=True))
        sh = fd / 'repro.sh'
        # the front end relative to the finding (the script runs from its own directory), so no machine path is kept
        frontend = os.path.relpath(ROOT, fd.resolve())
        sh.write_text(REPRO_SH.format(oracle=d['oracle'], frontend=frontend, fault=self.meta.get('MARBLE_FAULT', '')))
        sh.chmod(0o755)

    def write_smaller(self, h: str, src: str, origin: dict, d: dict) -> None:
        """A smaller occurrence replaces repro.mb (and its choices) unless minimization already made it smaller."""
        fd = self.dir / h
        repro = fd / 'repro.mb'
        if repro.exists() and len(repro.read_text()) <= len(src):
            return
        rec = json.loads((fd / 'finding.json').read_text())
        rec.update({'choices': origin['choices'], 'program_id': origin.get('program_id'), 'message': d['message']})
        repro.write_text(src)
        (fd / 'finding.json').write_text(json.dumps(rec, indent=1, sort_keys=True))
        self.known[h]['smallest'] = len(src)

    def flush_counts(self) -> None:
        """Write each kept finding's count into its finding.json (at checkpoints and at the end)."""
        for h, r in self.known.items():
            f = self.dir / h / 'finding.json'
            if r['kept'] and f.exists():
                rec = json.loads(f.read_text())
                if rec.get('count') != r['count']:
                    rec['count'] = r['count']
                    f.write_text(json.dumps(rec, indent=1, sort_keys=True))


def run_meta(seed) -> dict:
    return {'seed': seed, 'git_commit': git_commit(), 'python': sys.version.split()[0],
            'MARBLE_FAULT': os.environ.get('MARBLE_FAULT', '')}
