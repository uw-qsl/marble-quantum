"""The fuzzing supervisor (task section 4): N worker processes, their time and memory limits, the findings, the
statistics, checkpoints, and resuming.

Files of a run, in runs/NAME/:
    run.json            the configuration, read again by --resume
    progress.jsonl      every 2 s: the elapsed time and each worker's next program
    workers/w<k>.done   each worker's journal: the k of every program it finished
    checkpoint.json     every 5 minutes: the totals
    stats.jsonl         every 60 s: one line of statistics
    signatures.jsonl    one line per new signature, written at once
    findings/<hash>/    repro.mb, original.mb, finding.json, repro.sh (at most 200 signatures)
    workers/w<k>.log    each worker's stderr
    summary.md          at the end

A worker that does not answer within its timeout plus a grace period is killed, its program is recorded as a timeout,
and a new worker continues with the next program. So is one whose resident size passes the memory cap (a `memory`
finding), and one that dies. Resuming starts each worker after the last program that progress.jsonl or its journal
records, so no finished program runs twice, and every known signature is only counted.
"""
from __future__ import annotations

import json
import os
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from fuzzing.findings import Store, run_meta
from fuzzing.source import Programs
from fuzzing.stats import Totals, own_peak_mb, save_json, summary

TOOLS = Path(__file__).resolve().parent.parent
FRONTEND = TOOLS.parent
GRACE, PROGRESS, STATS, CHECKPOINT, RSS = 15.0, 2.0, 60.0, 300.0, 5.0


def baseline_of(path) -> set:
    """The signature hashes of another run's signatures.jsonl, which this run counts apart and does not report."""
    if not path:
        return set()
    return {json.loads(x)['hash'] for x in Path(path).read_text().splitlines() if x.strip()}


class Worker:
    def __init__(self, index: int, next_k: int):
        self.index, self.next_k = index, next_k
        self.proc = None
        self.buf = b''
        self.current = None                 # (k, generator, started) while a program runs
        self.killed = False


class Supervisor:
    def __init__(self, out: Path, config: dict, resume: bool = False):
        self.out, self.config = out, config
        out.mkdir(parents=True, exist_ok=True)
        (out / 'workers').mkdir(exist_ok=True)
        next_k, elapsed, saved = [0] * config['workers'], 0.0, None
        if resume:
            lines = [json.loads(x) for x in (out / 'progress.jsonl').read_text().splitlines() if x.strip()]
            if lines:
                next_k, elapsed = lines[-1]['next_k'], lines[-1]['elapsed']
            for w in range(len(next_k)):                     # what the workers finished after the last line
                j = out / 'workers' / f'w{w}.done'
                if j.exists():
                    done = [int(x) for x in j.read_text().split()]
                    if done:
                        next_k[w] = max(next_k[w], max(done) + 1)
            cp = out / 'checkpoint.json'
            saved = json.loads(cp.read_text())['totals'] if cp.exists() else None
        else:
            save_json(out / 'run.json', config)
        self.offset = elapsed
        self.totals = Totals(saved)
        self.store = Store(out, {**run_meta(config['seed']), 'slow_seconds': config.get('slow_seconds', 1.0),
                                 'time_limit': config['timeout']},
                           baseline_of(config.get('baseline')))
        self.programs = Programs(config['generators'], config['determinism'], Path(config['seeds']))
        self.workers = [Worker(w, k) for w, k in enumerate(next_k)]
        self.det_jobs: list = []
        self.shrink_queue: list = []
        self.shrinker = None
        self.stop = None
        self.verdicts: dict = {}           # fault runs: signature hash -> caused by the fault
        self.reverified = 0
        self.start_mb = own_peak_mb()

    # ------------------------------------------------------------ workers

    def spawn(self, w: Worker) -> None:
        env = {**os.environ, 'PYTHONHASHSEED': str(1000 + w.index + 97 * self.totals.restarts),
               'PYTHONPATH': os.pathsep.join([str(TOOLS), str(FRONTEND)])}
        log = open(self.out / 'workers' / f'w{w.index}.log', 'ab')
        c = self.config
        w.proc = subprocess.Popen(
            [sys.executable, '-m', 'fuzzing.worker', '--seed', str(c['seed']), '--worker', str(w.index), '--start',
             str(w.next_k), '--timeout', str(c['timeout']), '--memory', str(c['memory']), '--generators',
             ','.join(c['generators']), '--determinism', str(c['determinism']), '--journal',
             str(self.out / 'workers' / f'w{w.index}.done'), '--slow-seconds', str(c.get('slow_seconds', 1.0)),
             '--seeds', c['seeds']],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env, cwd=FRONTEND, start_new_session=True)
        log.close()
        os.set_blocking(w.proc.stdout.fileno(), False)
        w.buf, w.current, w.killed = b'', None, False

    def restart(self, w: Worker, why: str) -> None:
        """Record the worker's program as lost (`why`, a finding unless the run is stopping) and start a new one."""
        if w.proc.poll() is None:
            w.killed = True
            w.proc.kill()
            w.proc.wait()
        if w.current is not None:
            k, gen, started = w.current
            gen2, src, choices = self.programs.make(self.config['seed'], w.index, k)
            self.totals.lost(gen, why)
            heads = {'timeout': f'no answer within the time limit plus {GRACE:.0f} s; the worker was killed',
                     'memory': f'over the memory cap of {self.config["memory"]} MB; the worker was killed',
                     'crash': 'the worker died'}
            d = {'oracle': why, 'type': why.capitalize(), 'frame': '', 'head': heads[why],
                 'message': f'{heads[why]} (exit status {w.proc.returncode})', 'traceback': ''}
            self.finding(d, src, w.index, k, gen, choices.to_json(), {})
            w.next_k = k + 1
        self.totals.restarts += 1
        self.spawn(w)

    def watch_memory(self) -> None:
        live = [w for w in self.workers if w.proc.poll() is None]
        if not live:
            return
        try:
            ps = subprocess.run(['ps', '-o', 'pid=,rss=', '-p', ','.join(str(w.proc.pid) for w in live)],
                                capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            return
        rss = {int(a): int(b) // 1024 for a, b in (x.split() for x in ps.splitlines() if x.strip())}
        for w in live:
            mb = rss.get(w.proc.pid, 0)
            self.totals.workers_peak_mb = max(self.totals.workers_peak_mb, mb)
            if mb > self.config['memory']:
                self.restart(w, 'memory')

    # ------------------------------------------------------------ messages

    def finding(self, d, src, worker, k, gen, choices, values) -> None:
        origin = {'program_id': {'seed': self.config['seed'], 'worker': worker, 'k': k}, 'generator': gen,
                  'choices': choices, 'values': values}
        h, new = self.store.add(d, src, origin, self.elapsed())
        verifying = self.config.get('verify_fault') and os.environ.get('MARBLE_FAULT') and self.stop is None
        if not new and verifying and self.verdicts.get(h) is False and self.reverified < 40 and \
                d['oracle'] != 'slow':
            # a signature first seen without the fault: this occurrence may be the fault's (not for slow, whose
            # occurrences near its threshold differ by load)
            self.reverified += 1
            if self.occurrence_caused_by_fault(d, src, origin):
                d = {**d, 'head': d['head'] + ' [without the fault, this program gets past it]'}
                h, new = self.store.add(d, src, origin, self.elapsed())
        if new:
            note = ''
            if verifying:
                caused = self.caused_by_fault(h)
                self.verdicts[h] = caused
                note = ' (caused by the fault)' if caused else ' (also without the fault)'
            print(f'[{self.elapsed():7.0f} s] new finding {h}: {d["oracle"]}: {d["head"][:120]}{note}', flush=True)
            if self.store.known[h]['kept'] and d['oracle'] not in ('timeout', 'memory', 'crash', 'determinism', 'slow'):
                self.shrink_queue.append(h)
            if self.config.get('stop_on_finding') and note != ' (also without the fault)':
                self.stop = 'stopped at the first finding'

    def verdict(self, fd: Path, fault: bool) -> dict:
        """replay.verdict on fd, in a process with MARBLE_FAULT as in this run (`fault`) or unset."""
        env = {k: v for k, v in os.environ.items() if fault or k != 'MARBLE_FAULT'}
        env['PYTHONPATH'] = os.pathsep.join([str(TOOLS), str(FRONTEND)])
        try:
            res = subprocess.run([sys.executable, str(TOOLS / 'fuzz.py'), '--verdict', str(fd)], env=env, cwd=FRONTEND,
                                 capture_output=True, text=True, timeout=300)
            return json.loads(res.stdout.splitlines()[-1])
        except (subprocess.TimeoutExpired, IndexError, ValueError):
            return {'again': True, 'past': False}          # no answer within 300 s

    def gets_past_without_fault(self, fd: Path) -> bool:
        return fd.exists() and self.verdict(fd, fault=False)['past']

    def occurrence_caused_by_fault(self, d: dict, src: str, origin: dict) -> bool:
        """Replay one occurrence of a known signature, from a scratch directory, with MARBLE_FAULT unset: whether it
        gets past the finding's stage."""
        from fuzzing.findings import signature
        fd = self.out / 'workers' / 'occurrence'
        shutil.rmtree(fd, ignore_errors=True)
        fd.mkdir(parents=True)
        (fd / 'repro.mb').write_text(src)
        (fd / 'finding.json').write_text(json.dumps({**d, **origin, 'signature': signature(d)}))
        return self.gets_past_without_fault(fd)

    def caused_by_fault(self, h: str) -> bool:
        """For a fault run (--verify-fault): replay a new finding with MARBLE_FAULT unset. It is the fault's when the
        program then gets past the stage where the finding was raised (replay.verdict). A finding of time or memory
        (slow, timeout, memory) must also fail again, at its stage, with the fault on, in a replay of its own: a busy
        machine alone can make a program slow. Recorded in verified.jsonl."""
        fd = self.store.dir / h
        caused = self.gets_past_without_fault(fd)
        if caused and self.store.known[h]['oracle'] in ('slow', 'timeout', 'memory'):
            caused = self.verdict(fd, fault=True)['again']
        with (self.out / 'verified.jsonl').open('a') as f:
            f.write(json.dumps({'hash': h, 'caused_by_fault': caused, 'first_seen': self.store.known[h]['first_seen'],
                                'oracle': self.store.known[h]['oracle'],
                                'signature': self.store.known[h]['signature']}) + '\n')
        return caused

    def handle(self, w: Worker, msg: dict) -> None:
        t = msg['t']
        if t == 'start':
            w.current = (msg['k'], msg['gen'], time.time())
        elif t == 'done':
            w.current, w.next_k = None, msg['k'] + 1
            self.totals.done(msg)
            if msg.get('finding'):
                self.finding(msg['finding'], msg['src'], w.index, msg['k'], msg['gen'], msg['choices'],
                             msg.get('values', {}))
            if msg.get('det') and len(self.workers) > 1:
                self.det_jobs.append({**msg['det'], 'origin': [w.index, msg['k'], msg['gen']],
                                      'timeout': self.config['timeout']})
        elif t == 'det_done':
            self.totals.reached['determinism'] += 1
            if msg.get('finding'):
                ow, k, gen = msg['origin']
                src = self.programs.make(self.config['seed'], ow, k)[1]
                self.finding(msg['finding'], src, ow, k, gen, {'determinism': True}, {})

    def read(self, w: Worker) -> None:
        try:
            data = os.read(w.proc.stdout.fileno(), 1 << 20)
        except BlockingIOError:
            return
        if not data:
            return
        w.buf += data
        *lines, w.buf = w.buf.split(b'\n')
        for line in lines:
            if line.strip():
                self.handle(w, json.loads(line))

    def dispatch(self) -> None:
        """Each determinism job goes to a worker other than the one that ran the program."""
        while self.det_jobs:
            job = self.det_jobs.pop(0)
            others = [w for w in self.workers if w.index != job['origin'][0] and w.proc.poll() is None]
            if not others:
                return
            target = others[job['origin'][1] % len(others)]
            try:
                target.proc.stdin.write((json.dumps(job) + '\n').encode())
                target.proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass

    # ------------------------------------------------------------ minimization

    def tend_shrinker(self) -> None:
        if self.shrinker is not None and self.shrinker.poll() is None:
            return
        self.shrinker = None
        if self.shrink_queue:
            h = self.shrink_queue.pop(0)
            env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(TOOLS), str(FRONTEND)])}
            log = open(self.out / 'workers' / 'shrink.log', 'ab')
            verify = ['--verify-fault'] if self.config.get('verify_fault') else []
            self.shrinker = subprocess.Popen(
                [sys.executable, str(TOOLS / 'fuzz.py'), '--shrink', str(self.store.dir / h), '--budget',
                 str(self.config['shrink_budget'])] + verify, stdout=log, stderr=log, env=env, cwd=FRONTEND,
                start_new_session=True)
            log.close()

    # ------------------------------------------------------------ the loop

    def elapsed(self) -> float:
        return self.offset + time.time() - self.t0

    def progress(self) -> None:
        nk = [w.next_k for w in self.workers]
        with (self.out / 'progress.jsonl').open('a') as f:
            f.write(json.dumps({'elapsed': round(self.elapsed(), 1), 'next_k': nk}) + '\n')

    def checkpoint(self) -> None:
        self.store.flush_counts()
        save_json(self.out / 'checkpoint.json', {'elapsed': self.elapsed(), 'totals': self.totals.saved(),
                                                'next_k': [w.next_k for w in self.workers]})

    def run(self) -> int:
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda s, f: setattr(self, 'stop', f'stopped by signal {s}'))
        self.t0 = time.time()
        for w in self.workers:
            self.spawn(w)
        last = {'progress': 0.0, 'stats': time.time(), 'checkpoint': time.time(), 'rss': 0.0}
        deadline = self.t0 + self.config['seconds'] - self.offset
        while self.stop is None and time.time() < deadline:
            fds = {w.proc.stdout.fileno(): w for w in self.workers}
            try:
                ready = select.select(list(fds), [], [], 0.5)[0]
            except InterruptedError:
                ready = []
            for fd in ready:
                self.read(fds[fd])
            now = time.time()
            for w in self.workers:
                if w.proc.poll() is not None:
                    self.read(w)
                    self.restart(w, 'crash')
                elif w.current is not None and now - w.current[2] > self.config['timeout'] + GRACE:
                    self.restart(w, 'timeout')
            self.dispatch()
            self.tend_shrinker()
            if now - last['rss'] > RSS:
                last['rss'] = now
                self.watch_memory()
            if now - last['progress'] > PROGRESS:
                last['progress'] = now
                self.progress()
            if now - last['stats'] > STATS:
                with (self.out / 'stats.jsonl').open('a') as f:
                    f.write(json.dumps(self.totals.line(self.elapsed(), now - last['stats'], self.store)) + '\n')
                last['stats'] = now
            if now - last['checkpoint'] > CHECKPOINT:
                last['checkpoint'] = now
                self.checkpoint()
        return self.finish(self.stop or 'the time was up')

    def finish(self, why: str) -> int:
        for w in self.workers:
            if w.proc.poll() is None:
                w.proc.kill()
                w.proc.wait()
        if self.shrinker is not None and self.shrinker.poll() is None:
            self.shrinker.wait(timeout=self.config['shrink_budget'] + 30)
        self.progress()
        self.checkpoint()
        elapsed = self.elapsed()
        with (self.out / 'stats.jsonl').open('a') as f:
            f.write(json.dumps(self.totals.line(elapsed, max(1.0, time.time() - self.t0), self.store)) + '\n')
        summary(self.out / 'summary.md', self.config, self.totals, self.store, elapsed, self.start_mb, why)
        n = len(self.store.known)
        print(f'{why}: {self.totals.programs:,} programs in {elapsed:.0f} s, {n} signature{"s" if n != 1 else ""}; '
              f'see {self.out / "summary.md"}', flush=True)
        return 1 if self.store.known else 0
