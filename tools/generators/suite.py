"""The suite's jobs: every generator at fixed counts and seeds, so that runs are comparable from one build to the next,
through the dev build (the order and the fork check run in it) and the release build (soundness: the normal form's
denotation and verify-normal), and then through the release build under each of the eight random orders of the
strategy, which must reach a normal form equivalent to the strategy's (a mismatch is an internal error of the build).
"""
from __future__ import annotations

from dataclasses import dataclass

PAIR = 'dev,release'
SEEDS = range(1, 9)  # the eight random orders


@dataclass(frozen=True)
class Job:
    name: str
    module: str
    args: tuple[str, ...]


def _jobs(builds: str, sound: bool, tag: str) -> list[Job]:
    flags = ('--builds', builds) + (('--sound',) if sound else ())
    out = []
    for kind, count in (('flat', 600), ('fam', 800), ('tuple', 600), ('nest', 300), ('asym', 300)):
        out.append(Job(f'enumerated {kind} {tag}', 'enumerated', ('--kind', kind, '--count', str(count), *flags)))
    for module, seed, count in (('mixed_shapes', 1, 1500), ('wide_bodies', 31, 1600), ('families', 3, 400),
                                ('copies', 2, 500)):
        out.append(Job(f'{module} {seed} {tag}', module, ('--seed', str(seed), '--count', str(count), *flags)))
    return out


def jobs() -> list[Job]:
    out = _jobs(PAIR, True, 'dev,release')
    for seed in (1, 2, 3):
        out.append(Job(f'powers {seed} dev,release', 'powers',
                       ('--seed', str(seed), '--count', '600', '--builds', PAIR, '--sound')))
    for seed in (2, 3, 4):
        out.append(Job(f'value_sorts {seed} release', 'value_sorts',
                       ('--seed', str(seed), '--count', '400', '--builds', 'release')))
    for seed in (1, 2, 3):  # compiled and simulated by the editable install's compiler, not normalized
        out.append(Job(f'anchored {seed}', 'anchored', ('--seed', str(seed), '--count', '300')))
    for seed in (1, 2, 3):  # circuits must keep no more qubits than their lemmas count
        out.append(Job(f'compositions {seed}', 'compositions', ('--seed', str(seed), '--count', '300')))
    for seed in SEEDS:
        out += _jobs(f'release:seed={seed}', False, f'release:seed={seed}')
    return out
