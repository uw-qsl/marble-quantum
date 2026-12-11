"""Program k of worker w in a run with seed S, from (S, w, k) alone: the generator, the program and the oracles'
random choices all come from one random.Random seeded by the text 'S/w/k' (string seeds do not depend on
PYTHONHASHSEED). So any program can be made again without the run."""
from __future__ import annotations

import random
from pathlib import Path

from fuzzing.families import FAMILIES
from fuzzing.oracles import Choices
from fuzzing.programs import Mutator, RandomPrograms

WEIGHTS = {'mutate': 4, 'generate': 3, 'static': 3, 'lattice': 2, 'multilink': 2, 'tables': 2, 'labels': 2,
           'shears': 2, 'params': 1, 'axes': 1, 'powers': 1}
NAMES = tuple(WEIGHTS)


class Programs:
    def __init__(self, names, determinism_rate: float, seeds: Path):
        unknown = set(names) - set(WEIGHTS)
        if unknown:
            raise ValueError(f'unknown generators: {", ".join(sorted(unknown))}; the generators are {", ".join(NAMES)}')
        self.names = tuple(n for n in NAMES if n in names)
        self.weights = [WEIGHTS[n] for n in self.names]
        self.makers = {**FAMILIES, 'generate': RandomPrograms()}
        if 'mutate' in self.names:
            self.makers['mutate'] = Mutator(seeds)
        self.determinism_rate = determinism_rate

    def make(self, seed, worker: int, k: int) -> tuple[str, str, Choices]:
        """(generator, source, choices) of program k of worker w."""
        rng = random.Random(f'{seed}/{worker}/{k}')
        name = rng.choices(self.names, self.weights)[0]
        src = self.makers[name](rng)
        return name, src, Choices.draw(rng, self.determinism_rate)
