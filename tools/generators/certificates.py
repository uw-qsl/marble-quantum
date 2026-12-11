"""Random matrix programs for the σ₁ certificate: stencils with integer coefficients on
Range N and on Qubits n (banded and periodic), diagonals with affine weights, rank-one pieces and bounds on an index,
combined by sums, differences, scalars, products, ⊗ with a small identity or a stencil, and adjoints. The programs
have one parameter (N or n); `tools/fuzz_certificate.py` compiles each at small sizes and checks lo ≤ σ₁ ≤ hi and
lo ≤ α against the dense σ₁ (the oracle, in the checker only).

    python -m generators.certificates --seed 1 --count 200   (from tools/; prints the sources)
"""
from __future__ import annotations

import random
import sys
from collections.abc import Iterator

COEFFICIENTS = ('1', '-1', '2', '-2', '3', '1/2', '-3/2', '5')   # a stencil's coefficients
SHIFTS = (-3, -2, -1, 0, 1, 2, 3)                                # its offsets
WEIGHTS = ('(i + 1)', '(S - i)', '(i + 1) * (S - i)', '1', '(2 * i - S)')   # S: the size of the index


class Programs:
    """The sources, in an order that depends on the seed alone."""

    def __init__(self, seed: int):
        self.rng = random.Random(f'certificates/{seed}')

    def stencil(self, qubits: bool) -> str:
        offsets = self.rng.sample(SHIFTS, self.rng.randint(1, 4))
        terms = []
        for d in offsets:
            c = self.rng.choice(COEFFICIENTS)
            at = f'(i + {d}) mod 2^n' if qubits else f'i + {d}'
            if qubits or self.rng.random() < 0.2:  # a wrap on a range too: a circulant of any size
                at = f'(i + {d}) mod {"2^n" if qubits else "N"}'
            terms.append(f'({c}) * [j == {at}]')
        return ' + '.join(terms)

    def weight(self, qubits: bool, column: bool = False) -> str:
        w = self.rng.choice(WEIGHTS).replace('S', '2^n' if qubits else 'N')
        return w.replace('i', 'j') if column else w

    def entry(self, qubits: bool) -> str:
        r = self.rng.random()
        extent = 'Qubits n' if qubits else 'Range N'
        size = '2^n' if qubits else 'N'
        if r < 0.55:
            body = self.stencil(qubits)
        elif r < 0.7:
            body = f'[i == j] * {self.weight(qubits)}'
        elif r < 0.8:
            body = f'{self.weight(qubits)} * {self.weight(qubits, True)}'
        elif r < 0.9:
            body = f'[i == j] * [j < {size} - {self.rng.randint(1, 2)}]'
        else:
            body = f'{self.stencil(qubits)} - ({self.rng.choice(COEFFICIENTS)}) * [i == j]'
        return f'[| {body} | i, j : {extent} |]'

    def expression(self, qubits: bool, depth: int) -> str:
        """A matrix on the one index type (every operand the same square type)."""
        if depth == 0 or self.rng.random() < 0.35:
            return self.entry(qubits)
        r = self.rng.random()
        a = self.expression(qubits, depth - 1)
        if r < 0.3:
            return f'({a} + {self.expression(qubits, depth - 1)})'
        if r < 0.5:
            return f'({a} - {self.expression(qubits, depth - 1)})'
        if r < 0.7:
            return f'(({self.rng.choice(COEFFICIENTS)}) * {a})'
        if r < 0.9:
            return f'({a} @ {self.expression(qubits, depth - 1)})'
        return f"({a})'"

    def program(self) -> str:
        qubits = self.rng.random() < 0.4
        head = 'param n >= 1' if qubits else 'param N >= 1'
        body = self.expression(qubits, self.rng.randint(0, 2))
        if self.rng.random() < 0.25:  # a ⊗ with a small identity, or with a second matrix of the same type
            other = self.rng.choice([self.expression(qubits, 0),
                                     '[| [i == j] | i, j : ' + ('Qubits 1' if qubits else 'Range 2') + ' |]'])
            body = f'({body}) kron ({other})' if self.rng.random() < 0.5 else f'({other}) kron ({body})'
        return f'{head}\n{body}\n'


def add_arguments(parser) -> None:
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)


def programs(args) -> Iterator[str]:
    generator = Programs(args.seed)
    return (generator.program() for _ in range(args.count))


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args(argv)
    for source in programs(args):
        print(source)
    return 0


if __name__ == '__main__':
    sys.exit(main())
