#!/usr/bin/env python3
"""tools/fuzz_numbers.py [--seed S] [--count K] [--circuits] [--show M]: a differential fuzzer of number semantics.
Random scalar bodies over every numeric operation, at the values where conventions and integrality matter (negative
and zero operands, negative and fractional exponents, and phases), with Indices alone under the integer operations, the
comparisons and a table's index (the promotion rule). Each program is a body or its diagonal, [i == j] times it, on
Range N or Qubits N, at N = 1..3, and three implementations are compared: the independent oracle
(tests/numbers_oracle.py), the front end's denotation, and with --circuits the compiled circuits (compiler.simulate,
alpha times the block). A program the front end rejects is counted, with its error's code. Prints the counts, and the
shortest programs of each kind of difference.

    .venv/bin/python tools/fuzz_numbers.py --seed 1 --count 2000
"""
from __future__ import annotations

import argparse
import collections
import random
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tests'))
import marble_quantum as marble  # noqa: E402
import numbers_oracle as O  # noqa: E402
from numbers_circuits import circuit  # noqa: E402
from marble_quantum.diagnostics import MarbleError  # noqa: E402

SIZES = (1, 2, 3)
TABLE = 'table w : Range 4 -> Value = (1, -2, 1/2, 3)'


class Programs:
    def __init__(self, seed: int):
        self.r = random.Random(seed)

    def leaf(self) -> str:
        return self.r.choice(['i', 'j', 'N', '0', '1', '2', '3', '(-1)', '(-2)', '0.5', '(1/2)', '(-3/2)', 'c'])

    def exponent(self, depth: int) -> str:
        return self.r.choice(['0', '1', '2', '(-1)', '(-2)', '(i - j)', '(1 - j)', '(j - i)', '(-i)', 'i', 'j',
                              '(i - 2)', '(1/2)', '0.5', '(-1/2)', '(N - 2)', '(N - 1 - i)', '(i / 2)', '(2 * i)',
                              '([i < 2] - 1)', '(i / 1 - 1)'] + ([self.expr(depth + 1)] if depth < 2 else []))

    def modulus(self, depth: int) -> str:
        return self.r.choice(['1', '2', '3', '4', 'N', '(2 ^ N)', '0'] + ([self.expr(depth + 1)] if depth < 2 else []))

    def index(self, depth: int) -> str:
        """An Index: what the integer operations, the comparisons and a table's index take (the promotion rule)."""
        if depth >= 3 or self.r.random() < 0.35:
            return self.r.choice(['i', 'j', 'N', '0', '1', '2', '3', '(-1)', '(-2)'])
        a = lambda: self.index(depth + 1)  # noqa: E731
        k = self.r.randrange(10)
        if k == 7:
            return f'(sum k{depth} : Range 2. {self.index(depth + 1)} + k{depth} * {a()})'
        if k == 8:
            return self.r.choice([f'(prod k{depth} : Range 2. {a()} + k{depth})',
                                  f'(sum k{depth} : {{k{depth} : Range 3 | k{depth} < {a()}}}. {a()})',
                                  f'(sum k{depth} : Range N. [k{depth} == {a()}] * 2 ^ k{depth})',
                                  f'(({a()}, {a()}).{self.r.choice("12")})'])
        if k == 9:
            return f'[({a()}, {a()}) == ({a()}, {a()})]'
        if k <= 1:
            return f'({a()} {self.r.choice("+-*")} {a()})'
        if k == 2:
            return f'({a()} {self.r.choice(["div", "mod"])} {a()})'
        if k == 3:
            return f'({a()} {self.r.choice(["xor", "&"])} {a()})'
        if k == 4:
            return f'({a()} {self.r.choice([">>", "<<"])} {self.r.choice(["0", "1", "2", "(-1)", "(j - 1)", a()])})'
        if k == 5:
            return self.r.choice([f'parity({a()})', f'({a()} + [{a()} < {a()}])', f'(if {a()} < {a()} then {a()} else {a()})'])
        return f'({self.r.choice(["2", "3", "i", "(j + 1)", "(1 + [i >= 0])"])} ^ {self.r.choice(["0", "2", "i", "j", "N", "(N - 1)", "(N - 1 - i)", "(N - 1 - j)", "(i - 1)", "(j - i)",
                                                                            "[i > 0]", "([i > 0] - 1)", "(([i > 0] mod 2) - 1)",
                                                                            "(if i > 0 then 0 else (-1))", a()])})'

    def expr(self, depth: int = 0) -> str:
        if depth >= 3 or self.r.random() < 0.25:
            return self.leaf()
        a = lambda: self.expr(depth + 1)  # noqa: E731
        k = self.r.randrange(20)
        if k <= 3:
            return f'({a()} {self.r.choice("+-*")} {a()})'
        if k == 4:
            return f'({a()} / {a()})'
        if k in (5, 6):
            return f'({a()} ^ {self.exponent(depth)})'
        if k in (7, 8, 9, 10):  # an integer, promoted
            return self.index(depth)
        if k == 11:
            return f'[{self.index(depth + 1)} {self.r.choice(["==", "!=", "<", "<=", ">", ">="])} {self.index(depth + 1)}]'
        if k == 12:
            return f'sqrt({a()})'
        if k == 13:
            return f'(if {self.index(depth + 1)} < {self.index(depth + 1)} then {a()} else {a()})'
        if k == 14:
            return f'w[{self.index(depth + 1)}]'
        if k == 15:
            return f'-{a()}'
        if k == 16:  # a phase of numbers and of integers: the phase classes read its integer form
            return f'phase({a()}, {self.modulus(depth)})'
        if k == 17:
            return self.r.choice([f'exp(pi * im * {a()})', f'exp({a()})', f'log({a()})'])
        if k == 18:
            return f'{self.r.choice(["2", "(1/2)", "3", "(-2)"])} ^ {self.exponent(depth)}'
        return f'(sum k : Range 3. {re.sub(r"\bi\b", "k", self.expr(depth + 1))})'

    def program(self) -> str:
        """A dense body, or a diagonal one (the diagonal classes read its weight), on Range N or Qubits N."""
        body = self.expr()
        weight = body if self.r.random() < 0.5 else f'[i == j] * ({body})'
        shape = self.r.choice(['Range N', 'Qubits N'])
        return f'param N >= 1\nconst c\n{TABLE}\n[| {weight} | i, j : {shape} |]\n'


def front_end(text: str, size: int, consts: dict):
    prog = marble.check_source(text)
    return np.asarray(marble.evaluate_with_doubles(prog, {'N': size}, consts).matrix, dtype=complex)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--count', type=int, default=500)
    parser.add_argument('--circuits', action='store_true')
    parser.add_argument('--show', type=int, default=3)
    args = parser.parse_args()
    gen = Programs(args.seed)
    consts = {'c': Fraction(-3, 2)}
    counts = collections.Counter()
    examples = collections.defaultdict(list)
    for _ in range(args.count):
        text = gen.program()
        try:
            marble.check_source(text)
        except MarbleError as err:
            kind = f'rejected: {err.code}'
            counts[kind] += 1
            examples[kind].append(text)
            continue
        for n in SIZES:
            try:
                want = O.matrix(text, {'N': n}, consts)
            except (ValueError, OverflowError, ZeroDivisionError) as err:
                counts[f'oracle: {type(err).__name__}'] += 1
                break
            try:
                got = front_end(text, n, consts)
            except MarbleError as err:
                kind = f'front end: {err.code}'
                counts[kind] += 1
                examples[kind].append(text)
                break
            except Exception as err:  # noqa: BLE001 - a crash is a finding, counted with the program that shows it
                kind = f'front end crashed: {type(err).__name__}'
                counts[kind] += 1
                examples[kind].append(f'{text.strip().splitlines()[-1]}  at N = {n}: {err}')
                break
            body = text.strip().splitlines()[-1]
            if not (got.shape == want.shape and np.allclose(got, want, atol=1e-9, rtol=1e-9)):
                counts['front end differs'] += 1
                examples['front end differs'].append(f'{body}  at N = {n}: got {np.round(got, 4).tolist()} '
                                                     f'oracle {np.round(want, 4).tolist()}')
                break
            if args.circuits:
                compiled, why, alpha = circuit(text, {'N': n}, consts, with_alpha=True)
                if why is not None:
                    kind = 'circuits: ' + why.split(':')[0]
                    counts[kind] += 1
                    examples[kind].append(f'{body}  at N = {n}: {why}')
                    break
                # the simulation reads alpha times amplitudes in doubles, so an entry is compared within 1e-6 of the
                # largest entry's size (an entry 2 beside 4e21 is below a double's resolution of the block); a block
                # whose alpha pushes that past the doubles' resolution (alpha * 1e-12, as for a symbolic bound of both
                # branches of a const's condition) cannot be compared and is counted apart
                size = 1e-6 * max(1.0, float(np.abs(want).max()))
                if alpha is not None and alpha * 1e-12 > size:
                    counts['circuits: alpha past the simulation'] += 1
                    break
                if not np.allclose(compiled, want, atol=size, rtol=1e-6):
                    counts['circuits differ'] += 1
                    examples['circuits differ'].append(f'{body}  at N = {n}: got {np.round(compiled, 4).tolist()} '
                                                       f'oracle {np.round(want, 4).tolist()}')
                    break
        else:
            counts['agree'] += 1
    for kind, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f'{n:6d}  {kind}')
        for text in sorted(examples.get(kind, []), key=len)[:args.show]:
            print('          ' + text.strip().splitlines()[-1][:300].replace('\n', ' '))
    return 1 if any(k != 'agree' for k in counts) else 0


if __name__ == '__main__':
    sys.exit(main())
