#!/usr/bin/env python3
"""Writes compiler/test/normalize/overlaps.mlir, the lit test beside it: the forks and order failures that the program
generators produce, and their neighbours, each program as marble source below, each
normal form checked whole, the fork check on. The golden is the output of this checkout's marble-opt, so a change that
moves a normal form is a change to this file's output, read before it is accepted:

    .venv/bin/python compiler/test/normalize/write_overlaps.py            # build/dev's marble-opt, writes overlaps.mlir
    .venv/bin/python compiler/test/normalize/write_overlaps.py --opt PATH --out FILE

Add a case at the end of CASES (the numbers in the file's header follow the order). The test itself is lit's:
`marble-opt overlaps.mlir --split-input-file --marble-unfold '--marble-normalize=fork-check=true
enforce-termination-order=true' | FileCheck`: the termination order enforced, a miss an error in the builds with
assertions (by default only counted, the order being a development advisory).
"""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import marble_quantum as marble
from marble_quantum.syntax import core_mlir

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NORMALIZE = ['--split-input-file', '--marble-unfold',
             '--marble-normalize=fork-check=true enforce-termination-order=true']

CASES = [
    ('a body names a Σ index it does not read: written as it reads, 1, so sum narrowing takes the Σ (not sum sinking, '
     'whose order rose)', 'param N\nsum a : Range 2. [| (-1)^a * (-1)^a | i, j : Range N |]\n'),
    ('the same, a − a', 'param N\nsum a : Range 2. [| (a - a) * a | i : Range (N + 1), j : Range N |]\n'),
    ('the same under a ⊕, beside what it reads', 'param N\ndsum a : Range 2. [| (a - a + 1) * [i <= j] | i, j : Range N |]\n'),
    ('the index read by a closed factor of the column side alone: sum sinking, not the inner-sum product',
     'param N\nsum a : Range 2. [| [a <= i] * -(a * j) | i, j : Range N |]\n'),
    ('the index read by a column factor too: the inner-sum product',
     'param N\nsum a : Range 2. [| [a <= i] * [a <= j] | i, j : Range N |]\n'),
    ('a scale whose factor reads as one, -1·(-1)^1, made by floating: its operand',
     'param N\n[| -((-1)^(1 - i)) | i, j : Range N |]\n'),
    ('closed factors that read as one: no scale', 'param N\n[| (-1) * (-1) * [i <= j] | i, j : Range N |]\n'),
    ('a comprehension under the Σ sum lifting makes, forked at the Σ',
     'param N\n[| (sum k : Range N. [k < i] * (-1)^(N - j)) | i, j : Range N |]\n'),
    ('distribution waits for pinned-sum collapse in a factor',
     'param N\n[| (i - 2 + N * j) * (sum k : Range N. [k == j] * i) | i, j : Range N |]\n'),
    ('distribution waits for sum lifting in a factor',
     'param N\n[| (sum k : Range N. [k < j] * -(j - i)) * (2 + i + j) | i, j : Range N |]\n'),
    ('the Kronecker split waits for the exponential split', 'param N\n[| (-1)^(i.1 - j.1) | i, j : Range 2 * Range N |]\n'),
    ('scale extraction waits for the exponential split',
     'param N\n[| (-1)^(i.1 - j.1) * (i.1 + 2) | i, j : Range 2 * Range N |]\n'),
    ('the exponential split of a one-sided power: its parts are no index map\'s (the order)',
     'param N\n[| (-1)^(i.2 + i.1.1) * [i.1.2 == j.1.2] | i, j : (Range 2 * Range 2) * Range N |]\n'),
    ('a bracket that reads as one in a product: no factor 1 is left', 'param N\n[| i * [i < N] + j | i, j : Range N |]\n'),
    ('a body that reads as 0 once a pinned sum collapses: written so after the collapse, not left for sum sinking',
     'param N >= 1\nsum a : Range 2. [| sum t : Range N. [i <= a + 2] * (a + 4) * [t - j + N == (((i + j) mod N) + a * a) mod N] '
     '* [i == t] * [t == j] | i, j : Range N |]\n'),
    ('a body that reads as a diagonal once a pinned sum collapses',
     'param N >= 1\n[| sum t : Range N. [t - j + i == i] * [i == t] * (i + 1) | i, j : Range N |]\n'),
    ('sum narrowing takes no sum: Σa. (U + L) is 2·U + 2·L, no scale over a sum',
     'param N\nsum a : Range 2. ([| [i <= j] | i, j : Range N |] + [| [i < j] | i, j : Range N |])\n'),
    ('index-map extraction waits for the exponential split',
     'param N\n[| phase((i * i + 1) * j, N) * exp(i + j) | i, j : Range N |]\n'),
    ('the same with four factors',
     'param N\n[| phase((i * i + 1) * j, N) * exp(i + j) * exp(2 * i + j) * (-1)^(i + j + 1) | i, j : Range N |]\n'),
    ('a part in a bracket beside a sign that splits',
     'param N\n[| [i * i + 1 <= j] * (-1)^(i + j) | i, j : Range N |]\n'),
    ('a part that names an axis it does not read: no zero is left',
     'param N\n[| [i + (j - j) * 2 <= j] | i, j : Range N |]\n'),
    ('sum narrowing takes no scale of a sum either: Σa. 2·(U + L) floats the 2, 2·(3·U + 3·L)',
     'param N >= 1\nsum a : Range 3. (2 * ([| [i <= j] | i, j : Range N |] + [| [i < j] | i, j : Range N |]))\n'),
    ('the same through two scales', 'param N >= 1\nsum a : Range 3. (2 * (3 * ([| [i <= j] | i, j : Range N |] + '
     '[| [i < j] | i, j : Range N |])))\n'),
    ('the same under a ⊕, which narrowing takes whole',
     'param N >= 1\ndsum a : Range 2. (2 * ([| [i <= j] | i, j : Range N |] + [| [i < j] | i, j : Range N |]))\n'),
    ('interchange at a chain\'s first aligned pair: two pairs need not rejoin',
     'param N >= 1\ndef I2 = [| [i == j] | i, j : Range 2 |]\ndef IN = [| [i == j] | i, j : Range N |]\n'
     'def J2N = [| 1 | i, j : Range 2 * Range N |]\ndef JN = [| 1 | i, j : Range N |]\n'
     'def NOT = [| [not i == j] | i, j : Range 2 * Range 2 |]\ndef D = [| [i == j] * (i + 1) | i, j : Range 2 |]\n'
     'def E = [| (j + 1) * [i == j] | i, j : Range N |]\n(I2 kron J2N) @ (D kron I2 kron IN) @ (NOT kron (JN @ E))\n'),
    ('the same where only the second pair aligns',
     'param N >= 1\ndef I2 = [| [i == j] | i, j : Range 2 |]\ndef IN = [| [i == j] | i, j : Range N |]\n'
     'def JN = [| 1 | i, j : Range N |]\ndef J2N = [| 1 | i, j : Range 2 * Range N |]\n'
     'def D = [| [i == j] * (i + 1) | i, j : Range 2 |]\ndef E = [| (j + 1) * [i == j] | i, j : Range N |]\n'
     'J2N @ (D kron IN) @ (I2 kron (JN @ E))\n'),
    ('scale extraction waits for no Σ that cannot come down to it: the other operand reads a',
     'param N >= 1\nsum a : Range 2. ([| [a == i] | i, j : Range 2 |] @ [| (a + 1) * [i == j] | i, j : Range 2 |])\n'),
    ('the same where it can: narrowing brings the Σ to the pin, which collapses',
     'param N >= 1\nsum a : Range 2. ([| [a == i] | i, j : Range 2 |] @ [| (j + 1) * [i == j] | i, j : Range 2 |])\n'),
    ('the exponential split splits a closed group off a mixed power (the splits component)',
     'param N >= 1\n[| (j - 1)^(i + 1) | i, j : Range N |]\n'),
    ('the split factor inside another factor too: split there as well',
     'param N >= 1\n[| 2^(i + j) * [2^(i + j) < N] | i, j : Range N |]\n'),
    ('found once the order passed it: interchange is its chain\'s last matrix rule, so it waits for '
     'matrix distribution; distributed, each summand\'s chain has its own first pair',
     'param N >= 1\ndsum a : Range 2. ((([| [i == j] * (i.1 + 1) * (a + 1) | i, j : Range 2 * Range 2 |] kron [| [i <= j] * (a + 1) | i, j : Range N |]) @ ([| [i == j] * (a + 1) | i, j : Range 2 |] kron [| [i == j] | i, j : Range 2 * Range N |]) @ ([| [not i == j] | i, j : Range 2 |] kron [| (j + 1) * [i == j] | i, j : Range 2 |] kron [| [i == j] * (i + 1) * (a + 1) | i, j : Range N |])) @ (([| (j + 1) * [i == j] | i, j : Range 2 |] kron [| [not i == j] * (a + 1) | i, j : Range 2 * Range N |]) + (2 * ([| [i == j] | i, j : Range 2 |] kron [| (j + 1) * [i == j] * (a + 1) | i, j : Range 2 |] kron [| (j + 1) * [i == j] | i, j : Range N |]))) @ (([| [i.1 == j.1] * [i.2 <= j.2] | i, j : Range 2 * Range 2 |] kron [| [i == j] * (i + 1) * (a + 1) | i, j : Range N |]) @ ([| [not i == j] | i, j : Range 2 * Range 2 |] kron [| [i <= j] | i, j : Range N |]) @ (2 * ([| (j + 1) * [i == j] * (a + 1) | i, j : Range 2 |] kron [| 1 | i, j : Range 2 * Range N |]))))\n'),
    ('interchange waits while scale floating applies at its chain; floated, the scaled operands '
     'are krons that align first',
     'param N >= 1\nsum a : Range 2. (((2 * ([| [i == j] * (i + 1) | i, j : Range 2 |] kron [| [not i == j] | i, j : Range 2 * Range N |])) @ (2 * ([| (j + 1) * [i == j] | i, j : Range 2 |] kron [| [i <= j] | i, j : Range 2 |] kron [| [i <= j] | i, j : Range N |]))) @ (([| [not i == j] | i, j : Range 2 |] kron [| [i.1 == j.1] * [i.2 <= j.2] | i, j : Range 2 * Range N |]) + ([| [i <= j] * (a + 1) | i, j : Range 2 |] kron [| [i == j] * (a + 1) | i, j : Range 2 |] kron [| [i == j] * (a + 1) | i, j : Range N |])) @ ([| 1 | i, j : Range 2 * Range 2 |] kron [| [i == j] * (a + 1) | i, j : Range N |]))\n'),
    ('the sign cancels beside a factor the product\'s form would expand: the scale is (N + 1)^3',
     'param N >= 1\n[| (-1)^(N - i) * (-1)^(N + j) * (N + 1)^3 * [i <= j] | i, j : Range N |]\n'),
    ('the pin the collapse leaves is solved for the rows\' axis, the column pin the primary: [i = j]',
     'param N >= 1\n[| sum t : Range N. [t - i + j == j] * [t == j] * (j + 1) | i, j : Range N |]\n'),
    ('a constant stays on the right, [i = j + 2], a map and no diagonal',
     'param N >= 1\n[| sum t : Range N. [i == t] * [t + 3 == j + 5] * (i + 2) | i, j : Range N |]\n'),
    ('over two axes: [i.1 = j.1] solved beside the pin of the second',
     'param N >= 1\n[| sum t : Range N. [t - j.1 + i.1 == i.1] * [i.1 == t] * [i.2 == j.2] | i, j : Range N * Range N |]\n'),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--opt', type=Path, default=ROOT / 'build' / 'dev' / 'compiler' / 'marble-opt')
    parser.add_argument('--out', type=Path, default=HERE / 'overlaps.mlir')
    args = parser.parse_args()
    texts = [core_mlir.program(marble.check_source(source, '<overlaps>')) for _, source in CASES]
    head = ['// The forks and order failures the program generators found, and their',
            '// neighbours, each normal form checked whole, the fork check on in every build and the termination '
            'order enforced. Written by write_overlaps.py beside it. The programs, as marble source:']
    for number, (why, source) in enumerate(CASES, 1):
        head.append(f'// {number}. {why}:')
        head += [f'//    {line}' for line in source.strip().splitlines() if not line.startswith('param')]
    head.append('// RUN: marble-opt %s ' + shlex.join(NORMALIZE) + ' | FileCheck %s')
    body = '\n// -----\n'.join(text.strip() for text in texts)
    result = subprocess.run([str(args.opt), '-', *NORMALIZE], input=body + '\n', capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        return 1
    kept = [line for line in result.stdout.splitlines() if line.strip()]
    checks = [('// CHECK: ' if k == 0 or line == '// -----' else '// CHECK-NEXT: ') + line for k, line in enumerate(kept)]
    args.out.write_text('\n'.join(head) + '\n\n' + body + '\n\n' + '\n'.join(checks) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
