"""The `sizes` family of the fuzzer (families.py): programs whose sizes are several parameters."""
from __future__ import annotations

import random


def sizes(r: random.Random) -> str:
    """Types whose sizes are polynomials in several parameters, so that the domain is more than minima (a - b >= 1), with
    bodies that reach the conventions at points the minima alone would allow and the sizes do not."""
    size, ps, near = r.choice([('a - b', 'a, b', 'a - b'), ('m * n - 3', 'm, n', 'm * n - 3'), ('a * b - a - b', 'a, b', 'a * b'),
                               ('a - b - 1', 'a, b', 'a - b'), ('2 * m - n', 'm, n', 'n - m'), ('a + b - 4', 'a, b', 'a - b')])
    body = r.choice([f'1 / ({near})', f'1 / ({near} - 1)', f'1 / (({near}) div 2)', f'[i == ({near}) mod 2]',
                     f'1 / (i - j + {near})', f'log({near} - i)', f'[(i >> ({near} - 3)) == j]', f'(-1)^({near} - 2) * [i == j]',
                     f'phase(i * j, {near})', f'bit(i, {near} - 2)', f'parity({near} - i - 1)'])
    t = f'Range ({size})'
    return f'param {ps}\n[| {body} | i : {t}, j : {t} |]\n'
