"""Sums of rank-one terms Σ_k u_k(i)·v_k(j) whose vectors hold complex values (real, imaginary, mixed, eighth roots of
unity), the fused sum's input (compiler/lib/Construct/OrthogonalSum.h), each written as a program beside the matrix it
means, computed here from the vectors (numpy, no compiler and no front end). test_fused_complex_vectors.py draws them
from fixed seeds; the integration oracle's long mode (integration_long.py) draws them from its own.

Example: u = (1, i/2, 1, 0), v = e_0 is the term `(1 * [i == 0] + im/2 * [i == 1] + 1 * [i == 2]) * (1 * [j == 0])`."""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

ENTRIES = (  # (the language's text, its value)
    ('1', 1), ('-1', -1), ('1/2', 0.5), ('-3/2', -1.5),
    ('im', 1j), ('-im', -1j), ('im/2', 0.5j), ('-im/2', -0.5j),
    ('(1 + im)/2', (1 + 1j) / 2), ('(1 - im)/2', (1 - 1j) / 2), ('(2 - im)/3', (2 - 1j) / 3),
    ('exp(im * pi / 4)', np.exp(1j * np.pi / 4)), ('exp(3 * im * pi / 4)', np.exp(3j * np.pi / 4)),
)
ORTHOGONAL = 1e-12  # a Hermitian overlap this small, of entries this simple, is 0


@dataclass(frozen=True)
class RankOneSum:
    source: str
    matrix: np.ndarray  # rows × columns, what the program means
    orthogonal: bool    # each side's vectors distinct and mutually orthogonal (Hermitian): the fused sum's orthogonal case


def written(index: str, vector: list[tuple[str, complex]]) -> str:
    """A vector as the language writes it: Σ entry·[index == r] over its nonzero places (the zero vector 0·[index == 0])."""
    terms = [f'{text} * [{index} == {r}]' for r, (text, value) in enumerate(vector) if value != 0]
    return '(' + (' + '.join(terms) if terms else f'0 * [{index} == 0]') + ')'


def value(vector: list[tuple[str, complex]]) -> np.ndarray:
    return np.array([v for _, v in vector], dtype=complex)


def mutually_orthogonal(vectors: list[np.ndarray]) -> bool:
    return all(abs(np.vdot(a, b)) < ORTHOGONAL for k, a in enumerate(vectors) for b in vectors[:k])


def distinct(vectors: list[np.ndarray]) -> bool:
    return all(not np.array_equal(a, b) for k, a in enumerate(vectors) for b in vectors[:k])


def rank_one_sum(lefts: list[list[tuple[str, complex]]], rights: list[list[tuple[str, complex]]],
                 rows: int, cols: int) -> RankOneSum:
    """The program Σ_k lefts[k](i)·rights[k](j) on Range rows × Range cols, and its matrix."""
    terms = ' + '.join(f'{written("i", u)} * {written("j", v)}' for u, v in zip(lefts, rights))
    source = f'[| {terms} | i : Range {rows}, j : Range {cols} |]\n'
    us = [value(u) for u in lefts]
    vs = [value(v) for v in rights]
    matrix = sum(np.outer(u, v) for u, v in zip(us, vs))
    orthogonal = distinct(us) and distinct(vs) and mutually_orthogonal(us) and mutually_orthogonal(vs)
    return RankOneSum(source=source, matrix=matrix, orthogonal=orthogonal)


def support_vector(rng: random.Random, size: int, places: list[int], complex_entry: bool) -> list[tuple[str, complex]]:
    """Entries drawn at `places`, 0 elsewhere; one of them not real where `complex_entry`."""
    out = [('0', 0)] * size
    for r in places:
        out[r] = rng.choice(ENTRIES)
    if complex_entry and all(np.imag(out[r][1]) == 0 for r in places):
        out[rng.choice(places)] = rng.choice([e for e in ENTRIES if np.imag(e[1]) != 0])
    return out


def draw(rng: random.Random, rows: int, terms: int, disjoint: bool, complex_columns: bool) -> RankOneSum:
    """`terms` rank-one terms on rows × rows: left vectors on disjoint row sets of two or three places (else on
    overlapping ones), each with an entry not real; right vectors the unit vectors e_k, or with complex_columns vectors
    of complex entries on disjoint column sets."""
    width = max(2, min(3, rows // terms))
    lefts, rights = [], []
    for k in range(terms):
        start = k * width if disjoint else rng.randrange(0, rows - width + 1)
        lefts.append(support_vector(rng, rows, list(range(start, start + width)), True))
        if complex_columns:
            rights.append(support_vector(rng, rows, list(range(k * width, k * width + width)), True))
        else:
            rights.append([('1', 1) if r == k else ('0', 0) for r in range(rows)])
    return rank_one_sum(lefts, rights, rows, rows)


def source(rng: random.Random) -> str:
    """A random member of the family (the long mode's maker)."""
    rows = rng.choice((4, 6, 8, 12, 16))
    return draw(rng, rows, 2, rng.random() < 0.5, rng.random() < 0.5).source
