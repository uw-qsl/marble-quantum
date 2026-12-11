"""Seeded numeric edits to checked source. Typed uses identify value positions. Source spans preserve
declarations, types, guards, binders and matrix operators.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

from marble_quantum.syntax import ast as A, core as C
from marble_quantum.syntax.parser import parse_program

SINGLES = ('real', 'complex', 'negative', 'zero', 'rational')
MIXTURES = tuple('+'.join(pair) for pair in itertools.combinations(SINGLES, 2))
KINDS = SINGLES + MIXTURES


@dataclass(frozen=True, order=True)
class Site:
    start: int
    end: int

    def read(self, source: str) -> str:
        return source[self.start:self.end]


@dataclass(frozen=True)
class Variant:
    kind: str
    edit: str
    source: str


def site(node, name: str) -> Site | None:
    span = node.span
    if span and span.file == name and span.start < span.end:
        return Site(span.start, span.end)
    return None


def disjoint(a: Site, b: Site) -> bool:
    return a.end <= b.start or b.end <= a.start


def numeric_sites(prog, name: str) -> tuple[set[Site], set[Site]]:
    """Find editable literals and coefficients. A shared literal's Index use protects it even if it also
    has a Value use. Index arithmetic directly promoted to Value can supply literals too.
    """
    literals, protected, coefficients = set(), set(), set()
    pending = [(prog.result, False)]
    pending.extend((entry, False) for table in prog.tables for entry in table.entries)
    seen = set()
    while pending:
        node, promoted = pending.pop()
        key = id(node), promoted
        if key in seen:
            continue
        seen.add(key)
        where = site(node, name)
        if where is not None:
            if isinstance(node, (C.DecLit, C.Im, C.Pi, C.Const)) or (
                isinstance(node, C.IntLit) and promoted
            ):
                literals.add(where)
            if isinstance(node, C.INDEX_NODES) and not promoted:
                protected.add(where)
        if isinstance(node, C.Scale):
            where = site(node.scalar, name)
            if where is not None:
                coefficients.add(where)
        value_arithmetic = isinstance(node, C.Conv) or (
            promoted and (isinstance(node, C.INeg) or isinstance(node, C.IBin) and node.op in ('+', '-', '*'))
        )
        pending.extend((child, value_arithmetic) for child in C.children(node))
    return literals - protected, coefficients - protected


def size_definitions(surface, name: str) -> list[Site]:
    """A definition supplying a type's size keeps its numbers, even where its value is also used in an entry."""
    definitions = {d.name: d.body for d in surface.decls if isinstance(d, A.DefDecl)}
    pending = [n.size for n in A.walk(surface) if isinstance(n, (A.TRange, A.TQubits))]
    protected = []
    while pending:
        for node in A.walk(pending.pop()):
            if isinstance(node, (A.Name, A.Call)) and node.name in definitions:
                body = definitions.pop(node.name)
                protected.append(site(body, name))
                pending.append(body)
    return sorted(where for where in protected if where is not None)


def locations(source: str, prog, name: str) -> tuple[dict[str, tuple[Site, ...]], list[tuple[Site, ...]]]:
    surface = parse_program(source, name)
    literals, coefficients = numeric_sites(prog, name)
    surface_literals, pieces, vectors = set(), set(), []
    protected = size_definitions(surface, name)
    for node in A.walk(surface):
        where = site(node, name)
        if isinstance(node, (A.Num, A.Dec, A.ImLit, A.PiLit, A.Name)) and where in literals:
            surface_literals.add(where)
        if where in coefficients:
            pieces.add(where)
        if isinstance(node, A.Comprehension):
            body = site(node.body, name)
            pieces.add(body)
            if isinstance(node.row.type, A.TUnit) or isinstance(node.col.type, A.TUnit):
                vectors.append((body,))
        if isinstance(node, A.TableDecl) and node.kind == 'Value':
            entries = tuple(site(entry, name) for entry in node.entries)
            pieces.update(entries)
            vectors.append(entries)
    whole = site(surface.result, name)
    def editable(candidates):
        index = 0
        result = []
        for spot in sorted(candidates):
            while index < len(protected) and protected[index].end <= spot.start:
                index += 1
            if index == len(protected) or disjoint(protected[index], spot):
                result.append(spot)
        return tuple(result)

    return {'result': (whole,), 'literal': editable(surface_literals), 'piece': editable(pieces - {whole, None}),
            'vector': tuple(v for vector in vectors for v in vector)}, vectors


def changed(text: str, kind: str, rng: random.Random, style: str) -> str:
    if kind == 'zero' and style == 'literal':
        return '0.0'
    if kind == 'real' and style == 'literal':
        return '2.5' if text == '1.5' else '1.5'
    number = {'real': ('3/2', '5/2'), 'complex': ('im', '1 + im', 'phase(1, 4)'),
              'negative': ('-1',), 'zero': ('0.0',), 'rational': ('1/3', '3/7')}[kind]
    return f'(({rng.choice(number)}) * ({text}))'


def edited(source: str, replacements: dict[Site, str]) -> str:
    parts, end = [], 0
    for where, text in sorted(replacements.items()):
        assert where.start >= end, replacements
        parts.extend((source[end:where.start], text))
        end = where.end
    return ''.join(parts) + source[end:]


def family(source: str, prog, name: str, seed: int) -> list[Variant]:
    """Each edit has its own random stream so adding an edit leaves the rest reproducible."""
    places, vectors = locations(source, prog, name)
    out = []
    for kind in KINDS:
        components = kind.split('+')
        for style, candidates in places.items():
            rng = random.Random(f'variants/{seed}/{kind}/{style}')
            if not candidates or (style == 'vector' and kind not in ('complex', 'zero')):
                continue
            first = rng.choice(candidates)
            second = [spot for spot in (*places['literal'], *places['piece']) if disjoint(first, spot)]
            if len(components) == 2 and second:
                other = rng.choice(second)
                replacements = {first: changed(first.read(source), components[0], rng, style),
                                other: changed(other.read(source), components[1], rng, 'piece')}
            elif len(components) == 1 or style == 'result':
                value = first.read(source)
                for component in components:
                    value = changed(value, component, rng, style)
                replacements = {first: value}
            else:
                continue
            out.append(Variant(kind, style, edited(source, replacements)))
    for kind in ('negative', 'zero'):
        if places['literal']:
            rng = random.Random(f'variants/{seed}/{kind}/all')
            replacements = {spot: changed(spot.read(source), kind, rng, 'literal') for spot in places['literal']}
            out.append(Variant(kind, 'all', edited(source, replacements)))
    entry_vectors = [vector for vector in vectors if len(vector) > 1]
    if len(entry_vectors) >= 2:
        vectors = entry_vectors
    if len(vectors) >= 2:
        rng = random.Random(f'variants/{seed}/complex/pair')
        left, right = rng.sample(vectors, 2)
        index = rng.randrange(min(len(left), len(right)))
        first, second = left[index], right[index]
        if disjoint(first, second):
            replacements = {first: f'((1 + im) * ({first.read(source)}))',
                            second: f'((1 - im) * ({second.read(source)}))'}
            out.append(Variant('complex', 'pair', edited(source, replacements)))
    return out
