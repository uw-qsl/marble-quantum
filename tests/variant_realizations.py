"""Construction keys recoverable from a report's realization and its parts."""
import re

# The parts identify combinators even when the same symbol appears in a coefficient or leaf detail.
COMBINATORS = {'@': 'matrix product', '⊗': 'Kronecker product', '+': 'sum', '⊕': 'direct sum', '·': 'scale',
               'coupled': 'coupled'}


def tag(family: str, detail: str) -> str:
    """Read the named route. Dimensions, coefficients and claim annotations are incidental."""
    if family in ('map', 'tight gather', 'coupled', 'stars', 'exclusive shifts', 'diagonalization', 'classes'):
        return ''
    if family == 'blocks':
        return next((f'Schur, {route}' for route in ('shared', 'low') if detail.endswith(f', {route}')), 'Schur')
    if family == 'compression':
        return 'split' if detail.startswith('split ') else ''
    if family in ('dense', 'fused sum') and 'σ₁' in detail:
        return 'σ₁'
    if family == 'gather':
        return re.sub(r' x[0-9]+$', '', detail)
    if family in ('anchored', 'map with fibres'):
        return detail  # preserve the named reindexed and adjoint routes
    route = detail.split('⟨', 1)[0].split(',', 1)[0]
    if family in ('diagonal', 'entry loader') and route.startswith('mod '):
        return 'mod'
    return route


def keys(member: dict) -> set[str]:
    """Read each outer tag, skipping nested loader descriptions and multiply referenced labels."""
    parts = set(member.get('parts', ()))
    result = {name for mark, name in COMBINATORS.items() if mark in parts}
    tagged = parts - COMBINATORS.keys() - {'Σ'} | {'Σ', 'blocks'}
    openings = re.compile(r'(?<![\w-])(' + '|'.join(map(re.escape, sorted(tagged, key=lambda s: (-len(s), s)))) + ')⟨')
    text = member['realization']
    position, outside = 0, []
    while opening := openings.search(text, position):
        outside.append(text[position:opening.start()])
        family = opening[1]
        depth, position = 1, opening.end()
        while depth and position < len(text):
            glyph = text[position]
            depth += (glyph == '⟨') - (glyph == '⟩')
            position += 1
        if depth:
            raise ValueError(f'unclosed construction tag in {text}')
        detail = text[opening.end():position - 1]
        if family == 'Σ':
            result.add(f'family sum⟨{detail}⟩')
        else:
            route = tag(family, detail)
            result.add(f'{family}⟨{route}⟩' if route else family)
    if 'Σ' in parts and 'Σ ' in ''.join([*outside, text[position:]]):
        result.add('family sum')
    return result


def constructions(report: dict) -> set[str]:
    return {name for member in report.get('frontier') or [] for name in keys(member)}
