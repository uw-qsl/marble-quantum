"""Dataclass representations with an explicit traversal of nodes and tuple fields."""
from dataclasses import fields

from marble_quantum.syntax.traversal import call, iterative


def structural_repr(cls):
    """Install the dataclass field spelling and order without recursive calls."""
    cls.repr_fields = tuple(field.name for field in fields(cls) if field.repr)
    cls.__repr__ = _repr_node
    return cls


def _repr_node(node):
    parts = []
    _append_repr(node, parts, set())
    return ''.join(parts)


@iterative
def _append_repr(value, parts, active):
    cls = type(value)
    if cls is not tuple and cls.__repr__ is not _repr_node:
        parts.append(repr(value))
        return
    key = id(value)
    if key in active:
        parts.append('...')
        return
    active.add(key)
    if cls is tuple:
        parts.append('(')
        for k, item in enumerate(value):
            if k:
                parts.append(', ')
            yield call(_append_repr, item, parts, active)
        if len(value) == 1:
            parts.append(',')
    else:
        parts.append(cls.__qualname__ + '(')
        for k, name in enumerate(cls.repr_fields):
            if k:
                parts.append(', ')
            parts.append(name + '=')
            yield call(_append_repr, getattr(value, name), parts, active)
    parts.append(')')
    active.remove(key)
