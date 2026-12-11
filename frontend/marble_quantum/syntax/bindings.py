"""Bindings shared by a walk and its suspended parent scopes."""
from contextlib import contextmanager


_UNBOUND = object()


@contextmanager
def binding(bindings, name, value):
    """Make a binding for a child visit, keeping its shadowed binding in the parent frame."""
    parent = bindings.get(name, _UNBOUND)
    bindings[name] = value
    try:
        yield
    finally:
        if parent is _UNBOUND:
            del bindings[name]
        else:
            bindings[name] = parent


def bound_references(free_names, bindings):
    """The (name, binding) pairs read from this scope, ordered by name."""
    if not free_names or not bindings:
        return ()
    smaller, larger = (free_names, bindings) if len(free_names) <= len(bindings) else (bindings, free_names)
    # Names are unique, so comparing the pairs orders them by name alone.
    pairs = [(name, bindings[name]) for name in smaller if name in larger]
    pairs.sort()
    return tuple(pairs)
