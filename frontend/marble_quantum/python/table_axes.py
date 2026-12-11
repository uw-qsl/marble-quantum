"""A table's index type as a Python list's axes (python_form): its aliases read from the declarations before it, its
values as literal ranges with nested products flattened (a Python list cannot be indexed by a tuple), and a lookup's
key decomposed into those flat axes."""
from __future__ import annotations

from dataclasses import replace

from marble_quantum.syntax import ast as A
from marble_quantum.syntax import tree


def _components(t) -> tuple:
    return t.components if isinstance(t, A.TProduct) else ()


def resolved(t, types: dict):
    """A type with its alias read: `types` holds each alias resolved already (alias), from the declarations before it
    alone, as MARBLE reads a name only after its declaration; so no chain of aliases is followed, and a cycle, which
    uses a name before its declaration, stays unread."""
    return types.get(t.name, t) if isinstance(t, A.TName) else t


def alias(t, types: dict):
    """An alias's type with the aliases of `types` (those declared before it) read in it, through products, each
    resolved type shared."""
    made: dict = {}
    for x in tree.postorder(_components, t, made):
        if isinstance(x, A.TProduct):
            made[id(x)] = replace(x, components=tuple(made[id(c)] for c in x.components))
        else:
            made[id(x)] = resolved(x, types)
    return made[id(t)]


def literal_size(t):
    """A type's values as literal ranges, its nested products flattened (the shape a Python list gives), or None (its
    aliases read already: alias)."""
    pending, out = [t], []
    while pending:
        x = pending.pop()
        if isinstance(x, A.TProduct):
            pending.extend(reversed(x.components))
        elif isinstance(x, A.TRange) and isinstance(x.size, A.Num):
            out.append(x.size.value)
        elif isinstance(x, A.TQubits) and isinstance(x.size, A.Num):
            out.append(2 ** x.size.value)
        else:
            return None
    return out


def arities(t):
    """For a table's index type (its aliases read already: alias), per subscript: None for a single axis, else the
    arities of a product's components, as a tree (a nested product is a Python list's axes flattened, so its
    subscripts are too)."""
    made: dict = {}
    out = []
    for c in (t.components if isinstance(t, A.TProduct) else (t,)):
        for x in tree.postorder(_components, c, made):
            made[id(x)] = tuple(made[id(y)] for y in x.components) if isinstance(x, A.TProduct) else None
        out.append(made[id(c)])
    return tuple(out)


def flat_key(args, arities):
    """A lookup's key decomposed into the table's flat axes (a nested product is a Python list's axes flattened): a
    subscript for each component of the index's product, or one subscript for the whole key, each split into its
    components (a tuple's items, or a projection of a variable that holds one); None for any other key, which MARBLE
    refuses, so that the table is then left as written."""
    if len(args) == len(arities):
        pending = list(zip(args, arities))[::-1]
    elif len(args) == 1:
        pending = [(args[0], arities)]
    else:
        return None
    out = []
    while pending:
        arg, tree = pending.pop()
        if tree is None:
            out.append(arg)
            continue
        if isinstance(arg, A.Tuple):
            if len(arg.items) != len(tree):
                return None
            parts = arg.items
        else:
            parts = tuple(A.Proj(arg, k + 1, **A.at(arg)) for k in range(len(tree)))
        pending.extend(list(zip(parts, tree))[::-1])
    return tuple(out)
