"""Generic traversal of frozen-dataclass trees, shared by the surface AST and the typed core AST.

A node's children are the fields that hold a node, or a tuple of nodes, in field order. Bookkeeping fields (spans,
frames, expression types) are never children; each tree names its own.

A term is a graph: a definition's body is one object wherever it is used, so a term used twice
is one node with two parents. A pass over a term visits each node once (`shared`), and its image keeps the sharing.
"""
from __future__ import annotations

import functools
from dataclasses import fields, replace
from types import GeneratorType

from marble_quantum.syntax.representation import structural_repr
from marble_quantum.syntax.traversal import Stack, Visits, call, iterative, step_of


def traversal(base: type, bookkeeping: tuple[str, ...]):
    """(children, map_children) for the trees whose nodes are instances of `base`."""

    @functools.cache
    def child_fields(cls: type) -> tuple[str, ...]:
        """The fields of a node class that may hold children: all but the bookkeeping ones, in order."""
        return tuple(f.name for f in fields(cls) if f.name not in bookkeeping)

    def children(node):
        """The direct child nodes of `node`, in field order."""
        for name in child_fields(type(node)):
            v = getattr(node, name)
            match v:
                case base():
                    yield v
                case tuple():
                    for child in v:
                        if isinstance(child, base):
                            yield child
                case _:
                    continue

    @iterative
    def map_children(node, fn, *args):
        """A copy of `node` with `fn` applied to each direct child node. Bookkeeping fields are kept, and `node`
        itself is returned when no child changed."""
        changes = {}
        for name in child_fields(type(node)):
            v = getattr(node, name)
            match v:
                case base():
                    mapped = yield call(fn, v, *args)
                    if mapped is not v:
                        changes[name] = mapped
                case tuple():
                    mapped = None
                    for position, child in enumerate(v):
                        if isinstance(child, base):
                            result = yield call(fn, child, *args)
                            if result is not child:
                                if mapped is None:
                                    mapped = list(v)
                                mapped[position] = result
                    if mapped is not None:
                        changes[name] = tuple(mapped)
                case _:
                    continue
        return replace(node, **changes) if changes else node

    return children, map_children


def at(like) -> dict:
    """The span and frames of `like` (None for none), as keyword arguments for a node built in its place."""
    return {'span': getattr(like, 'span', None), 'frames': getattr(like, 'frames', ())}


def on_node(fn):
    """fn(node), kept on the frozen node under fn's qualified name, since a node and its subterm never change: a subterm
    used twice is one node, computed once. (By its name alone, two kept functions of one name would share a value.)"""
    step = step_of(fn)
    key = f'_{fn.__module__}.{fn.__qualname__}'

    def remember(node, frame):
        value = yield from frame
        object.__setattr__(node, key, value)
        return value

    @iterative
    @functools.wraps(fn)
    def kept(node):
        hit = node.__dict__.get(key)
        if hit is not None:
            return hit
        value = step(node)
        if type(value) is GeneratorType:
            return remember(node, value)
        object.__setattr__(node, key, value)
        return value

    return kept


def install_tree_methods(*classes: type) -> None:
    """Give dataclass nodes stack-safe representation, equality and cached structural hashes."""
    pending = Stack(classes)
    while pending:
        cls = pending.pop()
        pending.extend(cls.__subclasses__())
        cls.tree_fields = tuple(f.name for f in fields(cls) if f.compare)
        cls.__eq__ = _equal_node
        cls.__hash__ = _hash_node
        structural_repr(cls)


def _equal_node(first, second):
    if type(first) is not type(second):
        return NotImplemented
    return equal_fields(first, second)


def _field_values(node):
    return (getattr(node, name) for name in type(node).tree_fields)


def equal_fields(first, second) -> bool:
    """Compare nested node fields or tuple components without recursive Python comparisons."""
    pending = Visits(((first, second),))
    seen = set()
    for left, right in pending:
        if left is right:
            continue
        left_type, right_type = type(left), type(right)
        if left_type is right_type and (left_type is tuple or hasattr(left_type, 'tree_fields')):
            pair = id(left), id(right)
            if pair in seen:
                continue
            seen.add(pair)
            if left_type is tuple:
                if len(left) != len(right):
                    return False
                pending.visit(zip(left, right))
            else:
                pending.visit(zip(_field_values(left), _field_values(right)))
        elif hasattr(left_type, 'tree_fields') or hasattr(right_type, 'tree_fields'):
            return False
        elif left != right:
            return False
    return True


def _hash_node(node) -> int:
    hit = node.__dict__.get('_tree_hash')
    return _cache_node_hash(node, {}) if hit is None else hit


@iterative
def _cache_node_hash(node, tuples) -> int:
    result = yield call(_hash_items, _field_values(node), tuples)
    object.__setattr__(node, '_tree_hash', result)
    return result


class _TupleHash:
    """A computed tuple component hash for Python's ordinary tuple hash."""

    __slots__ = ('value',)

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return self.value


def _hash_items(values, tuples):
    items = []
    for value in values:
        if type(value) is tuple:
            key = id(value)
            if key not in tuples:
                tuples[key] = _TupleHash((yield call(_hash_items, value, tuples)))
            items.append(tuples[key])
        else:
            if hasattr(type(value), 'tree_fields') and '_tree_hash' not in value.__dict__:
                yield call(_cache_node_hash, value, tuples)
            items.append(value)
    return hash(tuple(items))


def shared(fn):
    """fn(node), memoized by the node's identity for the life of the returned function: a pass over a term whose
    subterms are shared visits each once, and gives a shared subterm one image (the node is kept, so its id is not
    reused)."""
    step = step_of(fn)
    memo: dict[int, tuple] = {}

    def remember(node, frame):
        out = yield from frame
        memo[id(node)] = (node, out)
        return out

    @iterative
    @functools.wraps(fn)
    def go(node):
        hit = memo.get(id(node))
        if hit is not None:
            return hit[1]
        out = step(node)
        if type(out) is GeneratorType:
            return remember(node, out)
        memo[id(node)] = (node, out)
        return out

    return go


def share_equal_nodes(base: type):
    """Return a function that keeps the first of any structurally equal nodes.
    Compare children by their shared identities so equal graphs built apart take linear work.
    Keep the nodes alive so their identities cannot be reused.

    >>> from marble_quantum.syntax.ast import Node, Num
    >>> first_equal_node = share_equal_nodes(Node)
    >>> first_equal_node(Num(2)) is first_equal_node(Num(2))
    True
    """
    keys: dict[tuple, object] = {}
    memo: dict[int, tuple] = {}  # by id: the node and the first equal node

    def one(value):
        return id(memo[id(value)][1]) if isinstance(value, base) else value

    def first_equal_node(root):
        stack = [(root, None)]
        while stack:
            node, values = stack.pop()
            node_id = id(node)
            if node_id in memo:
                continue
            if values is None:
                values = tuple(_field_values(node))
                stack.append((node, values))
                for value in values:
                    if isinstance(value, tuple):
                        for child in value:
                            if isinstance(child, base):
                                stack.append((child, None))
                    elif isinstance(value, base):
                        stack.append((value, None))
                continue
            parts = [tuple(map(one, value)) if isinstance(value, tuple) else one(value) for value in values]
            memo[node_id] = (node, keys.setdefault((type(node), *parts), node))
        return memo[id(root)][1]
    return first_equal_node


def postorder(children, node, done, key=id):
    """Every node of a graph not yet in `done` (keys: the caller records each node it is given, under `key(node)`, by
    default its id), each after its children, once: a node reached twice is one node, and one already done is not
    entered."""
    pending = [(node, False)]
    while pending:
        n, ready = pending.pop()
        if key(n) in done:
            continue
        if ready:
            yield n
            continue
        pending.append((n, True))
        pending.extend((c, False) for c in children(n) if key(c) not in done)


def walk(children, node):
    """Every node of a term once, in preorder: a subterm used twice is one node."""
    seen: set[int] = set()
    pending = Visits((node,))
    for n in pending:
        if id(n) in seen:
            continue
        seen.add(id(n))
        yield n
        pending.visit(children(n))
