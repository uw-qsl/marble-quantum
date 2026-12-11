"""Run a depth-first traversal on an explicit stack of suspended Python frames.

A traversal step yields call(function, ...) to suspend until a child returns.
Plain calls return immediately. A forwarding step can return its child's
frame directly.
"""
from __future__ import annotations

from functools import wraps
from types import GeneratorType, MethodType


class Stack(list):
    """Pending traversal frames, with children scheduled in their visit order."""

    def visit(self, children):
        self.extend(reversed(children))


_END = object()


class Visits:
    """Depth-first visits that take one item at a time from each set of siblings."""

    def __init__(self, children):
        self.pending = Stack([iter(children)])

    def __iter__(self):
        while self.pending:
            child = next(self.pending[-1], _END)
            if child is _END:
                self.pending.pop()
            else:
                yield child

    def visit(self, children):
        self.pending.append(iter(children))


def step_of(function):
    """Resolve a callable once for a sequence of calls or a memoized walk."""
    step = getattr(function, 'traversal_step', None)
    if step is None:
        return function
    return MethodType(step, function.__self__) if type(function) is MethodType else step


def call(function, /, *args, **kwargs):
    """Create a child frame or return the value of a plain call."""
    step = getattr(function, 'traversal_step', None)
    if step is None:
        return function(*args, **kwargs)
    if type(function) is MethodType:
        return step(function.__self__, *args, **kwargs)
    return step(*args, **kwargs)


def iterative(step):
    @wraps(step)
    def run(*args, **kwargs):
        frame = step(*args, **kwargs)
        return _run(frame) if type(frame) is GeneratorType else frame

    run.traversal_step = step
    return run


def _run(frame):
    # Reuse one slot per suspended depth and release the parent as it resumes.
    parents = []
    depth = slots = 0
    value = error = None
    while True:
        try:
            child = frame.send(value) if error is None else frame.throw(error)
        except StopIteration as done:
            value, error = done.value, None
        except BaseException as exc:
            error = exc
        else:
            error = None
            if type(child) is GeneratorType:
                if depth == slots:
                    parents.append(frame)
                    slots += 1
                else:
                    parents[depth] = frame
                depth += 1
                frame, value = child, None
            else:
                value = child
            continue
        if depth == 0:
            if error is not None:
                raise error
            return value
        depth -= 1
        frame = parents[depth]
        parents[depth] = None


def gather(requests):
    """Complete the requested visits from left to right."""
    values = []
    for request in requests:
        values.append((yield request))
    return values


def visit_all(function, children, *args):
    """Visit a sequence in order, passing the same trailing arguments to each child."""
    step = step_of(function)
    values = []
    for child in children:
        values.append((yield step(child, *args)))
    return values
