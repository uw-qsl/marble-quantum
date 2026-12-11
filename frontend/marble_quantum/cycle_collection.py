"""The front end's passes run with CPython's cycle collector paused.

A pass builds a tree of frozen nodes (the surface AST, the expanded program, the typed core term, the warnings' states,
the operations of the MLIR text) that holds no reference cycle: reference counting frees each node when the last
reference goes. The cycle collector cannot know that. It traverses every live object at each of its full collections,
and the trees of a program are most of them, so while a pass builds a tree of n nodes it traverses the nodes again and
again and finds nearly nothing (formula nested 100,000 deep: 33 full collections, half of the time of `check`). Paused
for the length of a front-end entry point, it does none of that work; the few cycles a pass leaves (a pass's object
holding a function bound to itself) are freed by the first collection after it.
"""
from __future__ import annotations

import functools
import gc


def without_cycle_collection(function):
    """`function` run with the cycle collector paused, and resumed after it if it ran before."""

    @functools.wraps(function)
    def paused(*args, **kwargs):
        if not gc.isenabled():
            return function(*args, **kwargs)
        gc.disable()
        try:
            return function(*args, **kwargs)
        finally:
            gc.enable()

    return paused
