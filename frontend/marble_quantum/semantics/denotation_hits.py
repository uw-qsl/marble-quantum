"""The conventions the evaluator counts at an Index operation: which convention a division, a
shift or a bit position reaches, at which points. Part of IndexEvaluation (denotation_index.py); uses self.hit,
self.silent, self.silenced and self.evaluate_node (denotation.py)."""
from __future__ import annotations

import numpy as np

from marble_quantum.semantics.integer_arithmetic import int_max, int_min
from marble_quantum.syntax import core as C
from marble_quantum.syntax.traversal import call, iterative


class IndexHits:
    @iterative
    def _ibin_hits(self, e, a, b, env) -> None:
        """The conventions an Index operation reaches: a division or reduction by 0, a negative shift amount, and a bit
        position outside the width of the value it reads, in bit(e, k) = (e >> k) & 1 and in a mask 1 << k that is an
        operand of xor or & with e (the `position` code)."""
        if e.op in ('div', 'mod'):
            self.hit(e, f'{e.op}-zero', np.equal(b, 0), env)
        elif e.op in ('<<', '>>'):
            self.hit(e, 'negative-shift', np.less(b, 0), env)
        if e.op == '&' and isinstance(e.right, C.IntLit) and e.right.value == 1 and isinstance(e.left, C.IBin) \
                and e.left.op == '>>':
            yield call(self._position, e, e.left.left, e.left.right, env)
        elif e.op in ('xor', '&'):
            for value, mask in ((e.left, e.right), (e.right, e.left)):
                if isinstance(mask, C.IBin) and mask.op == '<<' and isinstance(mask.left, C.IntLit) and mask.left.value == 1:
                    yield call(self._position, e, value, mask.right, env)
                    break

    @iterative
    def _position(self, node, value, position, env) -> None:
        """A bit position k outside [0, w), w the width of the value's range as ranges.width takes it (bits(hi + 1) from
        0, bits(hi - lo + 1) else), here of the values e takes at these parameters: at most the static range's width,
        which is wider where the analysis is loose (a hit here can then be none of the pass's). bits(max - min) would
        instead read 1 << k over {1, 2, 4, 8} as 3 bits wide, though 8 has bit 3. The operands are evaluated again,
        silently."""
        if self.silent:
            return
        with self.silenced():  # numbers by their floors, as the operation reads them
            v = self.numbers.floor_of_real((yield call(self.evaluate_node, value, env)), node)
            k = self.numbers.floor_of_real((yield call(self.evaluate_node, position, env)), node)
        low, high = int_min(v), int_max(v)
        width = (high if low >= 0 else high - low).bit_length()
        self.hit(node, 'position', np.logical_or(np.less(k, 0), np.greater_equal(k, width)), env)
