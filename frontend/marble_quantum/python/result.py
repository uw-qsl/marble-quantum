"""A compilation's result at one size (program.compile): the selected block encoding of least alpha, its counts, its
circuit."""
from __future__ import annotations

from dataclasses import dataclass

from marble_quantum.diagnostics import MarbleError


_UNKNOWN = 'unknown'   # the report's text for a value the compiler does not know at a size


def _exact(arena, text):
    from marble_quantum.python.exact import Exact
    return Exact(None, arena.parse(text))


@dataclass(frozen=True)
class Circuit:
    """A compiled circuit: its OpenQASM 3 text, and the same circuit with its measurements written as gates."""
    text: str
    unitary: str | None = None

    def qasm(self) -> str:
        return self.text

    def unitary_qasm(self) -> str:
        """The circuit with every measurement written as a gate (the `.unitary.qasm` file of `marble compile`): a
        unitary, which a simulator can turn into a matrix. Its block where the qubits listed after `postselect on |0>`
        end in |0> is the program's matrix over alpha."""
        if self.unitary is None:
            raise MarbleError('usage', 'this circuit was written without its unitary form')
        return self.unitary


class Result:
    """A compilation at one size: the selected block encoding of least alpha, its counts and its circuit. Where its
    circuit could not be written at this size and the next result of its ladder was written instead, alpha and the
    counts are that circuit's: alpha times the circuit's block is the matrix, and the counts are its file's. A value
    the compiler does not know at this size (a count past the precision it computes with) is None, and `refusal` says
    why, as it does wherever no circuit was written.

    The compiler selects a second block encoding, of least alpha times cost (the T gates and rotations of one use):
    `cheapest` is its Result, and this Result itself where the two are one. The printed form shows it when they
    differ, so that a far cheaper circuit at a slightly larger alpha is not missed."""

    def __init__(self, report: dict, files: dict, cheapest: bool = False):
        def selected(row):   # a row or a circuit of least alpha, or one of least alpha times cost ('both': of each)
            headline = row.get('headline')
            return headline is not None and headline != 'least α' if cheapest else headline in ('least α', 'both')
        head = next((r for r in report.get('frontier') or [] if selected(r)), None)
        if head is None:
            raise MarbleError('usage', 'the compilation selected no block encoding')
        # The circuit this selection's ladder wrote, read by its own headline: a result that heads both ladders has one
        # circuit ('both'), but where it cannot be written at this size and each ladder writes another result instead,
        # each ladder's circuit is its own entry ('least α' and the cost's), beside the one row headed by both.
        entry = next((c for c in report.get('circuits') or [] if selected(c)), None) or {}
        written = entry if entry.get('file') else None
        instead = entry.get('writtenInstead') if written else None
        from marble_quantum._native.math import ExactExpressions
        arena = ExactExpressions()   # the compiler's exact values, read from the report's exact text

        def known(field):  # the report's value at this size, None where the report says it is unknown there
            at = (head.get(field) or {}).get('at')
            return at[0] if at and at[0] != _UNKNOWN else None

        def exact(text):
            return _exact(arena, text) if text is not None else None

        def count(field):
            if written:
                return int(written['afterPasses'][field])
            return int(known(field)) if known(field) is not None else None
        self.alpha = exact(instead['alphaExact'] if instead else known('alpha'))
        self.alpha_lower_bound = exact(known('lo'))
        self.t_count, self.rotation_count = count('t'), count('r')
        self.qubits, self.gate_count = count('qubits'), count('gates')
        self.refusal = None if written else entry.get('refusal') or 'no circuit was written at this size'
        self._qasm = files.get(written['file']) if written else None
        self._unitary = files.get(written['unitaryFile']) if written and written.get('unitaryFile') else None
        self.cheapest = self
        # the two selections differ where a row or a circuit is the cost's alone
        if not cheapest and any(r.get('headline') not in (None, 'least α', 'both')
                                for r in (report.get('frontier') or []) + (report.get('circuits') or [])):
            self.cheapest = Result(report, files, cheapest=True)

    def circuit(self) -> Circuit:
        if self._qasm is None:
            raise MarbleError('usage', f'there is no circuit at this size: {self.refusal}')
        return Circuit(self._qasm, self._unitary)

    def __repr__(self) -> str:
        why = f', refusal={self.refusal!r}' if self.refusal is not None else ''
        other = f', cheapest={self.cheapest!r}' if self.cheapest is not self else ''
        return (f'Result(alpha={self.alpha!r}, t_count={self.t_count}, rotation_count={self.rotation_count}, '
                f'qubits={self.qubits}, gate_count={self.gate_count}{why}{other})')
