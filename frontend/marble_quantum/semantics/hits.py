"""The conventions the evaluator reaches: its hit counts, by site and convention, at the program's
smallest sizes, as the corpus record (tests/ledger/oracle_hits.tsv) and the fuzzer's obligations oracle both take them.
A hit is a point where a site reaches its convention under the site's path condition."""
from __future__ import annotations

from collections import Counter

from marble_quantum.diagnostics import MarbleError

SIZES = 3  # every parameter at its minimum, plus 0, 1 and 2, as the boundary's tests do

# The code of the obligation that covers each convention (the evaluator's names). A negative shift inside a bit
# pattern `(e >> k) & 1` is one site for the pass, the position, which is why a shift is also covered by a position.
CODE_OF = {'zero-denominator': 'zero', 'log-zero': 'zero', 'zero-base-negative-power': 'zero',
           'div-zero': 'modulus', 'mod-zero': 'modulus',
           'phase-zero': 'modulus', 'negative-shift': 'shift', 'position': 'position',
           'lookup-outside': 'lookup', 'negative-parity': 'parity', 'negative-index-power': 'power'}
COVERS = {c: {code} | ({'position'} if code == 'shift' else set()) for c, code in CODE_OF.items()}


def consts_of(prog) -> dict:
    """The fixed nonzero values the evaluator is run at."""
    return {c: complex(0.5 + 0.25 * k, 0.125 * k) for k, c in enumerate(prog.constants)}


def exact_consts(prog) -> dict[str, str]:
    """The evaluator's consts the pass can be given (eval's data): those with a real value, as exact fractions; one
    with an imaginary part is left to the decider."""
    from fractions import Fraction
    return {c: str(Fraction(v.real)) for c, v in consts_of(prog).items() if v.imag == 0}


def hits_at(prog, params: dict, consts: dict | None = None, swallow: bool = True) -> Counter:
    """The hits at one parameter point, by (site, convention). A point outside the domain, or too large to evaluate, is
    empty, or with `swallow` false raises its MarbleError."""
    import marble_quantum as marble
    try:
        return Counter(marble.evaluate_with_doubles(prog, params, consts_of(prog) if consts is None else consts).hits)
    except MarbleError:
        if not swallow:
            raise
        return Counter()


def program_hits(prog, sizes: int = SIZES) -> Counter:
    """The hits at the program's `sizes` smallest sizes, summed, by (site, convention)."""
    minima = prog.domain().minima
    total: Counter = Counter()
    for j in range(sizes):
        total.update(hits_at(prog, {p: minima.get(p, 0) + j for p in prog.parameters}))
    return total
