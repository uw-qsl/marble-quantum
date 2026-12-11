"""Checks the termination order's polynomial lemmas: for each matrix rule l -> r, [l] - [r] with every leaf at least 3
is positive, shown by absolute positiveness: substitute v = 3 + w and expand; every coefficient is at least 0 and the
constant term is positive, so [l] > [r] at every ordinal value of at least 3 (as elements of the surreal field). The
interpretation is Order.cpp's:

    [A1 + ... + An] = sum + 2(n - 1)     [A1 @ ... @ An] = product     [A1 (x) ... (x) An] = prod(A + 1) - 1
    [s * A] = A + 1                      [sum x. A] = A^2 + 2A

The forms with a direct sum (+) and the omega-power ones are argued separately, not checked here. No sympy:
polynomials are dicts from exponent tuples to integers. python tools/order_check.py prints each rule and exits 1 if one is not shown."""
from __future__ import annotations

import itertools
import sys

LEAVES = 'ABCDEFI'


class P:
    """A polynomial over the leaves with integer coefficients."""

    def __init__(self, terms: dict[tuple, int] | None = None):
        self.terms = {m: c for m, c in (terms or {}).items() if c}

    @staticmethod
    def const(c: int) -> P:
        return P({(0,) * len(LEAVES): c})

    @staticmethod
    def var(name: str) -> P:
        m = [0] * len(LEAVES)
        m[LEAVES.index(name)] = 1
        return P({tuple(m): 1})

    def __add__(self, o: P | int) -> P:
        o = o if isinstance(o, P) else P.const(o)
        out = dict(self.terms)
        for m, c in o.terms.items():
            out[m] = out.get(m, 0) + c
        return P(out)

    def __sub__(self, o: P | int) -> P:
        o = o if isinstance(o, P) else P.const(o)
        return self + P({m: -c for m, c in o.terms.items()})

    def __mul__(self, o: P | int) -> P:
        o = o if isinstance(o, P) else P.const(o)
        out: dict[tuple, int] = {}
        for (m1, c1), (m2, c2) in itertools.product(self.terms.items(), o.terms.items()):
            m = tuple(a + b for a, b in zip(m1, m2))
            out[m] = out.get(m, 0) + c1 * c2
        return P(out)

    def shifted(self) -> P:
        """The polynomial at v = 3 + w, expanded."""
        out = P.const(0)
        for m, c in self.terms.items():
            term = P.const(c)
            for i, e in enumerate(m):
                for _ in range(e):
                    term = term * (P.var(LEAVES[i]) + 3)
            out = out + term
        return out

    def absolutely_positive(self) -> bool:
        s = self.shifted()
        zero = (0,) * len(LEAVES)
        return all(c >= 0 for c in s.terms.values()) and s.terms.get(zero, 0) > 0


def mm(*xs: P) -> P:
    out = P.const(1)
    for x in xs:
        out = out * x
    return out


def kr(*xs: P) -> P:
    out = P.const(1)
    for x in xs:
        out = out * (x + 1)
    return out - 1


def pl(*xs: P) -> P:
    out = P.const(2 * (len(xs) - 1))
    for x in xs:
        out = out + x
    return out


def sig(x: P) -> P:
    return x * x + x * 2


def sc(x: P) -> P:
    return x + 1


A, B, C, D, E, F, I = (P.var(v) for v in LEAVES)

RULES = {
    'matrix distribution (A + B) @ C': (mm(pl(A, B), C), pl(mm(A, C), mm(B, C))),
    'matrix distribution C @ (A + B)': (mm(C, pl(A, B)), pl(mm(C, A), mm(C, B))),
    'matrix distribution in a chain X @ (A + B) @ Y': (mm(D, pl(A, B), E), pl(mm(D, A, E), mm(D, B, E))),
    'matrix distribution, three summands': (mm(C, pl(A, B, D)), pl(mm(C, A), mm(C, B), mm(C, D))),
    'matrix distribution (A + B) (x) C': (kr(pl(A, B), C), pl(kr(A, C), kr(B, C))),
    'matrix distribution C (x) (A + B)': (kr(C, pl(A, B)), pl(kr(C, A), kr(C, B))),
    'matrix distribution sum x. (A + B)': (sig(pl(A, B)), pl(sig(A), sig(B))),
    'sum narrowing sum x. (A (x) B) -> (sum x. A) (x) B': (sig(kr(A, B)), kr(sig(A), B)),
    'sum narrowing sum x. (A @ B @ C) -> A @ (sum x. B) @ C': (sig(mm(A, B, C)), mm(A, sig(B), C)),
    'sum narrowing sum x. (A @ B) -> A @ (sum x. B)': (sig(mm(A, B)), mm(A, sig(B))),
    'sum narrowing sum x:s. A -> |s| * A': (sig(A), sc(A)),
    'identity removal I @ A -> A': (mm(I, A), A),
    'identity removal I @ I -> I': (mm(I, I), I),
    'interchange (A (x) B) @ (C (x) D)': (mm(kr(A, B), kr(C, D)), kr(mm(A, C), mm(B, D))),
    'interchange, three factors each': (mm(kr(A, B, C), kr(D, E, F)), kr(mm(A, D), mm(B, E), mm(C, F))),
    'interchange, partial: (A (x) B (x) C) @ (D (x) E)': (mm(kr(A, B, C), kr(D, E)), kr(mm(kr(A, B), D), mm(C, E))),
    'interchange at the first pair of a chain of three': (mm(kr(A, B), kr(C, D), E), mm(kr(mm(A, C), mm(B, D)), E)),
    'interchange at the last pair of a chain of three': (mm(E, kr(A, B), kr(C, D)), mm(E, kr(mm(A, C), mm(B, D)))),
    'scale floating (s * A) @ B': (mm(sc(A), B), sc(mm(A, B))),
    'scale floating B @ (s * A)': (mm(B, sc(A)), sc(mm(B, A))),
    'scale floating, two scales in a chain': (mm(sc(A), B, sc(C)), sc(mm(A, B, C))),
    'scale floating (s * A) (x) B': (kr(sc(A), B), sc(kr(A, B))),
    'scale floating sum x. (s * A)': (sig(sc(A)), sc(sig(A))),
    'scale floating s * (t * A)': (sc(sc(A)), sc(A)),
}


def main() -> int:
    shown = True
    for name, (left, right) in RULES.items():
        ok = (left - right).absolutely_positive()
        shown = shown and ok
        print(f"{'decreases' if ok else 'NOT SHOWN'}  {name}")
    print('all shown' if shown else 'some not shown')
    return 0 if shown else 1


if __name__ == '__main__':
    sys.exit(main())
