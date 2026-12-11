"""What a size's certificate shows under an allowance, every larger allowance shows, and all of it is sound.

A size's certificate is one run of work: the facts of its class, the report of each result, the witness search, the
report again. Under a cut, the report showed what was computed after the cut from whatever the cut left, so what it
showed hung on where the cut fell: a lower bound and its ratio, the upper bound and the ratio's low end, the other lower
bounds' decimals, the tight claims and lo's value came and went as an allowance rose step by step. Now a cut of a
size's certificate refuses every charge after it (math::MeterAllowance): nothing is computed for that size after its cut,
so a larger allowance repeats a smaller one's work up to its cut and shows all that work showed. A bound is noted the
moment it is established (BoundValues::noteBound) and its digits are made only where it is shown: by the certificate
that completes, or, for the strongest noted where no decimal is shown yet, without digits after a cut
(CertificatePublication::publishNoted). A decimal once shown is never given up for a stronger bound without one.

Each case is compiled at every allowance of a grid of each budget the certificate reads: certificate_steps_per_size
step by step through 400, around the size's uncut work, and on a coarse grid between; decision_steps step by step
through 400. (compilation_steps does not reach the certificate, which has its own allowance; it cuts the pricing
before it, whose α at a size is not yet what an allowance shows every larger one shows.) Each field the report
shows for a member at a size must hold at every larger allowance on the grid: a decimal or an end of the ratio never
weaker nor back to unknown, a value ("at") never back to unknown, another lower bound's decimal never back to unknown
while it is listed (a stronger bound may displace it from the list), a tight claim never withdrawn unless a claim at
least as strong is shown (C no larger, its thresholds no later), a bounded verdict never withdrawn. And every
value shown is sound against σ₁ computed here from the matrix: lo and the other lower bounds at most σ₁, hi at least
σ₁, the ratio's ends around α/σ₁, every tight claim's C·σ₁ at least α from its thresholds on."""
import functools
from decimal import Decimal

import numpy as np
import pytest

from marble_quantum.report_certificate import certificate_at
from test_meter_guard import M, compiled, compiler, core_of


def stencil(diagonal, neighbour, n, skew=False):
    """diagonal·[i == j] + neighbour·([j == i + 1] ± [i == j + 1]) on n rows (minus below the diagonal, or both
    minus for the symmetric stencils: −neighbour·([i == j + 1] + [j == i + 1]))."""
    a = np.diag(np.full(n, float(diagonal)))
    for i in range(n - 1):
        a[i, i + 1] = neighbour if skew else -neighbour
        a[i + 1, i] = -neighbour
    return a


def dirichlet(n):
    return stencil(2, 1, n)


def rank_one_minus_identity(n):
    return np.outer(np.arange(1, n + 1), np.ones(n)) - np.eye(n)


D = "[| 2 * [i == j] - [i == j + 1] - [j == i + 1] | i, j : Range {} |]"
# name: (source, sizes, the matrix at a size)
CASES = {
    "stencil 5-3": ("param N\n[| 5*[i == j]-3*[i == j + 1]-3*[j == i + 1] | i,j : Range (N - 1) |]\n", (5,),
                    lambda n: stencil(5, 3, n - 1)),
    "stencil 3-2": ("param N\n[| 3*[i == j]-2*[i == j + 1]-2*[j == i + 1] | i,j : Range (N - 1) |]\n", (9,),
                    lambda n: stencil(3, 2, n - 1)),
    "dirichlet": (f"param N\n{D.format('N')}\n", (8,), dirichlet),
    "dirichlet at 3 and 1024": (f"param N\n{D.format('N')}\n", (3, 1024), dirichlet),
    "dirichlet ⊗ dirichlet": (f"param N\n{D.format('N')} kron {D.format('3')}\n", (3,),
                              lambda n: np.kron(dirichlet(n), dirichlet(3))),
    "dirichlet ⊗ stencil 5-3": (
        f"param N\n{D.format('N')} kron [| 5*[i == j]-3*[i == j + 1]-3*[j == i + 1] | i, j : Range 4 |]\n", (3,),
        lambda n: np.kron(dirichlet(n), stencil(5, 3, 4))),
    "skew": ("param N\n[| [i == j] + [j == i + 1] - [i == j + 1] | i,j : Range (N - 1) |]\n", (9,),
             lambda n: stencil(1, 1, n - 1, skew=True)),
    "rank one minus identity": ("param N >= 2\n[| i + 1 - [i == j] | i, j : Range N |]\n", (3, 1000),
                                rank_one_minus_identity),
}
# The relative error of α's decimal (ten digits, rounded to nearest), the slack every comparison with α takes, and that
# of numpy's σ₁.
ALPHA = Decimal("1e-9")
NUMPY = Decimal("1e-12")


@functools.cache
def norm(case, n):
    return Decimal(repr(float(np.linalg.norm(CASES[case][2](n), 2))))


def report(case, **budget):
    """The case's report under `budget`; none where the compile refuses outright (a budget past which it has nothing)."""
    source, sizes, _ = CASES[case]
    core, param = core_of(source)
    try:
        return compiled(core, param, list(sizes), M.Budget(**budget) if budget else None)[0]
    except compiler.CompilerError:
        return {"frontier": [], "warnings": [], "work": {"steps": 0}}


def shown(case, r):
    """What a report shows for each member at each size: {(member, size): fields}."""
    out = {}
    for member in r["frontier"]:
        for k, n in enumerate(CASES[case][1]):
            proof = certificate_at(member, k)
            tight = proof["verdicts"]["tight"]
            claims = [(Decimal(c["constant"]), c["from"]) for c in tight.get("also", [])]
            if tight["verdict"] == "yes":
                claims.append((Decimal(tight["constant"]), tight["from"]))
            out[(member["realization"], n)] = {
                "lo": proof["lo"]["decimal"], "hi": proof["hi"]["decimal"],
                "ratio low": proof["ratio"]["low"], "ratio high": proof["ratio"]["high"],
                "lo at": proof["lo"]["at"], "hi at": proof["hi"]["at"],
                "also": {a["rule"]: a["decimal"] for a in proof["lo"]["also"]},
                "claims": claims, "bounded": proof["verdicts"]["bounded"]["verdict"],
                "alpha": (member["alpha"]["decimal"] or ["unknown"])[k]}
    return out


def unsound(case, fields, n):
    """Each value shown that σ₁ contradicts."""
    sigma = norm(case, n)
    out = []
    known = {name: Decimal(fields[name]) for name in ("lo", "hi", "ratio low", "ratio high", "alpha")
             if fields[name] != "unknown"}
    if "lo" in known and known["lo"] > sigma * (1 + NUMPY):
        out.append(("lo", fields["lo"], sigma))
    if "hi" in known and known["hi"] < sigma * (1 - NUMPY):
        out.append(("hi", fields["hi"], sigma))
    for rule, decimal in fields["also"].items():
        if decimal != "unknown" and Decimal(decimal) > sigma * (1 + NUMPY):
            out.append(("also", rule, decimal, sigma))
    if "alpha" in known:
        r = known["alpha"] / sigma
        if "ratio low" in known and known["ratio low"] > r * (1 + ALPHA):
            out.append(("ratio low", fields["ratio low"], r))
        if "ratio high" in known and known["ratio high"] < r * (1 - ALPHA):
            out.append(("ratio high", fields["ratio high"], r))
        for constant, start in fields["claims"]:
            if all(n >= int(v) for v in start.values()) and constant * sigma < known["alpha"] * (1 - ALPHA):
                out.append(("claim", str(constant), start, r))
    return out


def weakened(before, after, n):
    """Each field shown before that after shows weaker, or no longer shows."""
    out = []
    for name, stronger in (("lo", Decimal.__le__), ("hi", Decimal.__ge__), ("ratio low", Decimal.__le__),
                           ("ratio high", Decimal.__ge__)):
        old, new = before[name], after[name]
        if old != "unknown" and (new == "unknown" or not stronger(Decimal(old), Decimal(new))):
            out.append((name, old, new))
    for name in ("lo at", "hi at"):
        if before[name] != "unknown" and after[name] == "unknown":
            out.append((name, before[name], "unknown"))
    for rule, decimal in before["also"].items():
        if decimal != "unknown" and after["also"].get(rule) == "unknown":
            out.append(("also", rule, decimal))
    for constant, start in before["claims"]:
        # kept by a claim with C no larger whose thresholds are no later (than the claim's, or the size where it had
        # none)
        if not any(c <= constant and all(int(v) <= int(start.get(k, n)) for k, v in s.items())
                   for c, s in after["claims"]):
            out.append(("claim", str(constant), start))
    if before["bounded"] != "unknown" and after["bounded"] != before["bounded"]:
        out.append(("bounded", before["bounded"], after["bounded"]))
    return out


def least(case, budget, done):
    """The least allowance of `budget` at which `done(report)` holds, by bisection from a power of two that does."""
    high = 1024
    while not done(report(case, **{budget: high})):
        high *= 2
    low = 0
    while low < high:
        middle = (low + high) // 2
        if done(report(case, **{budget: middle})):
            high = middle
        else:
            low = middle + 1
    return low


@functools.cache
def grid(case, budget):
    """The allowances of `budget` the case is read at: step by step through 400, and for the certificate's around the
    least allowance at which no size's certificate is cut and on a coarse grid between."""
    steps = list(range(0, 401))
    if budget == "certificate_steps_per_size":
        whole = least(case, budget, lambda r: not any(w["code"] == "certificate" for w in r["warnings"]))
        coarse = max(256, whole // 128)
        steps += list(range(401, whole, coarse)) + list(range(max(401, whole - 100), whole + 21))
    return sorted(set(steps))


# A grid is read in PARTS runs of consecutive allowances, each a test of its own (hundreds of compiles in one test
# would be one long test); a part begins at the allowance the part before it ended at, so that every pair of
# neighbours on the grid is compared in some part.
PARTS = 8


@pytest.mark.parametrize("part", range(PARTS))
@pytest.mark.parametrize("budget", ["certificate_steps_per_size", "decision_steps"])
@pytest.mark.parametrize("case", list(CASES))
def test_what_an_allowance_shows_every_larger_allowance_shows_and_it_is_sound(case, budget, part):
    allowances = grid(case, budget)
    first, last = part * len(allowances) // PARTS, (part + 1) * len(allowances) // PARTS
    previous, found = {}, []
    for steps in allowances[max(0, first - 1):last]:
        now = shown(case, report(case, **{budget: steps}))
        for (member, n), fields in now.items():
            found += [(steps, member, n, "unsound", *u) for u in unsound(case, fields, n)]
            if (member, n) in previous:
                found += [(steps, member, n, *w) for w in weakened(previous[(member, n)], fields, n)]
            previous[(member, n)] = fields
    assert not found, found[:8]
